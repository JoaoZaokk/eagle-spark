"""
Frozen LFM3-1.7B Target Wrapper for Shared-Forward Dual-Head Speculative Pilot.

Enforces:
  - 100% frozen parameters (`requires_grad=False`, `.eval()` permanently locked)
  - Global full-attention layer taps `[L2, L14, L22, L23]` (or optional 5-layer
    `[L2, L6, L10, L14, L22]`) — explicitly verifies non-conv global taps!
  - Supports both text-only `LFM3-1.7B` (`AutoModelForCausalLM`) and `LFM3-VL-2B`
    (`AutoModelForImageTextToText`) text backbones transparently.
  - Exposes exact `embed_tokens`, `embedding_norm`, tied `lm_head`, and RoPE introspection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


DEFAULT_TAP_LAYERS: Tuple[int, ...] = (2, 14, 22, 23)
DSPARK_5LAYER_TAPS: Tuple[int, ...] = (2, 6, 10, 14, 22)
CONV_ONLY_FORBIDDEN: Tuple[int, ...] = (7, 15, 23)


@dataclass
class TargetForwardOutput:
    taps: Dict[int, torch.Tensor]     # layer_idx -> [B, L, D] detached bf16
    h_final: torch.Tensor             # last layer output [B, L, D] detached bf16
    h_final_normed: torch.Tensor      # after embedding_norm [B, L, D] detached bf16
    input_embeds: torch.Tensor        # embed_tokens(input_ids) [B, L, D] detached bf16


class FrozenLFM3Target(nn.Module):
    """Wraps frozen LFM3-1.7B and extracts global full-attention taps in ONE no_grad pass."""

    def __init__(
        self,
        model_dir: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        tap_layers: Sequence[int] = DEFAULT_TAP_LAYERS,
        attn_implementation: Optional[str] = None,
    ):
        super().__init__()
        self.model_dir = model_dir
        self.device_target = device
        self.dtype = dtype
        self.tap_layers = tuple(sorted(set(int(x) for x in tap_layers)))

        if self.tap_layers == CONV_ONLY_FORBIDDEN:
            raise ValueError(
                f"Forbidden conv-only taps {self.tap_layers}! Must include global full_attention layers [2, 14, 22, 23]."
            )

        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        archs = getattr(cfg, "architectures", []) or []
        is_vl = any("VL" in a or "ImageTextToText" in a or "ConditionalGeneration" in a for a in archs) or hasattr(
            cfg, "text_config"
        )

        load_kwargs = {"dtype": dtype, "trust_remote_code": True}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        if is_vl:
            from transformers import AutoModelForImageTextToText
            try:
                raw_model = AutoModelForImageTextToText.from_pretrained(model_dir, **load_kwargs)
            except TypeError:
                load_kwargs.pop("dtype", None)
                load_kwargs["torch_dtype"] = dtype
                raw_model = AutoModelForImageTextToText.from_pretrained(model_dir, **load_kwargs)
        else:
            try:
                raw_model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)
            except TypeError:
                load_kwargs.pop("dtype", None)
                load_kwargs["torch_dtype"] = dtype
                raw_model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)

        # Move to device WITHOUT overriding dtype so float32 RoPE inv_freq buffers stay float32!
        raw_model = raw_model.to(device=device).eval()
        for p in raw_model.parameters():
            p.requires_grad_(False)

        self.raw_model = raw_model
        # Resolve language backbone (supports LFM3-1.7B and LFM3-VL-2B)
        if hasattr(raw_model, "model") and hasattr(raw_model.model, "language_model"):
            self.backbone = raw_model.model.language_model
            self.text_config = getattr(cfg, "text_config", cfg)
        elif hasattr(raw_model, "model") and hasattr(raw_model.model, "layers"):
            self.backbone = raw_model.model
            self.text_config = cfg
        else:
            raise RuntimeError(f"Could not locate LFM3 language backbone on {type(raw_model)}")

        self.layers = self.backbone.layers
        self.embed_tokens = self.backbone.embed_tokens
        if hasattr(self.backbone, "embedding_norm"):
            self.final_norm = self.backbone.embedding_norm
        elif hasattr(self.backbone, "norm"):
            self.final_norm = self.backbone.norm
        else:
            raise RuntimeError("Could not locate LFM3 final norm (embedding_norm / norm)")

        if hasattr(raw_model, "lm_head") and raw_model.lm_head is not None:
            self.lm_head_weight = raw_model.lm_head.weight.detach()
        else:
            self.lm_head_weight = self.embed_tokens.weight.detach()
        self.embed_weight = self.embed_tokens.weight.detach()

        self.num_layers = len(self.layers)
        self.hidden_size = int(getattr(self.text_config, "hidden_size", self.embed_weight.shape[1]))
        self.vocab_size = int(self.lm_head_weight.shape[0])

        # Inspect layer types & validate global full_attention taps
        self.layer_types = self._inspect_layer_types()
        self.full_attn_indices = [
            i for i, t in enumerate(self.layer_types) if t == "full_attention"
        ]
        # Verify at least one tapped layer is global full_attention
        tapped_full = [i for i in self.tap_layers if i in self.full_attn_indices]
        if len(tapped_full) == 0 and len(self.full_attn_indices) > 0:
            raise ValueError(
                f"Tap layers {self.tap_layers} contain NO global full_attention layers! "
                f"Detected full_attention layers: {self.full_attn_indices}"
            )

        # Inspect RoPE details from target config/rotary_emb
        self.rope_info = self._inspect_rope()

        # Register persistent forward hooks on tap_layers
        self._hook_buf: Dict[int, torch.Tensor] = {}
        self._handles = []
        for idx in self.tap_layers:
            if not (0 <= idx < self.num_layers):
                raise ValueError(f"Tap layer {idx} out of range [0, {self.num_layers})")
            self._handles.append(self.layers[idx].register_forward_hook(self._make_hook(idx)))

        # Final freeze check
        assert all(not p.requires_grad for p in self.parameters()), "FrozenLFM3Target has trainable params!"

    def _inspect_layer_types(self) -> List[str]:
        cfg_types = getattr(self.text_config, "layer_types", None)
        if cfg_types is not None and len(cfg_types) == self.num_layers:
            return list(cfg_types)
        out = []
        for layer in self.layers:
            if hasattr(layer, "self_attn"):
                if getattr(layer, "is_sliding", False) or getattr(layer.self_attn, "sliding_window", None) is not None:
                    out.append("sliding_attention")
                else:
                    out.append("full_attention")
            else:
                out.append("conv")
        return out

    def _inspect_rope(self) -> Dict[str, object]:
        info: Dict[str, object] = {
            "partial_rotary_factor": getattr(self.text_config, "partial_rotary_factor", None),
            "rope_theta": getattr(self.text_config, "rope_theta", None),
            "head_dim": getattr(self.text_config, "head_dim", None),
        }
        rope_params = getattr(self.text_config, "rope_parameters", None)
        if isinstance(rope_params, dict):
            info["rope_parameters"] = rope_params
        rot = getattr(self.backbone, "pos_emb", None) or getattr(self.backbone, "rotary_emb", None)
        if rot is not None and hasattr(rot, "inv_freq"):
            inv = rot.inv_freq.detach().float().cpu()
            info["inv_freq_len"] = int(inv.numel())
            info["inv_freq_nonzero"] = int((inv != 0).sum().item())
            info["inv_freq_tail_zero"] = bool(inv.numel() > 32 and (inv[32:] == 0).all().item())
        return info

    def _make_hook(self, layer_idx: int):
        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            self._hook_buf[layer_idx] = h.detach()
        return _hook

    def remove_hooks(self) -> None:
        """Break hook closure cycles so GPU memory frees cleanly on deletion."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._hook_buf.clear()

    def train(self, mode: bool = True):
        # Always stay in eval mode regardless of parent .train() calls
        super().train(False)
        self.raw_model.eval()
        return self

    def get_full_attn_warmstart_layers(self, n: int = 4) -> List[nn.Module]:
        """Return the deepest `n` global full_attention layers for optional draft warm-start."""
        indices = self.full_attn_indices[-n:]
        return [self.layers[i] for i in indices]

    @torch.no_grad()
    def forward_taps(self, input_ids: torch.Tensor) -> TargetForwardOutput:
        """Run ONE frozen LFM3 forward pass and return tapped states + final normed hidden."""
        self._hook_buf.clear()
        input_embeds = self.embed_tokens(input_ids).detach()
        out = self.backbone(input_ids=input_ids, use_cache=False, output_hidden_states=False)
        h_final_normed = out.last_hidden_state.detach()
        # Capture pre-final-norm output from last layer if tapped, else use final_norm output
        last_idx = self.num_layers - 1
        h_final = self._hook_buf.get(last_idx, h_final_normed)
        taps = {k: v for k, v in self._hook_buf.items()}
        self._hook_buf.clear()
        return TargetForwardOutput(
            taps=taps,
            h_final=h_final,
            h_final_normed=h_final_normed,
            input_embeds=input_embeds,
        )

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Exact frozen target logits for small eval slices (never call on huge [B,S]!)."""
        out = self.backbone(input_ids=input_ids, use_cache=False)
        return torch.nn.functional.linear(out.last_hidden_state, self.lm_head_weight)

    @torch.no_grad()
    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
    ):
        """Exact frozen target forward with KV/conv cache for real speculative verification."""
        self._hook_buf.clear()
        out = self.backbone(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        taps = {k: v for k, v in self._hook_buf.items()}
        self._hook_buf.clear()
        return out.last_hidden_state.detach(), out.past_key_values, taps
