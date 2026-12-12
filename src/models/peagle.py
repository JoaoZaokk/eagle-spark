"""
Head B — P-EAGLE L=4 (Compact d_ff=2048, Learnable mask_hidden [1,1,4D], COD Sampling arXiv:2602.01469):
  - Global taps [L2, L14, L22, L23]
  - Learnable `mask_hidden` of shape `[1, 1, 4*D]` placed BEFORE `fc_norm` / `fc`
    + learnable `mask_token_emb` (mask_token_id embedding)
  - Independent RMSNorm (`fc_norm`) applied to EVERY tapped hidden state slice AND
    token embedding BEFORE concatenation/fusion (LFM3 84x norm mismatch fix)
  - COD Sampling (arXiv:2602.01469): K=8, r=0.7, r_min=0.2 -> ~3.37x effective tokens
    with custom COD block attention mask + Draft Sliding Window Eraser (S=64 pinned sinks
    + W=4096 sliding window) + Anchor-Offset positional training
  - 4-layer GQA 16Q/4KV (head_dim=128) backbone with partial_rotary_factor=0.5
    (rope_theta=1e6), head-wise sigmoid gating (arXiv:2505.06708), norm_output=True
  - Chunked 128k KL + CE + TV loss (peak logit VRAM < 1 GiB).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    GatedGQADraftBlock,
    HAS_FLEX_ATTENTION,
    RMSNorm,
    compute_partial_rope_cos_sin,
    create_block_mask,
)
from .losses import chunked_distill_loss


@dataclass
class PEagleConfig:
    num_layers: int = 4
    d_model: int = 2048
    d_ff: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 128000
    block_size: int = 8
    cod_r: float = 0.7
    cod_r_min: float = 0.2
    num_sinks: int = 64
    window_size: int = 4096
    partial_rotary_factor: float = 0.5
    rope_theta: float = 1_000_000.0
    norm_output: bool = True
    tap_layers: Tuple[int, ...] = (2, 14, 22, 23)
    pos_decay: float = 0.85
    chunk_size: int = 512
    w_kl: float = 1.0
    w_ce: float = 0.1
    w_tv: float = 0.2
    dropout: float = 0.0
    lfm3_interleaved_half: bool = False


@dataclass
class CODLayout:
    """Packed COD sequence metadata shared across the batch for one training step."""
    L_real: int
    L_total: int
    expansion_ratio: float
    is_mask: torch.Tensor       # [L_total] bool
    anchor_idx: torch.Tensor    # [L_total] long (for real: own index p; for mask: anchor a)
    depth_k: torch.Tensor       # [L_total] long (0 for real -> k=1; 1..K-1 for mask -> k=2..K)
    logical_pos: torch.Tensor   # [L_total] long (anchor_idx + depth_k, strictly < L_real)
    target_h_idx: torch.Tensor  # [L_total] long (index into h_final_normed: logical_pos + 1)
    target_id_idx: torch.Tensor # [L_total] long (index into input_ids: logical_pos + 2)


def build_cod_sequence(
    seq_len: int,
    block_size: int = 8,
    cod_r: float = 0.7,
    cod_r_min: float = 0.2,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> CODLayout:
    """
    Exact COD Sampling (arXiv:2602.01469):
      For each real anchor a in 0 .. L_real-1, sample u_a ~ Uniform(0, 1).
      For draft depth d in 1 .. K-1, attach mask token at depth d iff u_a < max(r_min, r^d)
      AND a + d < L_real (valid target exists).
      With K=8, r=0.7, r_min=0.2:
        1 + 0.7 + 0.49 + 0.343 + 0.2401 + 0.2 + 0.2 + 0.2 = 3.3731x effective tokens!
    """
    # Real pos p predicts h_final_normed[p + 1] -> input_ids[p + 2]
    L_real = seq_len - 2
    if L_real < block_size:
        raise ValueError(f"seq_len={seq_len} too short for COD block_size={block_size}")

    real_pos = torch.arange(L_real, device=device, dtype=torch.long)
    u = torch.rand((L_real,), device=device, generator=generator)

    mask_anchors = []
    mask_depths = []
    for d in range(1, block_size):
        prob_d = max(cod_r_min, cod_r ** d)
        valid = (u < prob_d) & (real_pos + d < L_real)
        a_sel = real_pos[valid]
        if a_sel.numel() > 0:
            mask_anchors.append(a_sel)
            mask_depths.append(torch.full_like(a_sel, d))

    if mask_anchors:
        # Interleave/sort masks by (anchor, depth) for strong FlexAttention block locality!
        m_a = torch.cat(mask_anchors, dim=0)
        m_d = torch.cat(mask_depths, dim=0)
        order = torch.argsort(m_a * block_size + m_d)
        m_a = m_a[order]
        m_d = m_d[order]
    else:
        m_a = torch.empty((0,), device=device, dtype=torch.long)
        m_d = torch.empty((0,), device=device, dtype=torch.long)

    n_masks = int(m_a.numel())
    L_total = L_real + n_masks

    is_mask = torch.cat(
        [
            torch.zeros((L_real,), device=device, dtype=torch.bool),
            torch.ones((n_masks,), device=device, dtype=torch.bool),
        ]
    )
    anchor_idx = torch.cat([real_pos, m_a], dim=0)
    depth_k = torch.cat([torch.zeros((L_real,), device=device, dtype=torch.long), m_d], dim=0)
    logical_pos = anchor_idx + depth_k

    # Target alignment:
    # Real token at p receives (h_taps[p], emb(x[p+1])) -> predicts h_final_normed[p+1] (token x[p+2])
    # Mask token at (a, d) predicts h_final_normed[a + d + 1] (token x[a + d + 2])
    target_h_idx = logical_pos + 1
    target_id_idx = logical_pos + 2

    return CODLayout(
        L_real=L_real,
        L_total=L_total,
        expansion_ratio=float(L_total) / float(L_real),
        is_mask=is_mask,
        anchor_idx=anchor_idx,
        depth_k=depth_k,
        logical_pos=logical_pos,
        target_h_idx=target_h_idx,
        target_id_idx=target_id_idx,
    )


class PEagleHead(nn.Module):
    """Head B: 4-Layer Parallel P-EAGLE Speculative Head with mask_hidden [1,1,4D] + COD Sampling."""

    def __init__(self, cfg: PEagleConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        n_taps = len(cfg.tap_layers)

        # Mandatory learnable mask_hidden [1, 1, 4*D] BEFORE fc_norm / fc!
        self.mask_hidden = nn.Parameter(torch.randn(1, 1, n_taps * D) * 0.02)
        # Learnable mask_token_id embedding
        self.mask_token_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.slot_embed = nn.Embedding(cfg.block_size, D)
        nn.init.normal_(self.slot_embed.weight, std=0.01)

        # Independent RMSNorm (fc_norm) on EVERY tapped hidden state slice AND token embedding BEFORE fusion!
        self.fc_norms = nn.ModuleList([RMSNorm(D) for _ in range(n_taps)])
        self.emb_norm = RMSNorm(D)
        self.fc = nn.Linear((n_taps + 1) * D, D, bias=False)
        self.fc_out_norm = RMSNorm(D)
        nn.init.normal_(self.fc.weight, std=0.01)

        # 4-layer GQA 16Q/4KV draft transformer backbone
        self.layers = nn.ModuleList(
            [
                GatedGQADraftBlock(
                    d_model=D,
                    d_ff=cfg.d_ff,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    head_dim=cfg.head_dim,
                    partial_rotary_factor=cfg.partial_rotary_factor,
                    rope_theta=cfg.rope_theta,
                    norm_output=cfg.norm_output,
                    dropout=cfg.dropout,
                    joint_context_kv=False,
                    lfm3_interleaved_half=cfg.lfm3_interleaved_half,
                )
                for _ in range(cfg.num_layers)
            ]
        )

        # Post-norm output feedback (norm_output=True)
        self.out_norm = RMSNorm(D) if cfg.norm_output else nn.Identity()

    @torch.no_grad()
    def warmstart_from_target(self, target) -> None:
        src_layers = target.get_full_attn_warmstart_layers(self.cfg.num_layers)
        for dst, src in zip(self.layers, src_layers):
            dst.init_from_lfm3_full_attn_layer(src)
        if isinstance(self.out_norm, RMSNorm) and hasattr(target.final_norm, "weight"):
            self.out_norm.weight.copy_(target.final_norm.weight)

    def fuse_inputs(
        self,
        h_4d: torch.Tensor,      # [B, L, 4*D] (either tapped states or mask_hidden)
        tok_emb: torch.Tensor,   # [B, L, D]   (either emb(x_{p+1}) or mask_token_emb)
        slot_ids: torch.Tensor,  # [L] long in 0..K-1
    ) -> torch.Tensor:
        """Apply independent fc_norm to each tap slice + emb_norm to token emb BEFORE fc fusion."""
        D = self.cfg.d_model
        chunks = h_4d.split(D, dim=-1)
        normed_h = [norm(c) for norm, c in zip(self.fc_norms, chunks)]
        normed_e = self.emb_norm(tok_emb)
        # Residual from deepest normalized tap keeps RMS ~1.0 at step 0 (eliminates 1/std grad spike!)
        fused = normed_h[-1] + self.fc(torch.cat(normed_h + [normed_e], dim=-1))
        fused = fused + self.slot_embed(slot_ids).unsqueeze(0).to(fused.dtype)
        return self.fc_out_norm(fused)

    def _build_cod_masks(
        self,
        layout: CODLayout,
        device: torch.device,
        attn_backend: str,
    ):
        """
        Custom COD Block Attention Mask + Draft Sliding Window Eraser (S=64 sinks + W=4096):
          - Real query q (pos p_q): attends to real kv (pos p_kv) iff
                p_kv <= p_q AND (p_kv < S OR (p_q - p_kv) < W)
            (NEVER attends to mask tokens)
          - Mask query q (anchor a_q, depth d_q, pos p_q = a_q + d_q):
            * attends to real kv (pos p_kv) iff
                p_kv <= a_q AND (p_kv < S OR (p_q - p_kv) < W)
            * attends to mask kv (anchor a_kv, depth d_kv) iff
                a_kv == a_q AND d_kv <= d_q
        """
        S = self.cfg.num_sinks
        W = self.cfg.window_size
        L_total = layout.L_total
        is_mask = layout.is_mask
        anchor = layout.anchor_idx
        depth = layout.depth_k
        lpos = layout.logical_pos

        if attn_backend == "flex" and HAS_FLEX_ATTENTION:
            def mask_mod(b, h, q_idx, kv_idx):
                q_m = is_mask[q_idx]
                kv_m = is_mask[kv_idx]
                q_a = anchor[q_idx]
                kv_a = anchor[kv_idx]
                q_d = depth[q_idx]
                kv_d = depth[kv_idx]
                q_p = lpos[q_idx]
                kv_p = lpos[kv_idx]

                win_ok = (kv_p < S) | ((q_p - kv_p) < W)
                real_to_real = (~q_m) & (~kv_m) & (kv_p <= q_p) & win_ok
                mask_to_real = q_m & (~kv_m) & (kv_p <= q_a) & win_ok
                mask_to_mask = q_m & kv_m & (kv_a == q_a) & (kv_d <= q_d)
                return real_to_real | mask_to_real | mask_to_mask

            block_mask = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=L_total, KV_LEN=L_total, device=device
            )
            return block_mask, None

        q_m = is_mask[:, None]
        kv_m = is_mask[None, :]
        q_a = anchor[:, None]
        kv_a = anchor[None, :]
        q_d = depth[:, None]
        kv_d = depth[None, :]
        q_p = lpos[:, None]
        kv_p = lpos[None, :]

        win_ok = (kv_p < S) | ((q_p - kv_p) < W)
        real_to_real = (~q_m) & (~kv_m) & (kv_p <= q_p) & win_ok
        mask_to_real = q_m & (~kv_m) & (kv_p <= q_a) & win_ok
        mask_to_mask = q_m & kv_m & (kv_a == q_a) & (kv_d <= q_d)
        sdpa_mask = (real_to_real | mask_to_real | mask_to_mask)[None, None, :, :]
        return None, sdpa_mask

    def forward_train(
        self,
        input_ids: torch.Tensor,          # [B, L]
        taps: Dict[int, torch.Tensor],    # tap_idx -> [B, L, D]
        h_final_normed: torch.Tensor,     # [B, L, D]
        input_embeds: torch.Tensor,       # [B, L, D]
        pos_ids: torch.Tensor,            # [B, L] Anchor-Offset positions
        lm_head_weight: torch.Tensor,     # [V, D] frozen
        attn_backend: str = "flex",
        q_chunk_size: int = 512,
        target_cache=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L = input_ids.shape
        device = input_ids.device
        K = self.cfg.block_size

        # 1. Build COD packed sequence (~3.37x tokens)
        layout = build_cod_sequence(
            seq_len=L,
            block_size=K,
            cod_r=self.cfg.cod_r,
            cod_r_min=self.cfg.cod_r_min,
            device=device,
        )
        L_real = layout.L_real
        n_masks = layout.L_total - L_real

        # 2. Construct packed 4D hidden inputs + token embeddings (real + mask)
        real_h4d = torch.cat([taps[idx][:, :L_real, :] for idx in self.cfg.tap_layers], dim=-1)  # [B, L_real, 4D]
        real_tok_emb = input_embeds[:, 1 : L_real + 1, :]  # [B, L_real, D]

        if n_masks > 0:
            mask_h4d = self.mask_hidden.to(real_h4d.dtype).expand(B, n_masks, -1)
            mask_emb = self.mask_token_emb.to(real_tok_emb.dtype).expand(B, n_masks, -1)
            packed_h4d = torch.cat([real_h4d, mask_h4d], dim=1)
            packed_emb = torch.cat([real_tok_emb, mask_emb], dim=1)
        else:
            packed_h4d = real_h4d
            packed_emb = real_tok_emb

        # Independent fc_norm on every tap slice + emb_norm before fc fusion
        h = self.fuse_inputs(packed_h4d, packed_emb, layout.depth_k)  # [B, L_total, D]

        # 3. Anchor-Offset RoPE positions for packed COD tokens:
        # For real pos p: pos_ids[:, p]
        # For mask token (anchor a, depth d): pos_ids[:, a] + d (contiguous with anchor a even across Δ!)
        rope_pos = pos_ids[:, layout.anchor_idx] + layout.depth_k.unsqueeze(0)  # [B, L_total]
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            rope_pos, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )

        # 4. Custom COD Block Attention Mask + Window Eraser
        block_mask, sdpa_mask = self._build_cod_masks(layout, device, attn_backend)

        # 5. 4-Layer P-EAGLE Backbone
        for layer in self.layers:
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                block_mask=block_mask,
                sdpa_mask=sdpa_mask,
                attn_backend=attn_backend,
                q_chunk_size=q_chunk_size,
            )

        h_out = self.out_norm(h)  # [B, L_total, D]

        # 6. Chunked 128k KL + CE + TV distillation loss
        N = B * layout.L_total
        h_pred_flat = h_out.reshape(N, self.cfg.d_model)
        tgt_ids_flat = input_ids[:, layout.target_id_idx].reshape(N)
        depth_flat = layout.depth_k.unsqueeze(0).expand(B, layout.L_total).reshape(N)
        weights_flat = self.cfg.pos_decay ** depth_flat.float()

        if target_cache is not None:
            K_t = target_cache.top_idx.shape[-1]
            top_idx_flat = target_cache.top_idx[:, layout.target_h_idx, :].reshape(N, K_t)
            top_p_flat = target_cache.top_p[:, layout.target_h_idx, :].reshape(N, K_t)
            top_lp_flat = target_cache.top_log_p[:, layout.target_h_idx, :].reshape(N, K_t)
            tgt_top1_flat = target_cache.top1[:, layout.target_h_idx].reshape(N)
            h_tgt_flat = None
        else:
            top_idx_flat = top_p_flat = top_lp_flat = tgt_top1_flat = None
            h_tgt_flat = h_final_normed[:, layout.target_h_idx, :].reshape(N, self.cfg.d_model)

        loss, stats = chunked_distill_loss(
            h_pred=h_pred_flat,
            h_tgt=h_tgt_flat,
            target_ids=tgt_ids_flat,
            weights=weights_flat,
            lm_head_weight=lm_head_weight,
            chunk_size=self.cfg.chunk_size,
            w_kl=self.cfg.w_kl,
            w_ce=self.cfg.w_ce,
            w_tv=self.cfg.w_tv,
            top_idx=top_idx_flat,
            top_p=top_p_flat,
            top_log_p=top_lp_flat,
            tgt_top1=tgt_top1_flat,
        )

        metrics: Dict[str, float] = {
            "loss": float(loss.detach().item()),
            "kl": float(stats["kl"].item()),
            "ce": float(stats["ce"].item()),
            "tv": float(stats["tv"].item()),
            "cod_expansion": float(layout.expansion_ratio),
        }
        match = (stats["pred_top1"] == stats["tgt_top1"]).float()
        for k in range(K):
            mk = depth_flat == k
            if mk.any():
                metrics[f"acc_k{k+1}"] = float(match[mk].mean().item())
            else:
                metrics[f"acc_k{k+1}"] = 0.0

        return loss, metrics

    def forward(self, *args, **kwargs):
        return self.forward_train(*args, **kwargs)

    @torch.no_grad()
    def draft_k_tokens(
        self,
        ctx_taps: Dict[int, torch.Tensor],  # tap_idx -> [B, P, D] (positions 0..P-1)
        ctx_tokens: torch.Tensor,           # [B, P+1] tokens x[0..P] (so real pos p in 0..P-1 gets emb(x[p+1]))
        pos_ids_ctx: torch.Tensor,          # [B, P] positions of 0..P-1
        embed_weight: torch.Tensor,         # [V, D]
        lm_head_weight: torch.Tensor,       # [V, D]
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Single-pass parallel K=8 drafting for P-EAGLE L=4 with Window Eraser (S=64 sinks + W=4096):
          Prefix real positions 0..P-1 have (h_4d[p], emb(x[p+1])) (where p=P-1 is slot k=0!).
          Appended K-1 mask tokens have (mask_hidden, mask_token_emb) at slots k=1..K-1.
          In ONE 4-layer causal pass, positions [P-1, P, ..., P+K-2] produce all K=8 draft logits!
        """
        B, P, _ = ctx_taps[self.cfg.tap_layers[0]].shape
        K = self.cfg.block_size
        S = self.cfg.num_sinks
        W = self.cfg.window_size
        device = ctx_tokens.device

        # Apply Window Eraser to prefix if P > S + W
        if P > S + W:
            keep_idx = torch.cat(
                [
                    torch.arange(0, S, device=device),
                    torch.arange(P - W, P, device=device),
                ]
            )
            real_h4d = torch.cat([ctx_taps[idx][:, keep_idx, :] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, keep_idx + 1], embed_weight)
            pos_real = pos_ids_ctx[:, keep_idx]
        else:
            real_h4d = torch.cat([ctx_taps[idx] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, 1 : P + 1], embed_weight)
            pos_real = pos_ids_ctx

        P_win = pos_real.shape[1]
        mask_h4d = self.mask_hidden.to(real_h4d.dtype).expand(B, K - 1, -1)
        mask_emb = self.mask_token_emb.to(real_tok_emb.dtype).expand(B, K - 1, -1)

        packed_h4d = torch.cat([real_h4d, mask_h4d], dim=1)     # [B, P_win + K - 1, 4D]
        packed_emb = torch.cat([real_tok_emb, mask_emb], dim=1) # [B, P_win + K - 1, D]

        slot_ids = torch.cat(
            [
                torch.zeros((P_win,), device=device, dtype=torch.long),
                torch.arange(1, K, device=device, dtype=torch.long),
            ]
        )
        h = self.fuse_inputs(packed_h4d, packed_emb, slot_ids)

        anchor_pos = pos_real[:, -1:]  # [B, 1]
        pos_masks = anchor_pos + torch.arange(1, K, device=device, dtype=torch.long).unsqueeze(0)
        pos_all = torch.cat([pos_real, pos_masks], dim=1)  # [B, P_win + K - 1]

        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_all, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )

        # Since P_win <= S + W, standard causal attention across [P_win + K - 1] already enforces
        # exact prefix + causal mask chain visibility!
        for layer in self.layers:
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                attn_backend="sdpa",
                is_causal=True,
            )

        # Output positions: last real token (slot k=0) + K-1 mask tokens (slots k=1..K-1) -> total K tokens!
        h_draft = self.out_norm(h[:, P_win - 1 :, :])  # [B, K, D]
        logits = F.linear(h_draft.to(lm_head_weight.dtype), lm_head_weight).float()  # [B, K, V]

        if temperature > 0.0:
            probs = F.softmax(logits / temperature, dim=-1)
            draft_tokens = torch.multinomial(probs.view(B * K, -1), num_samples=1).view(B, K)
            draft_probs = probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        else:
            draft_tokens = logits.argmax(dim=-1)
            probs = F.softmax(logits, dim=-1)
            draft_probs = probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)

        return {
            "draft_tokens": draft_tokens,
            "draft_probs": draft_probs,
            "logits": logits,
        }

    @torch.no_grad()
    def prefill_prefix_kv(
        self,
        ctx_taps: Dict[int, torch.Tensor],  # tap_idx -> [B, P-1, D] (positions 0..P-2)
        ctx_tokens: torch.Tensor,           # [B, P] tokens x[0..P-1]
        pos_ids_ctx: torch.Tensor,          # [B, P-1]
        embed_weight: torch.Tensor,
    ):
        """Prefill draft KV cache for positions 0..P-2 (with Window Eraser S=64 + W=4096)."""
        B, Pm1, _ = ctx_taps[self.cfg.tap_layers[0]].shape
        S, W = self.cfg.num_sinks, self.cfg.window_size
        device = ctx_tokens.device
        if Pm1 > S + W:
            keep_idx = torch.cat([torch.arange(0, S, device=device), torch.arange(Pm1 - W, Pm1, device=device)])
            real_h4d = torch.cat([ctx_taps[idx][:, keep_idx, :] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, keep_idx + 1], embed_weight)
            pos_real = pos_ids_ctx[:, keep_idx]
        else:
            real_h4d = torch.cat([ctx_taps[idx] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, 1 : Pm1 + 1], embed_weight)
            pos_real = pos_ids_ctx

        P_win = pos_real.shape[1]
        slot_ids = torch.zeros((P_win,), device=device, dtype=torch.long)
        h = self.fuse_inputs(real_h4d, real_tok_emb, slot_ids)
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_real, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        kv_list = []
        for layer in self.layers:
            h, kv = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                attn_backend="sdpa",
                is_causal=True,
                return_kv=True,
            )
            kv_list.append(kv)
        return kv_list

    @torch.no_grad()
    def draft_k_tokens_cached(
        self,
        prefix_kv_cache,                    # per-layer (k_prev, v_prev) for positions 0..P-2
        anchor_taps: Dict[int, torch.Tensor],  # tap_idx -> [B, 1, D] at position P-1
        anchor_token_id: torch.Tensor,      # [B] token x[P]
        anchor_pos: torch.Tensor,           # [B] position of P-1
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Realistic steady-state B=1 K=8 draft step using cached prefix KV (passes only K=8 tokens!)."""
        B = anchor_token_id.shape[0]
        K = self.cfg.block_size
        device = anchor_token_id.device

        anchor_h4d = torch.cat([anchor_taps[idx] for idx in self.cfg.tap_layers], dim=-1)  # [B, 1, 4D]
        anchor_emb = F.embedding(anchor_token_id, embed_weight).unsqueeze(1)               # [B, 1, D]
        mask_h4d = self.mask_hidden.to(anchor_h4d.dtype).expand(B, K - 1, -1)
        mask_emb = self.mask_token_emb.to(anchor_emb.dtype).expand(B, K - 1, -1)

        packed_h4d = torch.cat([anchor_h4d, mask_h4d], dim=1)  # [B, K, 4D]
        packed_emb = torch.cat([anchor_emb, mask_emb], dim=1)  # [B, K, D]
        slot_ids = torch.arange(K, device=device, dtype=torch.long)
        h = self.fuse_inputs(packed_h4d, packed_emb, slot_ids)

        pos_q = anchor_pos.unsqueeze(1) + slot_ids.unsqueeze(0)  # [B, K]
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_q, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )

        # Causal mask over [K, P_prev + K]: all P_prev cached tokens visible + lower-tri over K block
        P_prev = prefix_kv_cache[0][0].shape[2]
        q_i = torch.arange(K, device=device)[:, None]
        kv_i = torch.arange(P_prev + K, device=device)[None, :]
        sdpa_mask = (kv_i <= (P_prev + q_i))[None, None, :, :]

        for layer, kv_c in zip(self.layers, prefix_kv_cache):
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                kv_cache=kv_c,
                sdpa_mask=sdpa_mask,
                attn_backend="sdpa",
                is_causal=False,
            )

        h_draft = self.out_norm(h)
        logits = F.linear(h_draft.to(lm_head_weight.dtype), lm_head_weight).float()
        if temperature > 0.0:
            probs = F.softmax(logits / temperature, dim=-1)
            draft_tokens = torch.multinomial(probs.view(B * K, -1), num_samples=1).view(B, K)
        else:
            draft_tokens = logits.argmax(dim=-1)
        return {"draft_tokens": draft_tokens, "logits": logits}
