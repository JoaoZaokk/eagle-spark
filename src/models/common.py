"""
Shared architectural primitives for Dual-Head Speculative Decoding on Frozen LFM3-1.7B:
  - RMSNorm (FP32 variance, LFM3 84x norm mismatch fix)
  - Partial RoPE (partial_rotary_factor=0.5, rope_theta=1_000_000, head_dim=128)
    with arbitrary position_ids supporting Anchor-Offset extrapolation to 256K+
  - Anchor-Offset positional ID generator (LongSpec arXiv:2502.17421 + Windowed-MTP arXiv:2607.21535)
  - GatedGQADraftBlock: GQA 16Q/4KV (head_dim=128), QK-Norm, head-wise sigmoid gating
    (arXiv:2505.06708), sandwich/post-norm stability (norm_output=True), compact SwiGLU d_ff=2048
  - Dual attention backend: compiled FlexAttention (with BlockMask) + fast SDPA fallback
    (including chunked-query SDPA for low mask VRAM).
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import (
        BlockMask,
        create_block_mask,
        flex_attention as _raw_flex_attention,
    )
    HAS_FLEX_ATTENTION = True
except Exception:
    BlockMask = object  # type: ignore
    create_block_mask = None
    _raw_flex_attention = None
    HAS_FLEX_ATTENTION = False

_COMPILED_FLEX_ATTN: Optional[Callable] = None
_FLEX_COMPILE_FAILED: bool = False
_FLEX_COMPILE_ERROR: str = ""


def configure_flex_attention(compile_flex: bool = True) -> Tuple[bool, str]:
    """Configure torch._dynamo limits and compile flex_attention once for sm_86."""
    global _COMPILED_FLEX_ATTN, _FLEX_COMPILE_FAILED, _FLEX_COMPILE_ERROR
    if not HAS_FLEX_ATTENTION:
        _FLEX_COMPILE_FAILED = True
        _FLEX_COMPILE_ERROR = "torch.nn.attention.flex_attention unavailable"
        return False, _FLEX_COMPILE_ERROR

    try:
        import torch._dynamo as _dyn
        for k, v in (
            ("recompile_limit", 64),
            ("cache_size_limit", 64),
            ("accumulated_recompile_limit", 512),
            ("accumulated_cache_size_limit", 512),
        ):
            if hasattr(_dyn.config, k):
                setattr(_dyn.config, k, v)
    except Exception:
        pass

    if not compile_flex:
        _COMPILED_FLEX_ATTN = _raw_flex_attention
        return True, "eager_flex_attention"

    if _COMPILED_FLEX_ATTN is not None:
        return True, "compiled_flex_attention"
    if _FLEX_COMPILE_FAILED:
        return False, _FLEX_COMPILE_ERROR

    try:
        _COMPILED_FLEX_ATTN = torch.compile(_raw_flex_attention, dynamic=True)
        return True, "compiled_flex_attention"
    except Exception as exc:
        _FLEX_COMPILE_FAILED = True
        _FLEX_COMPILE_ERROR = f"{type(exc).__name__}: {exc}"
        return False, _FLEX_COMPILE_ERROR


def get_flex_attention():
    if _COMPILED_FLEX_ATTN is not None:
        return _COMPILED_FLEX_ATTN
    return _raw_flex_attention


class RMSNorm(nn.Module):
    """FP32-variance RMSNorm matching LFM3 precision behavior."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


def compute_partial_rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int = 128,
    partial_rotary_factor: float = 0.5,
    rope_theta: float = 1_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Compute (cos, sin, rotary_dim) in FP32 for arbitrary position_ids [B, L].
    Works cleanly up to 256K+ positions without preallocating giant tables.

    Matches LFM3's exact zero-tail Partial RoPE (`modeling_lfm3.py:Lfm3RotaryEmbedding`):
      - First `rope_angles = int(partial_rotary_factor * head_dim) // 2` (=32 for D=128, 0.5)
        frequencies follow the full head_dim progression:
        `inv_freq_i = 1 / (rope_theta ** (2i / head_dim))`
      - Remaining `head_dim // 2 - rope_angles` (=32) frequencies are 0 (cos=1, sin=0 -> unrotated)
      - Combined with `rotate_half` over full `head_dim`, ensuring 100% channel compatibility
        when warm-starting from LFM3 global `full_attention` layers!
    """
    rotary_dim = int(head_dim * partial_rotary_factor)
    rope_angles = rotary_dim // 2
    assert rotary_dim % 2 == 0 and 0 < rotary_dim <= head_dim
    device = position_ids.device
    inv_freq_rot = 1.0 / (
        rope_theta ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    inv_freq = torch.cat(
        [inv_freq_rot, torch.zeros(head_dim // 2 - rope_angles, device=device, dtype=torch.float32)]
    )  # [head_dim // 2]
    # position_ids: [B, L] -> freqs: [B, L, head_dim // 2]
    freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, head_dim]
    cos = torch.cos(emb)
    sin = torch.sin(emb)
    return cos, sin, rotary_dim


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = 64,
    lfm3_interleaved_half: bool = False,
) -> torch.Tensor:
    """
    Apply LFM3-exact zero-tail Partial RoPE to x of shape [B, L, H, D].
    cos, sin have shape [B, L, D] (with zero-frequency tail -> cos=1, sin=0 on unrotated dims).
    """
    del rotary_dim, lfm3_interleaved_half
    orig_dtype = x.dtype
    xf = x.float()
    c = cos.unsqueeze(2)  # [B, L, 1, D]
    s = sin.unsqueeze(2)  # [B, L, 1, D]
    half = xf.shape[-1] // 2
    rot_half = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    out = xf * c + rot_half * s
    return out.to(orig_dtype)


def sample_anchor_offset_positions(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    num_sinks: int = 64,
    min_offset: int = 64,
    max_offset: int = 262144,
    p_offset: float = 0.8,
    fixed_offset: Optional[int] = None,
) -> torch.Tensor:
    """
    Anchor-Offset positional IDs (LongSpec arXiv:2502.17421 + Windowed-MTP arXiv:2607.21535):
      - Positions [0 .. S-1] keep fixed sink indices 0 .. S-1
      - Active window [S .. L-1] receives [delta, delta+1, ..., delta + (L - S - 1)]
        where delta ~ Uniform(min_offset, max_offset) (with probability p_offset, else delta=num_sinks).
    If fixed_offset is provided (e.g. eval @ 64K or 128K), applies that exact offset to all batch items.
    """
    base = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, seq_len).clone()
    if seq_len <= num_sinks:
        return base

    if fixed_offset is not None:
        if fixed_offset > num_sinks:
            shift = fixed_offset - num_sinks
            base[:, num_sinks:] += shift
        return base

    if p_offset <= 0.0:
        return base

    deltas = torch.randint(min_offset, max_offset + 1, (batch_size,), device=device, dtype=torch.long)
    if p_offset < 1.0:
        use_off = torch.rand((batch_size,), device=device) < p_offset
        deltas = torch.where(use_off, deltas, torch.full_like(deltas, num_sinks))

    shifts = (deltas - num_sinks).clamp(min=0).unsqueeze(1)  # [B, 1]
    base[:, num_sinks:] += shifts
    return base


def _sdpa_with_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    q_chunk_size: int = 0,
) -> torch.Tensor:
    """
    Wrapper around F.scaled_dot_product_attention supporting GQA (16Q/4KV)
    and optional query-chunking when dense masks are large.
    q: [B, H_q, L_q, D], k/v: [B, H_kv, L_kv, D]
    """
    B, H_q, L_q, D = q.shape
    H_kv = k.shape[1]
    if H_q != H_kv:
        # PyTorch >= 2.5 supports enable_gqa=True on SDPA; repeat_interleave fallback if needed
        try:
            if q_chunk_size > 0 and attn_mask is not None and L_q > q_chunk_size:
                outs = []
                for s in range(0, L_q, q_chunk_size):
                    e = min(s + q_chunk_size, L_q)
                    m_slice = attn_mask[..., s:e, :]
                    outs.append(
                        F.scaled_dot_product_attention(
                            q[:, :, s:e, :], k, v, attn_mask=m_slice, is_causal=False, enable_gqa=True
                        )
                    )
                return torch.cat(outs, dim=2)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
            )
        except TypeError:
            rep = H_q // H_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

    if q_chunk_size > 0 and attn_mask is not None and L_q > q_chunk_size:
        outs = []
        for s in range(0, L_q, q_chunk_size):
            e = min(s + q_chunk_size, L_q)
            m_slice = attn_mask[..., s:e, :]
            outs.append(F.scaled_dot_product_attention(q[:, :, s:e, :], k, v, attn_mask=m_slice, is_causal=False))
        return torch.cat(outs, dim=2)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)


class GatedGQADraftBlock(nn.Module):
    """
    Unified Draft Transformer Layer used by both DSpark L=4 and P-EAGLE L=4:
      - GQA 16Q / 4KV (head_dim = 128)
      - QK RMSNorm + Partial RoPE (factor=0.5, theta=1e6)
      - Head-wise sigmoid gating (arXiv:2505.06708): SDPA_out * sigmoid(attn_gate(x_norm))
      - Sandwich post-norms (norm_output=True) for EAGLE 3.1 stability
      - Compact SwiGLU FFN (d_ff = 2048)
      - Supports both self-attention (P-EAGLE) and context-KV joint attention (DSpark).
    """

    def __init__(
        self,
        d_model: int = 2048,
        d_ff: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        head_dim: int = 128,
        partial_rotary_factor: float = 0.5,
        rope_theta: float = 1_000_000.0,
        norm_output: bool = True,
        dropout: float = 0.0,
        joint_context_kv: bool = False,
        lfm3_interleaved_half: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.rope_theta = rope_theta
        self.norm_output = norm_output
        self.joint_context_kv = joint_context_kv
        self.lfm3_interleaved_half = lfm3_interleaved_half

        self.op_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        if joint_context_kv:
            # Independent context norm before projecting frozen LFM3 context into KV
            self.ctx_kv_norm = RMSNorm(d_model)
            self.ctx_k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
            self.ctx_v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        else:
            self.ctx_kv_norm = None
            self.ctx_k_proj = None
            self.ctx_v_proj = None

        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

        # Head-wise sigmoid gating (arXiv:2505.06708): scalar gate per query head
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.attn_gate.weight)
        nn.init.constant_(self.attn_gate.bias, 1.5)  # sigmoid(1.5) ~= 0.82 open init

        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.post_op_norm = RMSNorm(d_model) if norm_output else nn.Identity()

        self.ffn_norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.post_ffn_norm = RMSNorm(d_model) if norm_output else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    @torch.no_grad()
    def init_from_lfm3_full_attn_layer(self, layer: nn.Module) -> None:
        """Warm-start attention & pruned SwiGLU from a frozen LFM3 full_attention layer."""
        if hasattr(layer, "operator_norm"):
            self.op_norm.weight.copy_(layer.operator_norm.weight)
        sa = getattr(layer, "self_attn", None)
        if sa is not None:
            self.q_proj.weight.copy_(sa.q_proj.weight)
            self.k_proj.weight.copy_(sa.k_proj.weight)
            self.v_proj.weight.copy_(sa.v_proj.weight)
            if self.ctx_k_proj is not None:
                self.ctx_k_proj.weight.copy_(sa.k_proj.weight)
                self.ctx_v_proj.weight.copy_(sa.v_proj.weight)
                if hasattr(layer, "operator_norm"):
                    self.ctx_kv_norm.weight.copy_(layer.operator_norm.weight)
            if hasattr(sa, "q_norm") and sa.q_norm is not None:
                self.q_norm.weight.copy_(sa.q_norm.weight)
            if hasattr(sa, "k_norm") and sa.k_norm is not None:
                self.k_norm.weight.copy_(sa.k_norm.weight)
            if hasattr(sa, "gate_proj") and sa.gate_proj is not None:
                self.attn_gate.weight.copy_(sa.gate_proj.weight)
                nn.init.zeros_(self.attn_gate.bias)
            if hasattr(sa, "o_proj"):
                self.o_proj.weight.copy_(sa.o_proj.weight)
            elif hasattr(sa, "out_proj"):
                self.o_proj.weight.copy_(sa.out_proj.weight)

        if self.norm_output and hasattr(layer, "post_operator_norm"):
            self.post_op_norm.weight.copy_(layer.post_operator_norm.weight)
        if hasattr(layer, "ffn_norm"):
            self.ffn_norm.weight.copy_(layer.ffn_norm.weight)

        ff = getattr(layer, "feed_forward", None)
        if ff is not None and hasattr(ff, "w1"):
            w1_full = ff.w1.weight
            w3_full = ff.w3.weight
            w2_full = ff.w2.weight
            imp = w2_full.float().norm(dim=0) * w1_full.float().norm(dim=1)
            idx = torch.topk(imp, self.d_ff).indices.sort().values
            self.w1.weight.copy_(w1_full[idx])
            self.w3.weight.copy_(w3_full[idx])
            self.w2.weight.copy_(w2_full[:, idx])
        if self.norm_output and hasattr(layer, "post_ffn_norm"):
            self.post_ffn_norm.weight.copy_(layer.post_ffn_norm.weight)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_q: torch.Tensor,
        rope_sin_q: torch.Tensor,
        rotary_dim: int,
        ctx: Optional[torch.Tensor] = None,
        rope_cos_ctx: Optional[torch.Tensor] = None,
        rope_sin_ctx: Optional[torch.Tensor] = None,
        block_mask=None,
        sdpa_mask: Optional[torch.Tensor] = None,
        attn_backend: str = "sdpa",
        is_causal: bool = False,
        q_chunk_size: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        B, L_q, _ = x.shape
        xn = self.op_norm(x)

        q = self.q_proj(xn).view(B, L_q, self.n_heads, self.head_dim)
        k_self = self.k_proj(xn).view(B, L_q, self.n_kv_heads, self.head_dim)
        v_self = self.v_proj(xn).view(B, L_q, self.n_kv_heads, self.head_dim)

        q = apply_partial_rope(
            self.q_norm(q), rope_cos_q, rope_sin_q, rotary_dim, self.lfm3_interleaved_half
        ).transpose(1, 2)  # [B, H_q, L_q, D]
        k_self = apply_partial_rope(
            self.k_norm(k_self), rope_cos_q, rope_sin_q, rotary_dim, self.lfm3_interleaved_half
        ).transpose(1, 2)  # [B, H_kv, L_q, D]
        v_self = v_self.transpose(1, 2)

        if self.joint_context_kv and ctx is not None:
            L_ctx = ctx.shape[1]
            ctx_n = self.ctx_kv_norm(ctx)
            k_ctx = self.ctx_k_proj(ctx_n).view(B, L_ctx, self.n_kv_heads, self.head_dim)
            v_ctx = self.ctx_v_proj(ctx_n).view(B, L_ctx, self.n_kv_heads, self.head_dim)
            k_ctx = apply_partial_rope(
                self.k_norm(k_ctx), rope_cos_ctx, rope_sin_ctx, rotary_dim, self.lfm3_interleaved_half
            ).transpose(1, 2)
            v_ctx = v_ctx.transpose(1, 2)
            k = torch.cat([k_ctx, k_self], dim=2)
            v = torch.cat([v_ctx, v_self], dim=2)
        elif kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k_self], dim=2)
            v = torch.cat([v_prev, v_self], dim=2)
        else:
            k, v = k_self, v_self

        if attn_backend == "flex" and block_mask is not None and HAS_FLEX_ATTENTION:
            flex_fn = get_flex_attention()
            attn_out = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=(self.n_heads != self.n_kv_heads))
        else:
            attn_out = _sdpa_with_gqa(
                q, k, v, attn_mask=sdpa_mask, is_causal=is_causal, q_chunk_size=q_chunk_size
            )

        # attn_out: [B, H_q, L_q, D] -> [B, L_q, H_q, D]
        attn_out = attn_out.transpose(1, 2)

        # Head-wise sigmoid gating (arXiv:2505.06708)
        gate = torch.sigmoid(self.attn_gate(xn)).unsqueeze(-1)  # [B, L_q, H_q, 1]
        attn_out = (attn_out * gate).contiguous().view(B, L_q, self.n_heads * self.head_dim)

        y = self.o_proj(attn_out)
        x = x + self.drop(self.post_op_norm(y))

        xn2 = self.ffn_norm(x)
        y2 = self.w2(F.silu(self.w1(xn2)) * self.w3(xn2))
        x = x + self.drop(self.post_ffn_norm(y2))

        if return_kv:
            return x, (k, v)
        return x
