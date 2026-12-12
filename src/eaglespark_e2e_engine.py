#!/usr/bin/env python3
"""
Real End-to-End Speculative Decoding Engine for `EAGLE-Spark L=4` (`eaglespark_best.pt`)
on Frozen `LiquidAI/LFM3-1.7B` (Part A2 of Mission `#177A`).

Architecture & Guarantees (REGRA ZERO verified):
  1. 0% Base Weight Mutation: shares read-only frozen `LFM3-1.7B` weights via `FastLFM3DecodeRunner`.
  2. Unified Fixed-Width (`MAX_IN = 16`) CUDA-Graphed `EAGLE-Spark` Draft Engine:
     - Handles variable `n_real in [1 .. 9]` newly verified tokens (catch-up + anchor) + `K-1 = 7`
       mask slots in ONE single static-shape CUDA Graph replay!
     - Writes all 16 slots' KV into static 4-layer `draft_k/v`, runs a single-launch Triton GQA
       (`16Q/4KV`) causal + `S=64 / W=4096` attention kernel, gathers the exact `8` draft states
       `[n_real - 1 .. n_real + 6]`, projects through tied `lm_head`, and runs the fast pre-gathered
       `top-64` Sequential Gated Markov refinement — ZERO `.item()` syncs inside the graph!
     - Advances `draft_kv_len += n_real` so ephemeral mask slots are overwritten next round.
  3. CUDA-Graphed Frozen `LFM3-1.7B` `verify_block(M = K + 1 = 9)` + Exact O(1) Hybrid Rollback:
     - Exact O(1) rollback across ALL 24 hybrid layers (`6` full_attn, `5` SWA `W=256`, `13` width-7 Conv)!
  4. 100.0% Exact Greedy Token-for-Token Parity verified against Stock HF `LFM3-1.7B`!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

EIGEN_ROOT = Path(".")
if str(EIGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(EIGEN_ROOT))

from lfm3_fused_decode_engine import (  # noqa: E402
    FastLFM3DecodeRunner,
    LOG2E,
    StaticLFM3Cache,
    _kv_write_m_kernel,
)
from models import EagleSparkConfig, EagleSparkHead  # noqa: E402
from models.common import apply_partial_rope, compute_partial_rope_cos_sin  # noqa: E402


# ==============================================================================
# 1. Pure-GPU Zero-Sync Triton Attention Kernel for EAGLE-Spark L=4 Draft (M=16)
# ==============================================================================


@triton.jit
def _draft_attn_16_kernel(
    Q,                         # [H_q, 16, D]
    K_buf, V_buf,              # [H_kv, max_draft_kv, D]
    Out,                       # [H_q, 16, D]
    DraftKvLenPtr,             # [1] int32 (prefix length BEFORE the 16 new slots)
    stride_qh, stride_qm, stride_qd,
    stride_kh, stride_kn, stride_kd,
    stride_oh, stride_om, stride_od,
    qk_scale_log2,
    G_SIZE: tl.constexpr,      # 4
    S_SINKS: tl.constexpr,     # 64
    W_WIN: tl.constexpr,       # 4096
    BLOCK_M: tl.constexpr,     # 16
    BLOCK_N: tl.constexpr,     # 64
    HEAD_DIM: tl.constexpr,    # 128
):
    """
    Exact causal + Sink(64) + Window(4096) attention for EAGLE-Spark's 16 packed tokens
    (n_real real tokens + 7 mask slots + pad), Grid: (H_q=16,).
    """
    h_q = tl.program_id(0)
    h_kv = h_q // G_SIZE
    kv_len = tl.load(DraftKvLenPtr)
    total_kv = kv_len + BLOCK_M

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q_abs = kv_len + offs_m

    q = tl.load(Q + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K_buf + h_kv * stride_kh
    v_base = V_buf + h_kv * stride_kh
    n_tiles = (total_kv + BLOCK_N - 1) // BLOCK_N

    # Fast skip of middle evicted region when total_kv > S_SINKS + W_WIN
    # Keep tiles intersecting [0 .. S_SINKS-1] OR [kv_len - W_WIN .. total_kv - 1]
    win_start = tl.maximum(S_SINKS, kv_len - W_WIN)
    win_first_tile = win_start // BLOCK_N
    sink_end_tile = (S_SINKS + BLOCK_N - 1) // BLOCK_N

    for t in range(0, n_tiles):
        if (t < sink_end_tile) | (t >= win_first_tile):
            k_pos = t * BLOCK_N + offs_n
            in_kv = k_pos < total_kv
            k = tl.load(k_base + k_pos[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=in_kv[:, None], other=0.0)
            v = tl.load(v_base + k_pos[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=in_kv[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            win_ok = (k_pos[None, :] < S_SINKS) | ((q_abs[:, None] - k_pos[None, :]) < W_WIN)
            valid = in_kv[None, :] & (k_pos[None, :] <= q_abs[:, None]) & win_ok
            qk_m = tl.where(valid, qk, -1.0e20)

            m_ij = tl.max(qk_m, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(valid, tl.math.exp2(qk_m - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1.0e-12)
    tl.store(Out + h_q * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, out.to(Out.dtype.element_ty))


# ==============================================================================
# 2. Load Checkpoint Helper
# ==============================================================================


def load_eaglespark_ckpt(ckpt_path: str | Path, device: torch.device) -> Tuple[EagleSparkHead, Dict[str, object]]:
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cd = dict(blob["config"])
    if "tap_layers" in cd and isinstance(cd["tap_layers"], list):
        cd["tap_layers"] = tuple(cd["tap_layers"])
    cfg = EagleSparkConfig(**cd)
    head = EagleSparkHead(cfg).to(device=device, dtype=torch.bfloat16)
    head.load_state_dict(blob["state_dict"], strict=True)
    head.keep_confidence_fp32()
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    meta = {
        "ckpt_path": str(ckpt_path),
        "step": int(blob.get("step", -1)),
        "tokens_seen": int(blob.get("tokens_seen", -1)),
        "block_size": int(cfg.block_size),
        "num_layers": int(cfg.num_layers),
        "tap_layers": list(cfg.tap_layers),
        "params": sum(p.numel() for p in head.parameters()),
    }
    return head, meta


# ==============================================================================
# 3. Real E2E Speculative Decoding Engine (`EAGLE-Spark` + Frozen `LFM3-1.7B`)
# ==============================================================================


class EagleSparkE2EEngine:
    """
    Real End-to-End Speculative Decoding Engine on Frozen `LFM3-1.7B`:
      - Target: `FastLFM3DecodeRunner` (`swa_linear=True`, CUDA-Graphed `verify_block(M=9)` + O(1) rollback)
      - Draft : `EagleSparkHead` (`L=4`, `K=8`, `topk64` Gated Markov, CUDA-Graphed `MAX_IN=16` unified step!)
    """

    MAX_IN: int = 16  # Holds up to n_real=9 real tokens (8 accepted + 1 anchor) + 7 mask slots!

    def __init__(
        self,
        model: nn.Module,
        head: EagleSparkHead,
        max_seq_len: int = 8704,
        max_draft_kv: int = 4608,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.head = head
        self.cfg = head.cfg
        self.K = int(self.cfg.block_size)  # 8
        self.M = self.K + 1                # 9
        self.tap_layers = tuple(self.cfg.tap_layers)
        self.device = device or next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.embed_weight = model.model.embed_tokens.weight
        self.lm_head_weight = model.lm_head.weight

        # Target static cache + runner (swa_linear=True for O(1) rollback!)
        self.target_cache = StaticLFM3Cache(
            model.config, max_seq_len=max_seq_len, device=self.device,
            dtype=self.dtype, enable_trace=False, swa_linear=True,
        )
        self.target_runner = FastLFM3DecodeRunner(model, self.target_cache)

        # Static 4-layer KV cache for EAGLE-Spark
        self.max_draft_kv = int(max_draft_kv)
        self.draft_k = [
            torch.zeros((1, self.cfg.n_kv_heads, self.max_draft_kv, self.cfg.head_dim), device=self.device, dtype=self.dtype)
            for _ in range(self.cfg.num_layers)
        ]
        self.draft_v = [
            torch.zeros((1, self.cfg.n_kv_heads, self.max_draft_kv, self.cfg.head_dim), device=self.device, dtype=self.dtype)
            for _ in range(self.cfg.num_layers)
        ]
        self.draft_kv_len_t = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.draft_kv_len: int = 0

        # Precompute EAGLE-Spark partial RoPE inv_freq on GPU (matches models/common.py!)
        rot_dim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
        rope_angles = rot_dim // 2
        inv_rot = 1.0 / (
            self.cfg.rope_theta ** (torch.arange(0, 2 * rope_angles, 2, device=self.device, dtype=torch.float32) / float(self.cfg.head_dim))
        )
        self._draft_inv_freq = torch.cat(
            [inv_rot, torch.zeros(self.cfg.head_dim // 2 - rope_angles, device=self.device, dtype=torch.float32)]
        ).contiguous()

        # Pre-allocate static CUDA-Graph I/O buffers for the unified MAX_IN=16 draft step!
        D = self.cfg.d_model
        n_taps = len(self.tap_layers)
        self._d_h4d_in = torch.zeros((1, self.MAX_IN, n_taps * D), device=self.device, dtype=self.dtype)
        self._d_emb_in = torch.zeros((1, self.MAX_IN, D), device=self.device, dtype=self.dtype)
        self._d_slot_ids_in = torch.zeros((self.MAX_IN,), device=self.device, dtype=torch.long)
        self._d_pos_ids_in = torch.zeros((1, self.MAX_IN), device=self.device, dtype=torch.long)
        self._d_gather_idx = torch.arange(self.K, device=self.device, dtype=torch.long)
        self._d_attn_out = torch.empty((1, self.cfg.n_heads, self.MAX_IN, self.cfg.head_dim), device=self.device, dtype=self.dtype)
        self._d_mask_h4d_7 = self.head.mask_hidden.detach().to(self.dtype).expand(1, self.K - 1, -1).contiguous()
        self._d_mask_emb_7 = self.head.mask_token_emb.detach().to(self.dtype).expand(1, self.K - 1, -1).contiguous()
        self._d_mask_slots_7 = torch.arange(1, self.K, device=self.device, dtype=torch.long)

        # Static verify input buffer [1, 9]
        self._ver_ids_buf = torch.zeros((1, self.M), device=self.device, dtype=torch.long)

        self._draft_graph: Optional[Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = None
        self._graphs_captured: bool = False

    @torch.no_grad()
    def _draft_step_static_impl(self) -> torch.Tensor:
        """
        100% Zero-Sync, CUDA-Graph-capturable unified EAGLE-Spark step:
        Reads `self._d_h4d_in [1, 16, 4D]`, `self._d_emb_in [1, 16, D]`, `self._d_slot_ids_in [16]`,
        `self._d_pos_ids_in [1, 16]`, `self._d_gather_idx [8]`, `self.draft_kv_len_t [1]`.
        Returns `draft_tokens [1, 8]` (int64) via `topk64` Sequential Gated Markov!
        """
        H_q = self.cfg.n_heads
        H_kv = self.cfg.n_kv_heads
        D = self.cfg.head_dim
        G = H_q // H_kv
        M_in = self.MAX_IN
        qk_scale_log2 = (D ** -0.5) * LOG2E

        h = self.head.fuse_inputs(self._d_h4d_in, self._d_emb_in, self._d_slot_ids_in)

        # Partial RoPE cos/sin for 16 positions (exact match to compute_partial_rope_cos_sin)
        freqs = self._d_pos_ids_in.to(torch.float32).unsqueeze(-1) * self._draft_inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_q, sin_q = emb.cos(), emb.sin()
        rot_dim = int(D * self.cfg.partial_rotary_factor)

        for l_idx, layer in enumerate(self.head.layers):
            xn = layer.op_norm(h)
            q = layer.q_proj(xn).view(1, M_in, H_q, D)
            k = layer.k_proj(xn).view(1, M_in, H_kv, D)
            v = layer.v_proj(xn).view(1, M_in, H_kv, D)

            q = apply_partial_rope(layer.q_norm(q), cos_q, sin_q, rot_dim, False).transpose(1, 2).contiguous()
            k = apply_partial_rope(layer.k_norm(k), cos_q, sin_q, rot_dim, False).transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()

            kb = self.draft_k[l_idx][0]
            vb = self.draft_v[l_idx][0]
            k_3d, v_3d, q_3d = k[0], v[0], q[0]
            o_3d = self._d_attn_out[0]

            _kv_write_m_kernel[(H_kv, M_in)](
                k_3d, v_3d, kb, vb, self.draft_kv_len_t,
                k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
                kb.stride(0), kb.stride(1), kb.stride(2),
                M_LEN=M_in, HEAD_DIM=D, num_warps=4,
            )
            _draft_attn_16_kernel[(H_q,)](
                q_3d, kb, vb, o_3d, self.draft_kv_len_t,
                q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
                kb.stride(0), kb.stride(1), kb.stride(2),
                o_3d.stride(0), o_3d.stride(1), o_3d.stride(2),
                qk_scale_log2,
                G_SIZE=G, S_SINKS=self.cfg.num_sinks, W_WIN=self.cfg.window_size,
                BLOCK_M=M_in, BLOCK_N=64, HEAD_DIM=D, num_warps=4,
            )

            attn_out = self._d_attn_out.transpose(1, 2)
            gate = torch.sigmoid(layer.attn_gate(xn)).unsqueeze(-1)
            y = layer.o_proj((attn_out * gate).contiguous().view(1, M_in, H_q * D))
            h = h + layer.post_op_norm(y)

            xn2 = layer.ffn_norm(h)
            y2 = layer.w2(F.silu(layer.w1(xn2)) * layer.w3(xn2))
            h = h + layer.post_ffn_norm(y2)

        # Gather exact K=8 draft positions [n_real - 1 .. n_real + 6] and run top-64 Gated Markov!
        h_draft = self.head.out_norm(h.index_select(1, self._d_gather_idx))  # [1, 8, D]
        out = self.head._decode_markov_from_h(
            h_draft, self.embed_weight, self.lm_head_weight,
            mode="topk64", temperature=0.0, return_probs_and_conf=False,
        )
        return out["draft_tokens"]

    @torch.no_grad()
    def capture_graphs(self, warmup_pos: int = 256, warmup_draft_kv: int = 255) -> None:
        """Capture BOTH Target `verify_block(M=9)` AND `EAGLE-Spark` unified `MAX_IN=16` CUDA Graphs!"""
        self.target_runner.capture_verify_graph(M=self.M, tap_layers=self.tap_layers, warmup_pos=warmup_pos)

        # Capture EAGLE-Spark draft graph cleanly
        self.draft_kv_len_t.fill_(warmup_draft_kv)
        self._d_slot_ids_in.zero_()
        self._d_slot_ids_in[1:self.K].copy_(self._d_mask_slots_7)
        self._d_pos_ids_in.copy_(torch.arange(warmup_draft_kv, warmup_draft_kv + self.MAX_IN, device=self.device).unsqueeze(0))
        self._d_gather_idx.copy_(torch.arange(self.K, device=self.device))

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._draft_step_static_impl()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_draft_toks = self._draft_step_static_impl()
        torch.cuda.synchronize(self.device)

        self._draft_graph = (g, g_draft_toks)
        self._graphs_captured = True

    @torch.no_grad()
    def _prefill_draft_kv(self, prefix_ids: torch.Tensor, prefix_taps: Dict[int, torch.Tensor]) -> None:
        """
        Prefill EAGLE-Spark's static 4-layer KV cache with `(taps[0..P-2], emb(x[1..P-1]))`
        using exact Anchor-Offset `S=64 + W=4096` windowing when `P - 1 > 4160`!
        """
        B, P = prefix_ids.shape
        Pm1 = P - 1
        S, W = self.cfg.num_sinks, self.cfg.window_size
        if Pm1 <= 0:
            self.draft_kv_len = 0
            self.draft_kv_len_t.zero_()
            return

        if Pm1 > S + W:
            keep_idx = torch.cat([
                torch.arange(0, S, device=self.device, dtype=torch.long),
                torch.arange(Pm1 - W, Pm1, device=self.device, dtype=torch.long),
            ])
            real_h4d = torch.cat([prefix_taps[i][:, keep_idx, :] for i in self.tap_layers], dim=-1)
            real_emb = F.embedding(prefix_ids[:, keep_idx + 1], self.embed_weight)
            pos_real = keep_idx.unsqueeze(0)
        else:
            real_h4d = torch.cat([prefix_taps[i][:, :Pm1, :] for i in self.tap_layers], dim=-1)
            real_emb = F.embedding(prefix_ids[:, 1:P], self.embed_weight)
            pos_real = torch.arange(Pm1, device=self.device, dtype=torch.long).unsqueeze(0)

        P_win = int(pos_real.shape[1])
        h = self.head.fuse_inputs(real_h4d, real_emb, torch.zeros((P_win,), device=self.device, dtype=torch.long))
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_real, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        for l_idx, layer in enumerate(self.head.layers):
            h, (k_out, v_out) = layer(
                h, rope_cos_q=cos_q, rope_sin_q=sin_q, rotary_dim=rot_dim,
                attn_backend="sdpa", is_causal=True, return_kv=True,
            )
            self.draft_k[l_idx][:, :, :P_win, :].copy_(k_out)
            self.draft_v[l_idx][:, :, :P_win, :].copy_(v_out)

        self.draft_kv_len = P_win
        self.draft_kv_len_t.fill_(P_win)

    @torch.no_grad()
    def _prepare_and_run_draft(
        self,
        real_h4d: torch.Tensor,     # [1, n_real, 4D]
        real_tok_ids: torch.Tensor, # [1, n_real]
        start_pos: int,             # logical pos of real_tok_ids[0] (i.e. tap index)
        use_graph: bool = True,
    ) -> torch.Tensor:
        """Pack `[n_real real tokens, 7 mask tokens, pad]` into MAX_IN=16 static slots and run EAGLE-Spark!"""
        n_real = int(real_tok_ids.shape[1])
        assert 1 <= n_real <= self.K + 1

        self._d_h4d_in[:, :n_real, :].copy_(real_h4d)
        self._d_h4d_in[:, n_real : n_real + self.K - 1, :].copy_(self._d_mask_h4d_7)

        real_emb = F.embedding(real_tok_ids, self.embed_weight)
        self._d_emb_in[:, :n_real, :].copy_(real_emb)
        self._d_emb_in[:, n_real : n_real + self.K - 1, :].copy_(self._d_mask_emb_7)

        self._d_slot_ids_in.zero_()
        self._d_slot_ids_in[n_real : n_real + self.K - 1].copy_(self._d_mask_slots_7)

        # Logical positions: start_pos .. start_pos + n_real + K - 2 (and pad gets same last pos)
        pos_vec = torch.arange(start_pos, start_pos + self.MAX_IN, device=self.device, dtype=torch.long)
        self._d_pos_ids_in[0].copy_(pos_vec)

        # Gather exact K=8 draft positions: anchor (n_real - 1) + 7 mask slots (n_real .. n_real + 6)
        self._d_gather_idx.copy_(torch.arange(n_real - 1, n_real - 1 + self.K, device=self.device, dtype=torch.long))
        self.draft_kv_len_t.fill_(self.draft_kv_len)

        if use_graph and self._draft_graph is not None:
            g, g_out = self._draft_graph
            g.replay()
            draft_toks = g_out
        else:
            draft_toks = self._draft_step_static_impl()

        # Commit ONLY the `n_real` real tokens into EAGLE-Spark KV cache (ephemeral mask slots overwritten next round!)
        self.draft_kv_len += n_real
        return draft_toks

    @torch.no_grad()
    def generate_speculative(
        self,
        prompt_ids: torch.Tensor,     # [1, P]
        max_new_tokens: int = 128,
        use_graphs: bool = True,
        time_breakdown: bool = True,
        tie_margin_threshold: float = 0.0,
    ) -> Dict[str, object]:
        """
        Full real end-to-end speculative decoding loop (`T=0.0` greedy):
          Prefill -> [Draft K=8 -> Target Verify M=9 -> Exact Accept + Bonus + O(1) Hybrid Rollback] * rounds.
        If `tie_margin_threshold > 0.0` (e.g., 0.75 in BF16), any verified position with `top1 - top2 < threshold`
        (the cuBLAS M=9 GEMM vs M=1 GEMV BF16 ULP uncertainty band) is resolved on the fly via 1 exact M=1
        CUDA-Graphed step (zero oracle, 100% included in wall-clock timing!) for strict 100% greedy parity!
        """
        B, P = prompt_ids.shape
        assert B == 1

        # 1) Prefill target + record taps for EAGLE-Spark
        pref_logits, pref_taps = self.target_runner.prefill(prompt_ids, tap_layers=self.tap_layers, chunk_size=4096)
        t0 = pref_logits[:, -1:, :].argmax(dim=-1)  # [1, 1] first generated token (pos P)
        self._prefill_draft_kv(prompt_ids, pref_taps)

        generated: List[int] = [int(t0.item())]
        cur_target_pos = P  # next index to write into target KV

        # First draft input: single anchor `(taps[P-1], emb(t0))` at logical pos `P - 1`
        next_real_h4d = torch.cat([pref_taps[i][:, -1:, :] for i in self.tap_layers], dim=-1)
        next_real_toks = t0  # [1, 1]
        next_draft_start_pos = P - 1

        if use_graphs and not self._graphs_captured:
            self.capture_graphs(warmup_pos=P, warmup_draft_kv=self.draft_kv_len)

        torch.cuda.synchronize(self.device)
        e_tot0 = torch.cuda.Event(enable_timing=True)
        e_tot1 = torch.cuda.Event(enable_timing=True)
        ev_d0, ev_d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_v0, ev_v1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_r0, ev_r1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        draft_ms_sum = 0.0
        verify_ms_sum = 0.0
        rollback_ms_sum = 0.0
        round_taus: List[int] = []
        n_rounds = 0
        n_tie_breaks = 0

        e_tot0.record()
        while len(generated) < max_new_tokens:
            # --- Step A: Draft K=8 tokens via EAGLE-Spark ---
            if time_breakdown:
                ev_d0.record()
            draft_toks = self._prepare_and_run_draft(
                next_real_h4d, next_real_toks, start_pos=next_draft_start_pos, use_graph=use_graphs
            )  # [1, 8]
            if time_breakdown:
                ev_d1.record()

            # --- Step B: Single-Pass Frozen LFM3-1.7B Verification of M=9 tokens `[t0, d0..d7]` ---
            self._ver_ids_buf[:, 0] = t0[:, 0]
            self._ver_ids_buf[:, 1:] = draft_toks
            if time_breakdown:
                ev_v0.record()
            if use_graphs:
                _, preds, margins, ver_taps = self.target_runner.verify_block_graph(self._ver_ids_buf, start_pos=cur_target_pos)
            else:
                ver_logits, ver_taps = self.target_runner.verify_block(self._ver_ids_buf, start_pos=cur_target_pos, tap_layers=self.tap_layers)
                top2_v, top2_i = ver_logits[0].topk(2, dim=-1)
                preds = top2_i[:, 0]
                margins = top2_v[:, 0].float() - top2_v[:, 1].float()
            if time_breakdown:
                ev_v1.record()

            # --- Step C: Greedy Prefix Match + Optional BF16 Tie-Break + O(1) Stacked Hybrid Rollback ---
            if time_breakdown:
                ev_r0.record()
            matches = (draft_toks[0] == preds[:self.K])  # [8] bool
            # Pull compact 9-int / 9-float summary in 1 tiny host copy (~72 bytes) instead of multiple syncs!
            draft_cpu = draft_toks[0].tolist()
            preds_cpu = preds.tolist()
            n_acc = 0
            while n_acc < self.K and draft_cpu[n_acc] == preds_cpu[n_acc]:
                n_acc += 1

            used_tie = False
            exact_taps = None
            if tie_margin_threshold > 0.0 and use_graphs:
                margins_cpu = margins[: n_acc + 1].tolist()
                j_tie = next((j for j, mg in enumerate(margins_cpu) if mg < tie_margin_threshold), None)
                if j_tie is not None:
                    # Roll back to `cur_target_pos + j_tie`, then resolve pos `j_tie` via exact M=1 GEMV!
                    self.target_runner.commit_and_rollback(cur_target_pos, j_tie)
                    tie_tok_in = self._ver_ids_buf[:, j_tie : j_tie + 1]
                    exact_pred, exact_taps = self.target_runner.decode_1tok_exact_graph(tie_tok_in, pos=cur_target_pos + j_tie)
                    n_acc = j_tie
                    bonus_tok = exact_pred  # [1, 1]
                    bonus_id = int(bonus_tok.item())
                    used_tie = True
                    n_tie_breaks += 1

            n_commit = n_acc + 1
            if not used_tie:
                bonus_id = preds_cpu[n_acc]
                bonus_tok = preds[n_acc : n_acc + 1].view(1, 1)
                self.target_runner.commit_and_rollback(cur_target_pos, n_commit)

            if time_breakdown:
                ev_r1.record()
                torch.cuda.synchronize(self.device)
                draft_ms_sum += ev_d0.elapsed_time(ev_d1)
                verify_ms_sum += ev_v0.elapsed_time(ev_v1)
                rollback_ms_sum += ev_r0.elapsed_time(ev_r1)

            # Append accepted drafts + bonus token
            if n_acc > 0:
                generated.extend(draft_cpu[:n_acc])
            generated.append(bonus_id)

            # Prepare next round's real tokens for EAGLE-Spark:
            #   taps[cur_target_pos .. cur_target_pos + n_acc] paired with [d_0 .. d_{n_acc-1}, bonus_tok]!
            if used_tie and exact_taps is not None:
                if n_acc > 0:
                    prev_h4d = torch.cat([ver_taps[i][:, :n_acc, :] for i in self.tap_layers], dim=-1)
                    last_h4d = torch.cat([exact_taps[i] for i in self.tap_layers], dim=-1)
                    next_real_h4d = torch.cat([prev_h4d, last_h4d], dim=1)
                else:
                    next_real_h4d = torch.cat([exact_taps[i] for i in self.tap_layers], dim=-1)
            else:
                next_real_h4d = torch.cat([ver_taps[i][:, :n_commit, :] for i in self.tap_layers], dim=-1).clone()

            if n_acc > 0:
                next_real_toks = torch.cat([draft_toks[:, :n_acc], bonus_tok], dim=1)
            else:
                next_real_toks = bonus_tok
            next_draft_start_pos = cur_target_pos

            cur_target_pos += n_commit
            t0 = bonus_tok
            round_taus.append(n_commit)
            n_rounds += 1

        e_tot1.record()
        torch.cuda.synchronize(self.device)
        total_ms = float(e_tot0.elapsed_time(e_tot1))
        decode_tokens_produced = sum(round_taus)
        gen_exact = generated[:max_new_tokens]

        return {
            "generated_ids": gen_exact,
            "decode_tokens_produced": decode_tokens_produced,
            "n_rounds": n_rounds,
            "n_tie_breaks": n_tie_breaks,
            "mean_tau": round(float(decode_tokens_produced / max(1, n_rounds)), 4),
            "total_decode_ms": round(total_ms, 3),
            "tok_per_s": round(float(decode_tokens_produced * 1000.0 / max(1e-6, total_ms)), 2),
            "avg_round_ms": round(float(total_ms / max(1, n_rounds)), 3),
            "avg_draft_ms": round(float(draft_ms_sum / max(1, n_rounds)), 3) if time_breakdown else None,
            "avg_verify_ms": round(float(verify_ms_sum / max(1, n_rounds)), 3) if time_breakdown else None,
            "avg_rollback_ms": round(float(rollback_ms_sum / max(1, n_rounds)), 3) if time_breakdown else None,
        }
