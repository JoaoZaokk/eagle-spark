"""
Head A — DSpark L=4 (Compact d_ff=2048, markov_rank=256, top-64 Gathered Markov Inference):
  - Global taps [L2, L14, L22, L23] (or optional 5-layer [L2, L6, L10, L14, L22])
  - Independent RMSNorm (`fc_norm`) on EVERY tapped hidden state AND token embedding
    before fusion (LFM3 84x norm mismatch fix)
  - 4-layer parallel block backbone (K=8 block size, context-KV joint GQA 16Q/4KV,
    partial_rotary_factor=0.5, rope_theta=1e6, head-wise sigmoid gating arXiv:2505.06708,
    norm_output=True post-norm feedback)
  - Draft Sliding Window Eraser: S=64 pinned sinks + W=4096 sliding window + Anchor-Offset
  - Sequential Gated Markov Head (r=256) with top-64 gathered Markov bias at inference
    (`dspark_draft_topk=64`) so `markov_w2` doesn't double latency
  - Strictly FP32 `DSparkConfidenceHead` predicting per-position acceptance probability
  - Multi-task loss: position-decayed KL + CE + TV + aux base KL + FP32 BCE confidence loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
from .losses import chunked_markov_distill_loss


@dataclass
class DSparkConfig:
    num_layers: int = 4
    d_model: int = 2048
    d_ff: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 128000
    block_size: int = 8
    markov_rank: int = 256
    draft_topk: int = 64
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
    w_base_aux: float = 0.3
    w_conf: float = 0.2
    dropout: float = 0.0
    lfm3_interleaved_half: bool = False


class DSparkConfidenceHead(nn.Module):
    """
    Strictly FP32 acceptance probability predictor for DSpark positions k=1..K.
    Predicts P(draft_token_k == target_token_k) from draft hidden state, Markov
    latent/gate, and slot index.
    """

    def __init__(self, d_model: int, markov_rank: int, block_size: int, hidden_dim: int = 256):
        super().__init__()
        self.block_size = block_size
        in_dim = d_model + markov_rank + 1 + block_size
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        h_draft: torch.Tensor,      # [N, D]
        u_markov: torch.Tensor,     # [N, r]
        gate: torch.Tensor,         # [N, 1]
        slot_ids: torch.Tensor,     # [N] long in 0..K-1
    ) -> torch.Tensor:
        # Force pure FP32 regardless of outer bf16 autocast
        with torch.amp.autocast("cuda", enabled=False):
            slot_oh = F.one_hot(slot_ids, num_classes=self.block_size).to(torch.float32)
            x = torch.cat(
                [h_draft.float(), u_markov.float(), gate.float(), slot_oh],
                dim=-1,
            )
            # Ensure weights are FP32 even if model.to(bfloat16) was called
            w1 = self.fc1.weight.float()
            b1 = self.fc1.bias.float()
            w2 = self.fc2.weight.float()
            b2 = self.fc2.bias.float()
            h = F.silu(F.linear(x, w1, b1))
            logits = F.linear(h, w2, b2).squeeze(-1)
            return logits  # [N] FP32 logits


class GatedMarkovHead(nn.Module):
    """
    Sequential Gated Markov Head (rank r=256) with:
      - Independent RMSNorm on h_cur and prev_tok_emb (LFM3 84x norm fix)
      - Training / Dense inference: logits = base_logits + gate * (u @ markov_w2.T)
      - Fast inference (`dspark_draft_topk=64`): gathers ONLY 64 rows of `markov_w2`
        corresponding to top-64 base proposals, avoiding the 128k x 256 matmul!
    """

    def __init__(self, d_model: int, vocab_size: int, rank: int = 256):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.rank = rank

        self.h_norm = RMSNorm(d_model)
        self.emb_norm = RMSNorm(d_model)
        self.markov_w1 = nn.Linear(2 * d_model, rank, bias=False)
        self.markov_gate = nn.Linear(2 * d_model, 1, bias=True)
        self.markov_w2 = nn.Parameter(torch.empty(vocab_size, rank))

        nn.init.normal_(self.markov_w1.weight, std=0.02)
        nn.init.zeros_(self.markov_gate.weight)
        nn.init.constant_(self.markov_gate.bias, -1.0)  # gentle initial Markov blend (~0.27)
        nn.init.normal_(self.markov_w2, std=0.005)

    def compute_latent_and_gate(
        self,
        h_cur: torch.Tensor,      # [..., D]
        prev_emb: torch.Tensor,   # [..., D]
        active_mask: Optional[torch.Tensor] = None,  # [..., 1] 0 for slot k=0, 1 for k>=1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cat = torch.cat([self.h_norm(h_cur), self.emb_norm(prev_emb)], dim=-1)
        u = F.silu(self.markov_w1(cat))
        g = torch.sigmoid(self.markov_gate(cat))
        if active_mask is not None:
            g = g * active_mask.to(g.dtype)
        return u, g

    @torch.no_grad()
    def refine_topk(
        self,
        top_vals: torch.Tensor,   # [B, topk] float32/bf16
        top_idx: torch.Tensor,    # [B, topk] int64
        h_cur: torch.Tensor,      # [B, D]
        prev_emb: torch.Tensor,   # [B, D]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-64 gathered Markov refinement (no full 128k matmul!)."""
        u, g = self.compute_latent_and_gate(h_cur, prev_emb)  # [B, r], [B, 1]
        # Gather ONLY top-K rows of markov_w2: [B, topk, r]
        w_sub = F.embedding(top_idx, self.markov_w2)
        bias = torch.bmm(w_sub.float(), u.float().unsqueeze(-1)).squeeze(-1)  # [B, topk]
        refined = top_vals.float() + g.float() * bias
        return refined, u, g

    @torch.no_grad()
    def refine_dense(
        self,
        base_logits: torch.Tensor,  # [B, V]
        h_cur: torch.Tensor,        # [B, D]
        prev_emb: torch.Tensor,     # [B, D]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full 128k dense Markov refinement (baseline comparison for latency audit)."""
        u, g = self.compute_latent_and_gate(h_cur, prev_emb)
        bias = F.linear(u.to(self.markov_w2.dtype), self.markov_w2).float()
        refined = base_logits.float() + g.float() * bias
        return refined, u, g


class DSparkHead(nn.Module):
    """Head A: 4-Layer Parallel Block DSpark Speculative Head with Gated Markov + FP32 Confidence."""

    def __init__(self, cfg: DSparkConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        n_taps = len(cfg.tap_layers)

        # Independent RMSNorm (fc_norm) per tapped LFM3 layer BEFORE concatenation
        self.tap_norms = nn.ModuleList([RMSNorm(D) for _ in range(n_taps)])
        self.ctx_fc = nn.Linear(n_taps * D, D, bias=False)
        self.ctx_norm = RMSNorm(D)
        nn.init.normal_(self.ctx_fc.weight, std=0.01)

        # Independent RMSNorm on anchor context & token embedding BEFORE fusion
        self.anchor_ctx_norm = RMSNorm(D)
        self.emb_norm = RMSNorm(D)
        self.block_in_fc = nn.Linear(2 * D, D, bias=False)
        self.block_in_norm = RMSNorm(D)
        nn.init.normal_(self.block_in_fc.weight, std=0.01)

        self.mask_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.slot_embed = nn.Embedding(cfg.block_size, D)
        nn.init.normal_(self.slot_embed.weight, std=0.02)

        # 4-layer context-KV joint attention backbone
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
                    joint_context_kv=True,
                    lfm3_interleaved_half=cfg.lfm3_interleaved_half,
                )
                for _ in range(cfg.num_layers)
            ]
        )

        # Post-norm output feedback (norm_output=True)
        self.out_norm = RMSNorm(D) if cfg.norm_output else nn.Identity()

        # Sequential Gated Markov Head (r=256)
        self.markov_head = GatedMarkovHead(D, cfg.vocab_size, cfg.markov_rank)

        # Strictly FP32 Confidence Head
        self.confidence_head = DSparkConfidenceHead(D, cfg.markov_rank, cfg.block_size)

    def keep_confidence_fp32(self):
        self.confidence_head.float()
        return self

    @torch.no_grad()
    def warmstart_from_target(self, target) -> None:
        src_layers = target.get_full_attn_warmstart_layers(self.cfg.num_layers)
        for dst, src in zip(self.layers, src_layers):
            dst.init_from_lfm3_full_attn_layer(src)
        if isinstance(self.out_norm, RMSNorm) and hasattr(target.final_norm, "weight"):
            self.out_norm.weight.copy_(target.final_norm.weight)

    def encode_context(self, taps: Dict[int, torch.Tensor]) -> torch.Tensor:
        normed = [
            norm(taps[layer_idx])
            for norm, layer_idx in zip(self.tap_norms, self.cfg.tap_layers)
        ]
        # Residual from deepest normalized tap keeps RMS ~1.0 at step 0 (prevents 1/std grad spike through ctx_norm)
        return self.ctx_norm(normed[-1] + self.ctx_fc(torch.cat(normed, dim=-1)))

    def _build_train_masks(
        self,
        L_ctx: int,
        L_blk: int,
        phase: int,
        device: torch.device,
        attn_backend: str,
    ):
        """
        DSpark Joint Context-KV + Block Mask with Window Eraser (S=64 sinks + W=4096):
          Query q in 0..L_blk-1 belongs to block b = q // K starting at s_b = phase + b * K,
          logical pos pos_q = s_b + (q % K).
          KV index kv in 0 .. L_ctx + L_blk - 1:
            - kv < L_ctx (context): kv < s_b AND (kv < S_SINKS OR (pos_q - kv) < W_WINDOW)
            - kv >= L_ctx (block):  (kv - L_ctx) // K == b
        """
        K = self.cfg.block_size
        S = self.cfg.num_sinks
        W = self.cfg.window_size

        if attn_backend == "flex" and HAS_FLEX_ATTENTION:
            def mask_mod(b, h, q_idx, kv_idx):
                b_q = q_idx // K
                s_q = phase + b_q * K
                pos_q = s_q + (q_idx % K)
                is_ctx = kv_idx < L_ctx
                ctx_ok = (kv_idx < s_q) & ((kv_idx < S) | ((pos_q - kv_idx) < W))
                blk_ok = ((kv_idx - L_ctx) // K) == b_q
                return torch.where(is_ctx, ctx_ok, blk_ok)

            block_mask = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=L_blk, KV_LEN=L_ctx + L_blk, device=device
            )
            return block_mask, None

        q_idx = torch.arange(L_blk, device=device)
        b_q = q_idx // K
        s_q = phase + b_q * K
        pos_q = s_q + (q_idx % K)

        kv_ctx = torch.arange(L_ctx, device=device)[None, :]  # [1, L_ctx]
        ctx_ok = (kv_ctx < s_q[:, None]) & ((kv_ctx < S) | ((pos_q[:, None] - kv_ctx) < W))

        j_blk = torch.arange(L_blk, device=device)[None, :]
        blk_ok = (j_blk // K) == b_q[:, None]

        sdpa_mask = torch.cat([ctx_ok, blk_ok], dim=1)[None, None, :, :]  # [1, 1, L_blk, L_ctx+L_blk]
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
        phase: Optional[int] = None,
        q_chunk_size: int = 0,
        target_cache=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L = input_ids.shape
        K = self.cfg.block_size
        device = input_ids.device

        # Choose block phase in [1, K] so s_b >= 1 (context [0..s_b-1] non-empty)
        # and every block position s_b + k has target next token at s_b + k + 1 < L
        if phase is None:
            phase = int(torch.randint(1, K + 1, (1,)).item())
        usable = L - 1 - phase
        n_blocks = usable // K
        if n_blocks <= 0:
            raise ValueError(f"Sequence length {L} too short for DSpark block_size={K}")
        L_blk = n_blocks * K

        # 1. Context encoding with independent per-tap RMSNorm
        ctx = self.encode_context(taps)  # [B, L, D]

        # 2. Construct parallel block inputs for positions phase .. phase + L_blk - 1
        # Slot k=0 at pos s_b receives (C[s_b - 1], emb(x[s_b]))
        # Slots k=1..K-1 at pos s_b + k receive (C[s_b - 1], mask_embed) + slot_embed[k]
        block_starts = torch.arange(n_blocks, device=device) * K + phase  # [n_blocks]
        anchor_ctx_idx = (block_starts - 1).repeat_interleave(K)          # [L_blk]
        blk_pos_idx = torch.arange(phase, phase + L_blk, device=device)   # [L_blk]
        slot_ids_1d = torch.arange(L_blk, device=device) % K              # [L_blk]

        anchor_ctx = ctx[:, anchor_ctx_idx, :]  # [B, L_blk, D]
        # Token input: real anchor emb at k=0, learnable mask_embed at k=1..K-1
        real_tok_emb = input_embeds[:, blk_pos_idx, :]  # [B, L_blk, D]
        is_k0 = (slot_ids_1d == 0).view(1, L_blk, 1)
        tok_in_emb = torch.where(is_k0, real_tok_emb, self.mask_embed.to(real_tok_emb.dtype).expand(B, L_blk, -1))

        h = self.block_in_norm(
            self.anchor_ctx_norm(anchor_ctx)
            + self.block_in_fc(
                torch.cat([self.anchor_ctx_norm(anchor_ctx), self.emb_norm(tok_in_emb)], dim=-1)
            )
            + self.slot_embed(slot_ids_1d).unsqueeze(0).to(real_tok_emb.dtype)
        )

        # 3. Partial RoPE with Anchor-Offset positions
        pos_ids_blk = pos_ids[:, blk_pos_idx]  # [B, L_blk]
        cos_ctx, sin_ctx, rot_dim = compute_partial_rope_cos_sin(
            pos_ids, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        cos_q, sin_q, _ = compute_partial_rope_cos_sin(
            pos_ids_blk, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )

        # 4. Joint Context-KV + Block Mask
        block_mask, sdpa_mask = self._build_train_masks(L, L_blk, phase, device, attn_backend)

        # 5. 4-Layer DSpark Backbone
        for layer in self.layers:
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                ctx=ctx,
                rope_cos_ctx=cos_ctx,
                rope_sin_ctx=sin_ctx,
                block_mask=block_mask,
                sdpa_mask=sdpa_mask,
                attn_backend=attn_backend,
                q_chunk_size=q_chunk_size,
            )

        h_out = self.out_norm(h)  # [B, L_blk, D]

        # 6. Sequential Gated Markov Head (teacher-forced prev token x[s_b + k] for k >= 1; gate=0 at k=0)
        # Note: slot k at blk_pos_idx predicts x[blk_pos_idx + 1] matching target h_final_normed[blk_pos_idx].
        # For k >= 1, the token drafted by slot k-1 is x[blk_pos_idx] (the exact token at blk_pos_idx)!
        prev_emb_tf = input_embeds[:, blk_pos_idx, :]  # [B, L_blk, D]
        active_markov = (slot_ids_1d > 0).view(1, L_blk, 1).to(h_out.dtype)
        u_markov, gate_markov = self.markov_head.compute_latent_and_gate(
            h_out, prev_emb_tf, active_mask=active_markov
        )

        # 7. Chunked 128k KL + CE + TV + Aux-Base-KL loss
        N = B * L_blk
        h_pred_flat = h_out.reshape(N, self.cfg.d_model)
        u_flat = u_markov.reshape(N, self.cfg.markov_rank)
        g_flat = gate_markov.reshape(N, 1)
        tgt_ids_flat = input_ids[:, blk_pos_idx + 1].reshape(N)

        slot_ids_flat = slot_ids_1d.unsqueeze(0).expand(B, L_blk).reshape(N)
        slot_weights = (self.cfg.pos_decay ** slot_ids_flat.float())  # [N]

        if target_cache is not None:
            K_t = target_cache.top_idx.shape[-1]
            top_idx_flat = target_cache.top_idx[:, blk_pos_idx, :].reshape(N, K_t)
            top_p_flat = target_cache.top_p[:, blk_pos_idx, :].reshape(N, K_t)
            top_lp_flat = target_cache.top_log_p[:, blk_pos_idx, :].reshape(N, K_t)
            tgt_top1_flat = target_cache.top1[:, blk_pos_idx].reshape(N)
            h_tgt_flat = None
        else:
            top_idx_flat = top_p_flat = top_lp_flat = tgt_top1_flat = None
            h_tgt_flat = h_final_normed[:, blk_pos_idx, :].reshape(N, self.cfg.d_model)

        distill_loss, stats = chunked_markov_distill_loss(
            h_pred=h_pred_flat,
            u_markov=u_flat,
            gate_markov=g_flat,
            h_tgt=h_tgt_flat,
            target_ids=tgt_ids_flat,
            weights=slot_weights,
            lm_head_weight=lm_head_weight,
            markov_w2=self.markov_head.markov_w2,
            chunk_size=self.cfg.chunk_size,
            w_kl=self.cfg.w_kl,
            w_ce=self.cfg.w_ce,
            w_tv=self.cfg.w_tv,
            w_base_aux=self.cfg.w_base_aux,
            top_idx=top_idx_flat,
            top_p=top_p_flat,
            top_log_p=top_lp_flat,
            tgt_top1=tgt_top1_flat,
        )

        # 8. Strictly FP32 Confidence Head BCE Loss
        acc_target = (stats["pred_top1"] == stats["tgt_top1"]).to(torch.float32).detach()
        conf_logits = self.confidence_head(
            h_pred_flat.detach(), u_flat.detach(), g_flat.detach(), slot_ids_flat
        )
        conf_loss = F.binary_cross_entropy_with_logits(conf_logits, acc_target)

        total_loss = distill_loss + self.cfg.w_conf * conf_loss

        # Telemetry per slot k=1..K
        metrics: Dict[str, float] = {
            "loss": float(total_loss.detach().item()),
            "kl": float(stats["kl"].item()),
            "ce": float(stats["ce"].item()),
            "tv": float(stats["tv"].item()),
            "base_kl": float(stats["base_kl"].item()),
            "conf_bce": float(conf_loss.detach().item()),
            "mean_gate": float(g_flat.detach().float().mean().item()),
            "mean_conf": float(torch.sigmoid(conf_logits.detach()).mean().item()),
        }
        match_markov = (stats["pred_top1"] == stats["tgt_top1"]).float()
        match_base = (stats["base_top1"] == stats["tgt_top1"]).float()
        for k in range(K):
            mk = slot_ids_flat == k
            metrics[f"acc_k{k+1}"] = float(match_markov[mk].mean().item())
            metrics[f"base_acc_k{k+1}"] = float(match_base[mk].mean().item())

        return total_loss, metrics

    def forward(self, *args, **kwargs):
        return self.forward_train(*args, **kwargs)

    @torch.no_grad()
    def draft_k_tokens(
        self,
        ctx_taps: Dict[int, torch.Tensor],  # tap_idx -> [B, P, D] (P >= 1)
        anchor_token_id: torch.Tensor,      # [B] int64 (token x[P])
        pos_ids_ctx: torch.Tensor,          # [B, P] int64
        anchor_pos: torch.Tensor,           # [B] int64 (pos of x[P], typically pos_ids_ctx[:,-1] + 1)
        embed_weight: torch.Tensor,         # [V, D]
        lm_head_weight: torch.Tensor,       # [V, D]
        mode: str = "topk64",               # "topk64" (fast gathered) | "dense" (full 128k) | "base"
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Real B=1 (or batched) K=8 drafting with Window Eraser (S=64 sinks + W=4096)
        and either top-64 gathered Markov bias or dense 128k Markov bias.
        """
        B, P, _ = ctx_taps[self.cfg.tap_layers[0]].shape
        K = self.cfg.block_size
        S = self.cfg.num_sinks
        W = self.cfg.window_size
        device = anchor_token_id.device

        # Apply Window Eraser to context if P > S + W
        if P > S + W:
            keep_idx = torch.cat(
                [
                    torch.arange(0, S, device=device),
                    torch.arange(P - W, P, device=device),
                ]
            )
            ctx_taps_win = {k: v[:, keep_idx, :] for k, v in ctx_taps.items()}
            pos_ctx_win = pos_ids_ctx[:, keep_idx]
        else:
            ctx_taps_win = ctx_taps
            pos_ctx_win = pos_ids_ctx

        ctx = self.encode_context(ctx_taps_win)  # [B, P_win, D]
        anchor_ctx = ctx[:, -1:, :].expand(B, K, -1)  # [B, K, D]

        anchor_emb = F.embedding(anchor_token_id, embed_weight).unsqueeze(1)  # [B, 1, D]
        mask_embs = self.mask_embed.to(anchor_emb.dtype).expand(B, K - 1, -1)
        tok_in_emb = torch.cat([anchor_emb, mask_embs], dim=1)  # [B, K, D]

        slot_ids = torch.arange(K, device=device)
        h = self.block_in_norm(
            self.anchor_ctx_norm(anchor_ctx)
            + self.block_in_fc(
                torch.cat([self.anchor_ctx_norm(anchor_ctx), self.emb_norm(tok_in_emb)], dim=-1)
            )
            + self.slot_embed(slot_ids).unsqueeze(0).to(anchor_emb.dtype)
        )

        pos_q = anchor_pos.unsqueeze(1) + slot_ids.unsqueeze(0)  # [B, K]
        cos_ctx, sin_ctx, rot_dim = compute_partial_rope_cos_sin(
            pos_ctx_win, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        cos_q, sin_q, _ = compute_partial_rope_cos_sin(
            pos_q, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )

        # No mask needed at single-block inference: all retained ctx tokens < anchor & all K block tokens bidirectional!
        for layer in self.layers:
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                ctx=ctx,
                rope_cos_ctx=cos_ctx,
                rope_sin_ctx=sin_ctx,
                attn_backend="sdpa",
                is_causal=False,
            )

        h_out = self.out_norm(h)  # [B, K, D]

        # Single batched base lm_head projection for all K=8 slots
        base_logits = F.linear(h_out.to(lm_head_weight.dtype), lm_head_weight)  # [B, K, V]

        draft_tokens = torch.empty((B, K), device=device, dtype=torch.long)
        draft_probs_selected = torch.empty((B, K), device=device, dtype=torch.float32)
        conf_probs = torch.empty((B, K), device=device, dtype=torch.float32)
        # Store full or topk candidate distributions for exact T>0 rejection sampling
        full_logits_out: Optional[List[torch.Tensor]] = [] if mode != "topk64" else None
        topk_idx_all = None
        topk_logits_all: List[torch.Tensor] = []

        if mode == "topk64":
            topk_vals_all, topk_idx_all = base_logits.topk(self.cfg.draft_topk, dim=-1)  # [B, K, 64]

        # Slot k = 0 (pure base logits, already conditioned on anchor_token_id)
        if mode == "topk64":
            l0 = topk_vals_all[:, 0, :].float()
            topk_logits_all.append(l0)
            if temperature > 0.0:
                p0 = F.softmax(l0 / temperature, dim=-1)
                sel = torch.multinomial(p0, num_samples=1).squeeze(-1)
                tok0 = topk_idx_all[:, 0, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                prob0 = p0.gather(1, sel.unsqueeze(-1)).squeeze(-1)
            else:
                sel = l0.argmax(dim=-1)
                tok0 = topk_idx_all[:, 0, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                prob0 = F.softmax(l0, dim=-1).gather(1, sel.unsqueeze(-1)).squeeze(-1)
        else:
            l0 = base_logits[:, 0, :].float()
            full_logits_out.append(l0)
            if temperature > 0.0:
                p0 = F.softmax(l0 / temperature, dim=-1)
                tok0 = torch.multinomial(p0, num_samples=1).squeeze(-1)
                prob0 = p0.gather(1, tok0.unsqueeze(-1)).squeeze(-1)
            else:
                tok0 = l0.argmax(dim=-1)
                prob0 = F.softmax(l0, dim=-1).gather(1, tok0.unsqueeze(-1)).squeeze(-1)

        draft_tokens[:, 0] = tok0
        draft_probs_selected[:, 0] = prob0

        # Confidence at k=0 (zero Markov latent/gate)
        zero_u = torch.zeros((B, self.cfg.markov_rank), device=device, dtype=h_out.dtype)
        zero_g = torch.zeros((B, 1), device=device, dtype=h_out.dtype)
        conf_probs[:, 0] = torch.sigmoid(
            self.confidence_head(h_out[:, 0, :], zero_u, zero_g, torch.zeros((B,), device=device, dtype=torch.long))
        )

        # Sequential Gated Markov refinement for slots k = 1 .. K-1
        prev_tok = tok0
        for k in range(1, K):
            prev_emb = F.embedding(prev_tok, embed_weight)
            h_k = h_out[:, k, :]
            if mode == "topk64":
                refined, u_k, g_k = self.markov_head.refine_topk(
                    topk_vals_all[:, k, :], topk_idx_all[:, k, :], h_k, prev_emb
                )
                topk_logits_all.append(refined)
                if temperature > 0.0:
                    pk = F.softmax(refined / temperature, dim=-1)
                    sel = torch.multinomial(pk, num_samples=1).squeeze(-1)
                    tok_k = topk_idx_all[:, k, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                    prob_k = pk.gather(1, sel.unsqueeze(-1)).squeeze(-1)
                else:
                    sel = refined.argmax(dim=-1)
                    tok_k = topk_idx_all[:, k, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                    prob_k = F.softmax(refined, dim=-1).gather(1, sel.unsqueeze(-1)).squeeze(-1)
            elif mode == "dense":
                refined, u_k, g_k = self.markov_head.refine_dense(base_logits[:, k, :], h_k, prev_emb)
                full_logits_out.append(refined)
                if temperature > 0.0:
                    pk = F.softmax(refined / temperature, dim=-1)
                    tok_k = torch.multinomial(pk, num_samples=1).squeeze(-1)
                    prob_k = pk.gather(1, tok_k.unsqueeze(-1)).squeeze(-1)
                else:
                    tok_k = refined.argmax(dim=-1)
                    prob_k = F.softmax(refined, dim=-1).gather(1, tok_k.unsqueeze(-1)).squeeze(-1)
            else:
                lk = base_logits[:, k, :].float()
                full_logits_out.append(lk)
                u_k, g_k = zero_u, zero_g
                if temperature > 0.0:
                    pk = F.softmax(lk / temperature, dim=-1)
                    tok_k = torch.multinomial(pk, num_samples=1).squeeze(-1)
                    prob_k = pk.gather(1, tok_k.unsqueeze(-1)).squeeze(-1)
                else:
                    tok_k = lk.argmax(dim=-1)
                    prob_k = F.softmax(lk, dim=-1).gather(1, tok_k.unsqueeze(-1)).squeeze(-1)

            draft_tokens[:, k] = tok_k
            draft_probs_selected[:, k] = prob_k
            conf_probs[:, k] = torch.sigmoid(
                self.confidence_head(h_k, u_k, g_k, torch.full((B,), k, device=device, dtype=torch.long))
            )
            prev_tok = tok_k

        out: Dict[str, torch.Tensor] = {
            "draft_tokens": draft_tokens,
            "draft_probs": draft_probs_selected,
            "conf_probs": conf_probs,
        }
        if mode == "topk64":
            out["topk_idx"] = topk_idx_all
            out["topk_logits"] = torch.stack(topk_logits_all, dim=1)  # [B, K, 64]
        else:
            out["logits"] = torch.stack(full_logits_out, dim=1)  # [B, K, V]
        return out

    @torch.no_grad()
    def prefill_context_kv(
        self,
        ctx_taps: Dict[int, torch.Tensor],  # tap_idx -> [B, P, D]
        pos_ids_ctx: torch.Tensor,          # [B, P]
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Precompute windowed context KV cache across all 4 layers for realistic B=1 draft latency."""
        B, P, _ = ctx_taps[self.cfg.tap_layers[0]].shape
        S, W = self.cfg.num_sinks, self.cfg.window_size
        device = pos_ids_ctx.device
        if P > S + W:
            keep_idx = torch.cat([torch.arange(0, S, device=device), torch.arange(P - W, P, device=device)])
            ctx_taps = {k: v[:, keep_idx, :] for k, v in ctx_taps.items()}
            pos_ids_ctx = pos_ids_ctx[:, keep_idx]

        ctx = self.encode_context(ctx_taps)  # [B, P_win, D]
        cos_ctx, sin_ctx, rot_dim = compute_partial_rope_cos_sin(
            pos_ids_ctx, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        from .common import apply_partial_rope
        kv_list = []
        for layer in self.layers:
            L_ctx = ctx.shape[1]
            ctx_n = layer.ctx_kv_norm(ctx)
            k_ctx = layer.ctx_k_proj(ctx_n).view(B, L_ctx, layer.n_kv_heads, layer.head_dim)
            v_ctx = layer.ctx_v_proj(ctx_n).view(B, L_ctx, layer.n_kv_heads, layer.head_dim)
            k_ctx = apply_partial_rope(layer.k_norm(k_ctx), cos_ctx, sin_ctx, rot_dim).transpose(1, 2)
            v_ctx = v_ctx.transpose(1, 2)
            kv_list.append((k_ctx, v_ctx))
        return ctx[:, -1:, :], kv_list

    @torch.no_grad()
    def draft_k_tokens_cached(
        self,
        anchor_ctx: torch.Tensor,                             # [B, 1, D]
        ctx_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]], # per-layer (k_ctx, v_ctx)
        anchor_token_id: torch.Tensor,                        # [B]
        anchor_pos: torch.Tensor,                             # [B]
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        mode: str = "topk64",
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Realistic steady-state B=1 K=8 draft step using prefilled context KV cache."""
        B = anchor_token_id.shape[0]
        K = self.cfg.block_size
        device = anchor_token_id.device

        anchor_emb = F.embedding(anchor_token_id, embed_weight).unsqueeze(1)
        mask_embs = self.mask_embed.to(anchor_emb.dtype).expand(B, K - 1, -1)
        tok_in_emb = torch.cat([anchor_emb, mask_embs], dim=1)

        slot_ids = torch.arange(K, device=device)
        h = self.block_in_norm(
            self.anchor_ctx_norm(anchor_ctx.expand(B, K, -1))
            + self.block_in_fc(
                torch.cat([self.anchor_ctx_norm(anchor_ctx.expand(B, K, -1)), self.emb_norm(tok_in_emb)], dim=-1)
            )
            + self.slot_embed(slot_ids).unsqueeze(0).to(anchor_emb.dtype)
        )

        pos_q = anchor_pos.unsqueeze(1) + slot_ids.unsqueeze(0)
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_q, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        for layer, kv_c in zip(self.layers, ctx_kv_cache):
            h = layer(
                h,
                rope_cos_q=cos_q,
                rope_sin_q=sin_q,
                rotary_dim=rot_dim,
                kv_cache=kv_c,
                attn_backend="sdpa",
                is_causal=False,
            )

        h_out = self.out_norm(h)
        base_logits = F.linear(h_out.to(lm_head_weight.dtype), lm_head_weight)

        draft_tokens = torch.empty((B, K), device=device, dtype=torch.long)
        if mode == "topk64":
            topk_vals_all, topk_idx_all = base_logits.topk(self.cfg.draft_topk, dim=-1)
            l0 = topk_vals_all[:, 0, :].float()
            sel = l0.argmax(dim=-1) if temperature <= 0.0 else torch.multinomial(F.softmax(l0 / temperature, dim=-1), 1).squeeze(-1)
            tok0 = topk_idx_all[:, 0, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
        else:
            l0 = base_logits[:, 0, :].float()
            tok0 = l0.argmax(dim=-1) if temperature <= 0.0 else torch.multinomial(F.softmax(l0 / temperature, dim=-1), 1).squeeze(-1)

        draft_tokens[:, 0] = tok0
        prev_tok = tok0
        for k in range(1, K):
            prev_emb = F.embedding(prev_tok, embed_weight)
            h_k = h_out[:, k, :]
            if mode == "topk64":
                refined, _, _ = self.markov_head.refine_topk(topk_vals_all[:, k, :], topk_idx_all[:, k, :], h_k, prev_emb)
                sel = refined.argmax(dim=-1) if temperature <= 0.0 else torch.multinomial(F.softmax(refined / temperature, dim=-1), 1).squeeze(-1)
                tok_k = topk_idx_all[:, k, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
            elif mode == "dense":
                refined, _, _ = self.markov_head.refine_dense(base_logits[:, k, :], h_k, prev_emb)
                tok_k = refined.argmax(dim=-1) if temperature <= 0.0 else torch.multinomial(F.softmax(refined / temperature, dim=-1), 1).squeeze(-1)
            else:
                lk = base_logits[:, k, :].float()
                tok_k = lk.argmax(dim=-1) if temperature <= 0.0 else torch.multinomial(F.softmax(lk / temperature, dim=-1), 1).squeeze(-1)
            draft_tokens[:, k] = tok_k
            prev_tok = tok_k

        return {"draft_tokens": draft_tokens}
