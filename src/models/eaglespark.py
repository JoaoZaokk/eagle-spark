"""
Round 3 Champion Candidate — EAGLE-Spark L=4 (`~147.86M` trainable params):
Fuses the empirically verified winners of P-EAGLE L=4 and DSpark L=4 (#54 diagnosis):
  1. Backbone = P-EAGLE L=4 COD (`113.45M` params):
       - 8x higher k1 training density (100% real tokens as k1 anchors)
       - Raw 5D -> D fusion (independent fc_norms on [L2, L14, L22, L23] + emb_norm)
       - Full 4-layer causal prefix KV with emb(x) (zero k=0 mask bleed!)
       - S=64 pinned sinks + W=4096 sliding window + Anchor-Offset [0..63] + Delta~U(64,262144)
       - Fixed single-decay COD Sampling: pos_decay=1.0, cod_r=0.75, cod_r_min=0.25
  2. Sequential Gated Markov Head (`r=256`, `+33.82M`, `top-64` gathered inference) +
     FP32 DSparkConfidenceHead (`+0.59M`) attached directly onto COD mask slots (depth_k >= 1):
       - Prev-token dropout (`p_prev_drop=0.20`): replaces teacher-forced prev_emb with
         mask_token_emb on 20% of mask slots so gate never saturates to 0.9998 and learns
         noise recovery when d_{k-1} errs!
       - Anti-lazy-backbone: w_base_aux=0.6 + optional detach_h_for_markov during early steps
         so base top-64 recall stays high (closing topk64 vs dense coding T=0.6 gap!).
  3. Supports warm-starting the entire 113.45M backbone directly from a trained P-EAGLE L=4
     checkpoint (`load_peagle_backbone()`) for rapid Round 3 validation!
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
from .dspark import DSparkConfidenceHead, GatedMarkovHead
from .losses import chunked_markov_distill_loss
from .peagle import CODLayout, build_cod_sequence


@dataclass
class EagleSparkConfig:
    num_layers: int = 4
    d_model: int = 2048
    d_ff: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 128000
    block_size: int = 8
    cod_r: float = 0.75
    cod_r_min: float = 0.25
    pos_decay: float = 1.0          # Single decay via COD only (fixes P-EAGLE double-decay!)
    markov_rank: int = 256
    draft_topk: int = 64
    p_prev_drop: float = 0.20       # Exposure-bias & gate-saturation fix (#54)
    w_kl: float = 1.0
    w_ce: float = 0.1
    w_tv: float = 0.2
    w_base_aux: float = 0.6         # Stronger aux base KL keeps top-64 recall sharp
    w_conf: float = 0.2
    num_sinks: int = 64
    window_size: int = 4096
    partial_rotary_factor: float = 0.5
    rope_theta: float = 1_000_000.0
    norm_output: bool = True
    tap_layers: Tuple[int, ...] = (2, 14, 22, 23)
    chunk_size: int = 1024
    dropout: float = 0.0
    lfm3_interleaved_half: bool = False


class EagleSparkHead(nn.Module):
    """Round 3 Champion Candidate: P-EAGLE L=4 COD Backbone + Top-64 Gated Markov + FP32 Confidence."""

    def __init__(self, cfg: EagleSparkConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        n_taps = len(cfg.tap_layers)

        # Identical backbone parameter names to PEagleHead for 1:1 warm-start compatibility!
        self.mask_hidden = nn.Parameter(torch.randn(1, 1, n_taps * D) * 0.02)
        self.mask_token_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.slot_embed = nn.Embedding(cfg.block_size, D)
        nn.init.normal_(self.slot_embed.weight, std=0.01)

        self.fc_norms = nn.ModuleList([RMSNorm(D) for _ in range(n_taps)])
        self.emb_norm = RMSNorm(D)
        self.fc = nn.Linear((n_taps + 1) * D, D, bias=False)
        self.fc_out_norm = RMSNorm(D)
        nn.init.normal_(self.fc.weight, std=0.01)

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
        self.out_norm = RMSNorm(D) if cfg.norm_output else nn.Identity()

        # Sequential Gated Markov Head (r=256) + FP32 Confidence Head on COD mask slots (k >= 1)
        self.markov_head = GatedMarkovHead(D, cfg.vocab_size, cfg.markov_rank)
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

    @torch.no_grad()
    def load_peagle_backbone(self, peagle_ckpt_path: str) -> Tuple[int, int]:
        blob = torch.load(peagle_ckpt_path, map_location="cpu", weights_only=False)
        sd = blob["state_dict"]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # Only markov_head.* and confidence_head.* should be missing
        bad_missing = [k for k in missing if not (k.startswith("markov_head.") or k.startswith("confidence_head."))]
        assert not bad_missing and not unexpected, f"Backbone load mismatch: missing={bad_missing}, unexpected={unexpected}"
        return int(blob.get("step", -1)), int(blob.get("tokens_seen", 0))

    def fuse_inputs(self, h_4d: torch.Tensor, tok_emb: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        D = self.cfg.d_model
        chunks = h_4d.split(D, dim=-1)
        normed_h = [norm(c) for norm, c in zip(self.fc_norms, chunks)]
        normed_e = self.emb_norm(tok_emb)
        fused = normed_h[-1] + self.fc(torch.cat(normed_h + [normed_e], dim=-1))
        fused = fused + self.slot_embed(slot_ids).unsqueeze(0).to(fused.dtype)
        return self.fc_out_norm(fused)

    def _build_cod_masks(self, layout: CODLayout, device: torch.device, attn_backend: str):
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

            return create_block_mask(mask_mod, B=None, H=None, Q_LEN=L_total, KV_LEN=L_total, device=device), None

        q_m, kv_m = is_mask[:, None], is_mask[None, :]
        q_a, kv_a = anchor[:, None], anchor[None, :]
        q_d, kv_d = depth[:, None], depth[None, :]
        q_p, kv_p = lpos[:, None], lpos[None, :]
        win_ok = (kv_p < S) | ((q_p - kv_p) < W)
        sdpa_mask = (
            ((~q_m) & (~kv_m) & (kv_p <= q_p) & win_ok)
            | (q_m & (~kv_m) & (kv_p <= q_a) & win_ok)
            | (q_m & kv_m & (kv_a == q_a) & (kv_d <= q_d))
        )[None, None, :, :]
        return None, sdpa_mask

    def forward_train(
        self,
        input_ids: torch.Tensor,
        taps: Dict[int, torch.Tensor],
        h_final_normed: torch.Tensor,
        input_embeds: torch.Tensor,
        pos_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        attn_backend: str = "flex",
        q_chunk_size: int = 512,
        target_cache=None,
        detach_h_for_markov: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L = input_ids.shape
        device = input_ids.device
        K = self.cfg.block_size

        layout = build_cod_sequence(
            seq_len=L, block_size=K, cod_r=self.cfg.cod_r, cod_r_min=self.cfg.cod_r_min, device=device
        )
        L_real = layout.L_real
        n_masks = layout.L_total - L_real

        real_h4d = torch.cat([taps[idx][:, :L_real, :] for idx in self.cfg.tap_layers], dim=-1)
        real_tok_emb = input_embeds[:, 1 : L_real + 1, :]
        if n_masks > 0:
            mask_h4d = self.mask_hidden.to(real_h4d.dtype).expand(B, n_masks, -1)
            mask_emb = self.mask_token_emb.to(real_tok_emb.dtype).expand(B, n_masks, -1)
            packed_h4d = torch.cat([real_h4d, mask_h4d], dim=1)
            packed_emb = torch.cat([real_tok_emb, mask_emb], dim=1)
        else:
            packed_h4d, packed_emb = real_h4d, real_tok_emb

        h = self.fuse_inputs(packed_h4d, packed_emb, layout.depth_k)
        rope_pos = pos_ids[:, layout.anchor_idx] + layout.depth_k.unsqueeze(0)
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            rope_pos, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        block_mask, sdpa_mask = self._build_cod_masks(layout, device, attn_backend)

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

        # Gated Markov Head on COD mask slots (depth_k >= 1):
        # Target at COD token is input_ids[:, target_id_idx] (= logical_pos + 2).
        # Preceding drafted token d_{k-1} is input_ids[:, target_id_idx - 1] (= logical_pos + 1)!
        prev_emb_tf = input_embeds[:, layout.target_id_idx - 1, :]  # [B, L_total, D]
        if self.training and self.cfg.p_prev_drop > 0.0:
            drop_mask = (torch.rand((B, layout.L_total, 1), device=device) < self.cfg.p_prev_drop)
            prev_emb_tf = torch.where(
                drop_mask, self.mask_token_emb.to(prev_emb_tf.dtype).expand_as(prev_emb_tf), prev_emb_tf
            )

        active_markov = (layout.depth_k > 0).view(1, layout.L_total, 1).to(h_out.dtype)
        h_for_markov = h_out.detach() if detach_h_for_markov else h_out
        u_markov, gate_markov = self.markov_head.compute_latent_and_gate(
            h_for_markov, prev_emb_tf, active_mask=active_markov
        )

        N = B * layout.L_total
        h_pred_flat = h_out.reshape(N, self.cfg.d_model)
        u_flat = u_markov.reshape(N, self.cfg.markov_rank)
        g_flat = gate_markov.reshape(N, 1)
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

        distill_loss, stats = chunked_markov_distill_loss(
            h_pred=h_pred_flat,
            u_markov=u_flat,
            gate_markov=g_flat,
            h_tgt=h_tgt_flat,
            target_ids=tgt_ids_flat,
            weights=weights_flat,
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

        acc_target = (stats["pred_top1"] == stats["tgt_top1"]).to(torch.float32).detach()
        conf_logits = self.confidence_head(h_pred_flat.detach(), u_flat.detach(), g_flat.detach(), depth_flat)
        conf_loss = F.binary_cross_entropy_with_logits(conf_logits, acc_target)
        total_loss = distill_loss + self.cfg.w_conf * conf_loss

        mask_only = depth_flat > 0
        mean_gate_mask = float(g_flat.detach().float()[mask_only].mean().item()) if mask_only.any() else 0.0
        metrics: Dict[str, float] = {
            "loss": float(total_loss.detach().item()),
            "kl": float(stats["kl"].item()),
            "ce": float(stats["ce"].item()),
            "tv": float(stats["tv"].item()),
            "base_kl": float(stats["base_kl"].item()),
            "conf_bce": float(conf_loss.detach().item()),
            "cod_expansion": float(layout.expansion_ratio),
            "mean_gate_mask": mean_gate_mask,
            "mean_conf": float(torch.sigmoid(conf_logits.detach()).mean().item()),
        }
        match = (stats["pred_top1"] == stats["tgt_top1"]).float()
        match_base = (stats["base_top1"] == stats["tgt_top1"]).float()
        for k in range(K):
            mk = depth_flat == k
            metrics[f"acc_k{k+1}"] = float(match[mk].mean().item()) if mk.any() else 0.0
            metrics[f"base_acc_k{k+1}"] = float(match_base[mk].mean().item()) if mk.any() else 0.0
        return total_loss, metrics

    def forward(self, *args, **kwargs):
        return self.forward_train(*args, **kwargs)

    @torch.no_grad()
    def _decode_markov_from_h(
        self,
        h_draft: torch.Tensor,          # [B, K, D]
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        mode: str = "topk64",
        temperature: float = 0.0,
        return_probs_and_conf: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B, K, _ = h_draft.shape
        device = h_draft.device
        base_logits = F.linear(h_draft.to(lm_head_weight.dtype), lm_head_weight)  # [B, K, V]

        draft_tokens = torch.empty((B, K), device=device, dtype=torch.long)
        draft_probs = torch.empty((B, K), device=device, dtype=torch.float32) if return_probs_and_conf else None
        conf_probs = torch.empty((B, K), device=device, dtype=torch.float32) if return_probs_and_conf else None

        if mode == "topk64":
            topk_vals_all, topk_idx_all = base_logits.topk(self.cfg.draft_topk, dim=-1)
            l0 = topk_vals_all[:, 0, :].float()
            if temperature > 0.0:
                p0 = F.softmax(l0 / temperature, dim=-1)
                sel = torch.multinomial(p0, 1).squeeze(-1)
                tok0 = topk_idx_all[:, 0, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                prob0 = p0.gather(1, sel.unsqueeze(-1)).squeeze(-1)
            else:
                sel = l0.argmax(dim=-1)
                tok0 = topk_idx_all[:, 0, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                prob0 = F.softmax(l0, dim=-1).gather(1, sel.unsqueeze(-1)).squeeze(-1) if return_probs_and_conf else None
        else:
            l0 = base_logits[:, 0, :].float()
            if temperature > 0.0:
                p0 = F.softmax(l0 / temperature, dim=-1)
                tok0 = torch.multinomial(p0, 1).squeeze(-1)
                prob0 = p0.gather(1, tok0.unsqueeze(-1)).squeeze(-1)
            else:
                tok0 = l0.argmax(dim=-1)
                prob0 = F.softmax(l0, dim=-1).gather(1, tok0.unsqueeze(-1)).squeeze(-1) if return_probs_and_conf else None

        draft_tokens[:, 0] = tok0
        if return_probs_and_conf:
            draft_probs[:, 0] = prob0
            zero_u = torch.zeros((B, self.cfg.markov_rank), device=device, dtype=h_draft.dtype)
            zero_g = torch.zeros((B, 1), device=device, dtype=h_draft.dtype)
            conf_probs[:, 0] = torch.sigmoid(
                self.confidence_head(h_draft[:, 0, :], zero_u, zero_g, torch.zeros((B,), device=device, dtype=torch.long))
            )

        if mode == "base" and temperature <= 0.0 and not return_probs_and_conf:
            draft_tokens[:, 1:] = base_logits[:, 1:, :].argmax(dim=-1)
            return {"draft_tokens": draft_tokens}

        # Fast path for topk64 cached inference (100% mathematically identical, zero weight change):
        # Pre-gather all (K-1)*64 rows of markov_w2 and pre-compute h-side of markov_w1/gate ONCE!
        if mode == "topk64" and not return_probs_and_conf:
            mh = self.markov_head
            D = self.cfg.d_model
            h_tail = mh.h_norm(h_draft[:, 1:, :])  # [B, K-1, D]
            w1_h, w1_e = mh.markov_w1.weight[:, :D], mh.markov_w1.weight[:, D:]
            wg_h, wg_e = mh.markov_gate.weight[:, :D], mh.markov_gate.weight[:, D:]
            u_h_all = F.linear(h_tail, w1_h)                     # [B, K-1, r]
            g_h_all = F.linear(h_tail, wg_h, mh.markov_gate.bias)  # [B, K-1, 1]
            # Single coalesced gather of (K-1)*64 rows from markov_w2 instead of 7 separate gathers
            w_sub_all = F.embedding(topk_idx_all[:, 1:, :], mh.markov_w2)  # [B, K-1, 64, r]
            prev_tok = tok0
            for j in range(K - 1):
                e_n = mh.emb_norm(F.embedding(prev_tok, embed_weight))  # [B, D]
                u_k = F.silu(u_h_all[:, j, :] + F.linear(e_n, w1_e))
                g_k = torch.sigmoid(g_h_all[:, j, :] + F.linear(e_n, wg_e))
                bias = torch.bmm(w_sub_all[:, j, :, :].float(), u_k.float().unsqueeze(-1)).squeeze(-1)
                refined = topk_vals_all[:, j + 1, :].float() + g_k.float() * bias
                if temperature > 0.0:
                    pk = F.softmax(refined / temperature, dim=-1)
                    sel = torch.multinomial(pk, 1).squeeze(-1)
                else:
                    sel = refined.argmax(dim=-1)
                tok_k = topk_idx_all[:, j + 1, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                draft_tokens[:, j + 1] = tok_k
                prev_tok = tok_k
            return {"draft_tokens": draft_tokens}

        prev_tok = tok0
        for k in range(1, K):
            h_k = h_draft[:, k, :]
            if mode == "topk64":
                prev_emb = F.embedding(prev_tok, embed_weight)
                refined, u_k, g_k = self.markov_head.refine_topk(
                    topk_vals_all[:, k, :], topk_idx_all[:, k, :], h_k, prev_emb
                )
                if temperature > 0.0:
                    pk = F.softmax(refined / temperature, dim=-1)
                    sel = torch.multinomial(pk, 1).squeeze(-1)
                    tok_k = topk_idx_all[:, k, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                    prob_k = pk.gather(1, sel.unsqueeze(-1)).squeeze(-1)
                else:
                    sel = refined.argmax(dim=-1)
                    tok_k = topk_idx_all[:, k, :].gather(1, sel.unsqueeze(-1)).squeeze(-1)
                    prob_k = F.softmax(refined, dim=-1).gather(1, sel.unsqueeze(-1)).squeeze(-1) if return_probs_and_conf else None
            elif mode == "dense":
                prev_emb = F.embedding(prev_tok, embed_weight)
                refined, u_k, g_k = self.markov_head.refine_dense(base_logits[:, k, :], h_k, prev_emb)
                if temperature > 0.0:
                    pk = F.softmax(refined / temperature, dim=-1)
                    tok_k = torch.multinomial(pk, 1).squeeze(-1)
                    prob_k = pk.gather(1, tok_k.unsqueeze(-1)).squeeze(-1)
                else:
                    tok_k = refined.argmax(dim=-1)
                    prob_k = F.softmax(refined, dim=-1).gather(1, tok_k.unsqueeze(-1)).squeeze(-1) if return_probs_and_conf else None
            else:
                lk = base_logits[:, k, :].float()
                if return_probs_and_conf:
                    u_k, g_k = zero_u, zero_g
                if temperature > 0.0:
                    pk = F.softmax(lk / temperature, dim=-1)
                    tok_k = torch.multinomial(pk, 1).squeeze(-1)
                    prob_k = pk.gather(1, tok_k.unsqueeze(-1)).squeeze(-1)
                else:
                    tok_k = lk.argmax(dim=-1)
                    prob_k = F.softmax(lk, dim=-1).gather(1, tok_k.unsqueeze(-1)).squeeze(-1) if return_probs_and_conf else None
            draft_tokens[:, k] = tok_k
            if return_probs_and_conf:
                draft_probs[:, k] = prob_k
                conf_probs[:, k] = torch.sigmoid(
                    self.confidence_head(h_k, u_k, g_k, torch.full((B,), k, device=device, dtype=torch.long))
                )
            prev_tok = tok_k

        out: Dict[str, torch.Tensor] = {"draft_tokens": draft_tokens}
        if return_probs_and_conf:
            out["draft_probs"] = draft_probs
            out["conf_probs"] = conf_probs
        return out

    @torch.no_grad()
    def draft_k_tokens(
        self,
        ctx_taps: Dict[int, torch.Tensor],
        ctx_tokens: torch.Tensor,
        pos_ids_ctx: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        mode: str = "topk64",
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B, P, _ = ctx_taps[self.cfg.tap_layers[0]].shape
        K = self.cfg.block_size
        S, W = self.cfg.num_sinks, self.cfg.window_size
        device = ctx_tokens.device

        if P > S + W:
            keep_idx = torch.cat([torch.arange(0, S, device=device), torch.arange(P - W, P, device=device)])
            real_h4d = torch.cat([ctx_taps[idx][:, keep_idx, :] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, keep_idx + 1], embed_weight)
            pos_real = pos_ids_ctx[:, keep_idx]
        else:
            real_h4d = torch.cat([ctx_taps[idx] for idx in self.cfg.tap_layers], dim=-1)
            real_tok_emb = F.embedding(ctx_tokens[:, 1 : P + 1], embed_weight)
            pos_real = pos_ids_ctx

        P_win = pos_real.shape[1]
        packed_h4d = torch.cat([real_h4d, self.mask_hidden.to(real_h4d.dtype).expand(B, K - 1, -1)], dim=1)
        packed_emb = torch.cat([real_tok_emb, self.mask_token_emb.to(real_tok_emb.dtype).expand(B, K - 1, -1)], dim=1)
        slot_ids = torch.cat([torch.zeros((P_win,), device=device, dtype=torch.long), torch.arange(1, K, device=device, dtype=torch.long)])
        h = self.fuse_inputs(packed_h4d, packed_emb, slot_ids)

        pos_masks = pos_real[:, -1:] + torch.arange(1, K, device=device, dtype=torch.long).unsqueeze(0)
        pos_all = torch.cat([pos_real, pos_masks], dim=1)
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_all, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        for layer in self.layers:
            h = layer(h, rope_cos_q=cos_q, rope_sin_q=sin_q, rotary_dim=rot_dim, attn_backend="sdpa", is_causal=True)
        h_draft = self.out_norm(h[:, P_win - 1 :, :])
        return self._decode_markov_from_h(h_draft, embed_weight, lm_head_weight, mode=mode, temperature=temperature)

    @torch.no_grad()
    def prefill_prefix_kv(self, ctx_taps, ctx_tokens, pos_ids_ctx, embed_weight):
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
        h = self.fuse_inputs(real_h4d, real_tok_emb, torch.zeros((P_win,), device=device, dtype=torch.long))
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_real, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        kv_list = []
        for layer in self.layers:
            h, kv = layer(h, rope_cos_q=cos_q, rope_sin_q=sin_q, rotary_dim=rot_dim, attn_backend="sdpa", is_causal=True, return_kv=True)
            kv_list.append(kv)
        return kv_list

    @torch.no_grad()
    def draft_k_tokens_cached(
        self,
        prefix_kv_cache,
        anchor_taps: Dict[int, torch.Tensor],
        anchor_token_id: torch.Tensor,
        anchor_pos: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        mode: str = "topk64",
        temperature: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = anchor_token_id.shape[0]
        K = self.cfg.block_size
        device = anchor_token_id.device
        anchor_h4d = torch.cat([anchor_taps[idx] for idx in self.cfg.tap_layers], dim=-1)
        anchor_emb = F.embedding(anchor_token_id, embed_weight).unsqueeze(1)
        packed_h4d = torch.cat([anchor_h4d, self.mask_hidden.to(anchor_h4d.dtype).expand(B, K - 1, -1)], dim=1)
        packed_emb = torch.cat([anchor_emb, self.mask_token_emb.to(anchor_emb.dtype).expand(B, K - 1, -1)], dim=1)
        slot_ids = torch.arange(K, device=device, dtype=torch.long)
        h = self.fuse_inputs(packed_h4d, packed_emb, slot_ids)
        pos_q = anchor_pos.unsqueeze(1) + slot_ids.unsqueeze(0)
        cos_q, sin_q, rot_dim = compute_partial_rope_cos_sin(
            pos_q, self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta
        )
        P_prev = prefix_kv_cache[0][0].shape[2]
        q_i = torch.arange(K, device=device)[:, None]
        kv_i = torch.arange(P_prev + K, device=device)[None, :]
        sdpa_mask = (kv_i <= (P_prev + q_i))[None, None, :, :]
        for layer, kv_c in zip(self.layers, prefix_kv_cache):
            h = layer(h, rope_cos_q=cos_q, rope_sin_q=sin_q, rotary_dim=rot_dim, kv_cache=kv_c, sdpa_mask=sdpa_mask, attn_backend="sdpa", is_causal=False)
        h_draft = self.out_norm(h)
        return self._decode_markov_from_h(
            h_draft, embed_weight, lm_head_weight, mode=mode, temperature=temperature, return_probs_and_conf=False
        )
