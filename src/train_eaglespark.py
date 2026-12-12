#!/usr/bin/env python3
"""
Round 3 Champion Trainer (`2x RTX 3090` DDP) — EAGLE-Spark L=4 (`147.87M` params) on Frozen LFM3-1.7B.

Implements every surgical fix from @ember-scout #54:
  - Backbone: P-EAGLE L=4 COD (8x k1 density, raw 5D->D fusion, causal k=0, S=64+W=4096 Anchor-Offset)
  - Fixed single-decay COD: pos_decay=1.0, cod_r=0.75, cod_r_min=0.25
  - GatedMarkovHead (r=256, top-64 gathered inference) + FP32 DSparkConfidenceHead on COD mask slots (k>=1)
  - Anti-lazy-backbone & exposure-bias fixes:
      * w_base_aux=0.6
      * detach_h_for_markov=True for first 25% of steps
      * p_prev_drop=0.20 (replace teacher-forced prev_emb with mask_token_emb on 20% of mask slots)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import (
    EagleSparkConfig,
    EagleSparkHead,
    FrozenLFM3Target,
    compute_target_topk_cache,
    configure_flex_attention,
    sample_anchor_offset_positions,
)
from train_dual_head import FlatTokenShard, build_param_groups, init_distributed, save_checkpoint, set_cosine_lr


@torch.no_grad()
def run_quick_val_es(
    target: FrozenLFM3Target,
    model: EagleSparkHead,
    eval_shard: FlatTokenShard,
    device: torch.device,
    attn_backend: str,
    q_chunk_size: int,
    n_batches: int = 8,
    batch_size: int = 2,
    rank: int = 0,
    world_size: int = 1,
    is_dist: bool = False,
) -> Dict[str, float]:
    model.eval()
    total_w = min(eval_shard.num_windows, n_batches * batch_size * world_size)
    stride = max(1, eval_shard.num_windows // max(1, total_w))
    all_wins = [i * stride for i in range(total_w) if i * stride < eval_shard.num_windows]
    my_wins = all_wins[rank::world_size]

    acc: Dict[str, float] = {}
    count = 0
    for i in range(0, len(my_wins), batch_size):
        wb = my_wins[i : i + batch_size]
        if not wb:
            continue
        ids = eval_shard.get_batch(wb, device)
        pos_ids = sample_anchor_offset_positions(ids.shape[0], ids.shape[1], device, num_sinks=64, p_offset=0.0)
        out = target.forward_taps(ids)
        tcache = compute_target_topk_cache(out.h_final_normed, target.lm_head_weight, topk=128, chunk_size=model.cfg.chunk_size)
        _, m = model.forward_train(
            ids, out.taps, out.h_final_normed, out.input_embeds, pos_ids, target.lm_head_weight,
            attn_backend=attn_backend, q_chunk_size=q_chunk_size, target_cache=tcache, detach_h_for_markov=False,
        )
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + v
        count += 1

    keys = sorted(acc.keys())
    vec = torch.tensor([float(count)] + [acc[k] for k in keys], device=device, dtype=torch.float64)
    if is_dist:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot_c = max(1.0, float(vec[0].item()))
    res = {f"val_{k}": round(float(vec[i + 1].item()) / tot_c, 5) for i, k in enumerate(keys)}
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/LFM3-1.7B")
    ap.add_argument("--train-bin", default="./data/train_prod_50m.bin")
    ap.add_argument("--eval-bin", default="./data/eval_heldout.bin")
    ap.add_argument("--ckpt-dir", default="./checkpoints/r3_eaglespark")
    ap.add_argument("--metrics-json", default="./results/r3_eaglespark_metrics.json")
    ap.add_argument("--init-peagle-backbone", default="", help="Optional P-EAGLE checkpoint to warm-start backbone")
    ap.add_argument("--resume-ckpt", default="", help="Optional EAGLE-Spark checkpoint to resume step/weights cleanly")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--target-tokens", type=int, default=50_000_000)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--q-chunk-size", type=int, default=512)
    ap.add_argument("--backend", default="flex", choices=["flex", "sdpa"])
    ap.add_argument("--lr-fast", type=float, default=5e-4)
    ap.add_argument("--lr-slow", type=float, default=1.8e-4)
    ap.add_argument("--detach-frac", type=float, default=0.25, help="Fraction of steps to detach h_out entering markov_head")
    ap.add_argument("--p-offset", type=float, default=0.8)
    ap.add_argument("--max-offset", type=int, default=262144)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=800)
    ap.add_argument("--seed", type=int, default=142)
    args = ap.parse_args()

    is_dist, rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    if args.backend == "flex":
        flex_ok, flex_msg = configure_flex_attention(compile_flex=True)
        if not flex_ok:
            if rank == 0:
                print(f"[R3] FlexAttention unavailable ({flex_msg}); falling back to sdpa", flush=True)
            args.backend = "sdpa"

    train_shard = FlatTokenShard(args.train_bin, args.seq_len)
    eval_shard = FlatTokenShard(args.eval_bin, args.seq_len) if Path(args.eval_bin).exists() else None

    tokens_per_opt_step = args.batch_size * args.seq_len * args.grad_accum * world_size
    total_opt_steps = max(1, math.ceil(args.target_tokens / tokens_per_opt_step))
    warmup_steps = max(50, int(0.03 * total_opt_steps))
    detach_until_step = int(args.detach_frac * total_opt_steps)

    target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))
    cfg = EagleSparkConfig(chunk_size=args.chunk_size, tap_layers=(2, 14, 22, 23))
    model_raw = EagleSparkHead(cfg).to(device=device, dtype=torch.bfloat16)

    start_step = 0
    resumed_tokens_seen = 0
    if args.resume_ckpt:
        ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        model_raw.load_state_dict(ck["state_dict"], strict=True)
        start_step = int(ck.get("step", 0))
        resumed_tokens_seen = int(ck.get("tokens_seen", start_step * tokens_per_opt_step))
        if rank == 0:
            print(f"[R3] Resumed EAGLE-Spark from {args.resume_ckpt} (step={start_step}/{total_opt_steps}, toks={resumed_tokens_seen/1e6:.2f}M)", flush=True)
    elif args.init_peagle_backbone:
        pstep, ptoks = model_raw.load_peagle_backbone(args.init_peagle_backbone)
        if rank == 0:
            print(f"[R3] Loaded P-EAGLE backbone from {args.init_peagle_backbone} (step={pstep}, toks={ptoks})", flush=True)
    else:
        model_raw.warmstart_from_target(target)
    model_raw.keep_confidence_fp32()

    model = DDP(model_raw, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False) if is_dist else model_raw
    opt = torch.optim.AdamW(build_param_groups(model_raw, args.lr_fast, args.lr_slow), betas=(0.9, 0.95), fused=True)

    ckpt_dir = Path(args.ckpt_dir)
    metrics_path = Path(args.metrics_json)
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[R3 EAGLE-Spark] world_size={world_size} params={sum(p.numel() for p in model_raw.parameters() if p.requires_grad)/1e6:.2f}M | "
            f"shard={train_shard.total_tokens/1e6:.2f}M toks | target={args.target_tokens/1e6:.2f}M -> {total_opt_steps} steps "
            f"(detach_h<=step {detach_until_step}, p_prev_drop={cfg.p_prev_drop}, w_base_aux={cfg.w_base_aux})",
            flush=True,
        )

    epoch = 0
    def make_rank_windows(ep: int) -> List[int]:
        rng = random.Random(args.seed + ep * 10007)
        order = list(range(train_shard.num_windows))
        rng.shuffle(order)
        usable = (len(order) // world_size) * world_size
        return order[rank:usable:world_size]

    win_queue = make_rank_windows(epoch)
    win_cursor = 0

    def next_mb() -> List[int]:
        nonlocal epoch, win_queue, win_cursor
        out_i = []
        while len(out_i) < args.batch_size:
            if win_cursor >= len(win_queue):
                epoch += 1
                win_queue = make_rank_windows(epoch)
                win_cursor = 0
            out_i.append(win_queue[win_cursor])
            win_cursor += 1
        return out_i

    # Advance data cursor past already-completed steps on resume
    for _ in range(start_step * args.grad_accum):
        _ = next_mb()

    best_val = -1.0
    prior_train_logs: List[dict] = []
    prior_eval_logs: List[dict] = []
    if args.resume_ckpt and metrics_path.exists():
        try:
            old_tel = json.loads(metrics_path.read_text())
            prior_train_logs = [e for e in old_tel.get("train_logs", []) if int(e.get("step", 0)) <= start_step]
            prior_eval_logs = [e for e in old_tel.get("eval_logs", []) if int(e.get("step", 0)) <= start_step]
            for ve in prior_eval_logs:
                m_acc = sum(ve.get(f"val_acc_k{k}", 0.0) for k in range(1, 9)) / 8.0
                best_val = max(best_val, m_acc)
        except Exception:
            pass

    telemetry = {
        "config": {
            "model_dir": args.model_dir,
            "train_bin": args.train_bin,
            "eval_bin": args.eval_bin,
            "init_peagle_backbone": args.init_peagle_backbone or None,
            "resume_ckpt": args.resume_ckpt or None,
            "resumed_from_step": start_step,
            "target_tokens": args.target_tokens,
            "total_opt_steps": total_opt_steps,
            "detach_until_step": detach_until_step,
            "world_size": world_size,
            "eaglespark_cfg": cfg.__dict__,
            "trainable_params": sum(p.numel() for p in model_raw.parameters() if p.requires_grad),
        },
        "train_logs": prior_train_logs,
        "eval_logs": prior_eval_logs,
        "status": "running",
    }

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    t_int = t_start
    int_toks = 0
    tokens_seen = resumed_tokens_seen

    model.train()
    target.eval()

    for step in range(start_step + 1, total_opt_steps + 1):
        lr_mult = set_cosine_lr(opt, step - 1, total_opt_steps, warmup_steps)
        detach_h = step <= detach_until_step
        opt.zero_grad(set_to_none=True)
        sum_m: Dict[str, float] = {}

        for micro in range(args.grad_accum):
            is_last = micro == args.grad_accum - 1
            sync_ctx = contextlib.nullcontext() if (not is_dist or is_last) else model.no_sync()
            ids = train_shard.get_batch(next_mb(), device)
            pos_ids = sample_anchor_offset_positions(
                ids.shape[0], ids.shape[1], device, num_sinks=64, min_offset=64, max_offset=args.max_offset, p_offset=args.p_offset
            )
            out = target.forward_taps(ids)
            tcache = compute_target_topk_cache(out.h_final_normed, target.lm_head_weight, topk=128, chunk_size=args.chunk_size)
            with sync_ctx:
                loss, m = model(
                    ids, out.taps, out.h_final_normed, out.input_embeds, pos_ids, target.lm_head_weight,
                    attn_backend=args.backend, q_chunk_size=args.q_chunk_size, target_cache=tcache,
                    detach_h_for_markov=detach_h,
                )
                (loss / args.grad_accum).backward()
            for k, v in m.items():
                sum_m[k] = sum_m.get(k, 0.0) + v / args.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0).item())
        opt.step()
        tokens_seen += tokens_per_opt_step
        int_toks += tokens_per_opt_step

        if step == 1 or step % args.log_every == 0 or step == total_opt_steps:
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            tok_s = int_toks / max(1e-6, now - t_int)
            t_int = now
            int_toks = 0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if rank == 0:
                entry = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "elapsed_s": round(now - t_start, 1),
                    "source_tok_per_s": round(tok_s, 1),
                    "lr_fast": round(args.lr_fast * lr_mult, 6),
                    "detach_h": detach_h,
                    "peak_vram_gib": round(peak_gb, 3),
                    "loss": round(sum_m["loss"], 4),
                    "kl": round(sum_m["kl"], 4),
                    "base_kl": round(sum_m["base_kl"], 4),
                    "mean_gate_mask": round(sum_m["mean_gate_mask"], 4),
                    "acc_k1": round(sum_m["acc_k1"], 4),
                    "acc_k2": round(sum_m["acc_k2"], 4),
                    "base_acc_k2": round(sum_m["base_acc_k2"], 4),
                    "acc_k4": round(sum_m["acc_k4"], 4),
                    "acc_k8": round(sum_m["acc_k8"], 4),
                    "cod_exp": round(sum_m["cod_expansion"], 3),
                    "grad_norm": round(gn, 3),
                }
                telemetry["train_logs"].append(entry)
                print(
                    f"[R3 step {step:4d}/{total_opt_steps} | {tokens_seen/1e6:5.2f}M | {tok_s:5.0f} tok/s | det={int(detach_h)}] "
                    f"L={entry['loss']:.3f} gate={entry['mean_gate_mask']:.3f} "
                    f"k1/2/4/8=({entry['acc_k1']*100:.1f},{entry['acc_k2']*100:.1f},{entry['acc_k4']*100:.1f},{entry['acc_k8']*100:.1f})% "
                    f"base_k2={entry['base_acc_k2']*100:.1f}% cod={entry['cod_exp']:.2f}x",
                    flush=True,
                )

        if eval_shard is not None and (step % args.eval_every == 0 or step == total_opt_steps):
            vr = run_quick_val_es(
                target, model_raw, eval_shard, device, args.backend, args.q_chunk_size,
                n_batches=8, batch_size=args.batch_size, rank=rank, world_size=world_size, is_dist=is_dist,
            )
            if rank == 0:
                ve = {"step": step, "tokens_seen": tokens_seen, **vr}
                telemetry["eval_logs"].append(ve)
                mean_acc = sum(vr[f"val_acc_k{k}"] for k in range(1, 9)) / 8.0
                print(
                    f"  [R3 VAL step {step:4d}] mean_k1..8={mean_acc*100:.2f}% "
                    f"(k1={vr['val_acc_k1']*100:.1f}%, k2={vr['val_acc_k2']*100:.1f}%, base_k2={vr['val_base_acc_k2']*100:.1f}%, "
                    f"k4={vr['val_acc_k4']*100:.1f}%, k8={vr['val_acc_k8']*100:.1f}%, gate={vr['val_mean_gate_mask']:.3f})",
                    flush=True,
                )
                if mean_acc > best_val:
                    best_val = mean_acc
                    save_checkpoint(ckpt_dir / "eaglespark_best.pt", model_raw, cfg, step, tokens_seen, ve)
                metrics_path.write_text(json.dumps(telemetry, indent=2))

        if rank == 0 and (step % args.save_every == 0 or step == total_opt_steps):
            save_checkpoint(ckpt_dir / "eaglespark_latest.pt", model_raw, cfg, step, tokens_seen, {})
            if step == total_opt_steps:
                save_checkpoint(ckpt_dir / f"eaglespark_final_s{step}.pt", model_raw, cfg, step, tokens_seen, {})
            metrics_path.write_text(json.dumps(telemetry, indent=2))

    if is_dist:
        dist.barrier()
    if rank == 0:
        wall_s = time.perf_counter() - t_start
        telemetry["status"] = "completed"
        telemetry["summary"] = {
            "total_steps": total_opt_steps,
            "resumed_from_step": start_step,
            "tokens_seen": tokens_seen,
            "tokens_trained_this_run": tokens_seen - resumed_tokens_seen,
            "wall_time_s": round(wall_s, 1),
            "avg_source_tok_per_s": round((tokens_seen - resumed_tokens_seen) / max(1e-6, wall_s), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
            "best_val_mean_acc_k1_8": round(best_val, 5),
            "checkpoint_best": str(ckpt_dir / "eaglespark_best.pt"),
        }
        metrics_path.write_text(json.dumps(telemetry, indent=2))
        print(f"[R3 DONE] {tokens_seen/1e6:.2f}M toks in {wall_s:.1f}s -> {metrics_path}", flush=True)
    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
