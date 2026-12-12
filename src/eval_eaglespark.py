#!/usr/bin/env python3
"""
Round 3 Champion Evaluation & 5-Part Falsification Gate (`eval_eaglespark.py`).

Evaluates EAGLE-Spark L=4 (topk64, dense, base) on the EXACT same stratified 192 held-out
rounds + 60x 64K/128K Anchor-Offset + B=1 cached-KV latency (P=256, P=2048) as eval_heads.py,
and programmatically checks all 5 clauses of @ember-scout's #54 falsification_condition against
Round 2's 50M eval_report_50m.json!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_heads import load_eval_sequences, verify_speculative_round
from models import EagleSparkConfig, EagleSparkHead, FrozenLFM3Target, sample_anchor_offset_positions


def load_eaglespark(ckpt_path: str, device: torch.device):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cd = blob["config"]
    if "tap_layers" in cd and isinstance(cd["tap_layers"], list):
        cd["tap_layers"] = tuple(cd["tap_layers"])
    cfg = EagleSparkConfig(**cd)
    m = EagleSparkHead(cfg).to(device=device, dtype=torch.bfloat16)
    m.load_state_dict(blob["state_dict"], strict=True)
    m.keep_confidence_fp32()
    m.eval()
    return m, int(blob.get("step", -1)), int(blob.get("tokens_seen", -1))


@torch.no_grad()
def evaluate_es(
    target: FrozenLFM3Target,
    es: EagleSparkHead,
    seqs: List[Tuple[str, int, np.ndarray]],
    device: torch.device,
    max_rounds: int = 192,
    fixed_offset: Optional[int] = None,
    seed: int = 123,
) -> Dict[str, object]:
    K = es.cfg.block_size
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    variants = ["eaglespark_topk64", "eaglespark_dense", "eaglespark_base"]
    stats = {
        v: {
            "greedy_tau": [],
            "greedy_acc_draft": [],
            "greedy_pos_match": [[] for _ in range(K)],
            "greedy_prefix_match": [[] for _ in range(K)],
            "t06_expected_tau": [],
            "t06_mc_tau": [],
            "by_domain_greedy_tau": {},
            "by_domain_t06_tau": {},
        }
        for v in variants
    }
    conf_preds, conf_labels = [], []

    by_domain: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]] = {}
    for domain, prompt_len, arr in seqs:
        L = len(arr)
        p_start = max(68, min(prompt_len, L - K - 2))
        gen_avail = (L - K - 1) - p_start
        if gen_avail <= 0:
            continue
        anchors = sorted(
            set(
                p_start + int(frac * gen_avail)
                for frac in (0.1, 0.45, 0.8)
                if p_start + int(frac * gen_avail) + K + 1 < L
            )
        )
        for P in anchors:
            by_domain.setdefault(domain, []).append((domain, arr[: P + 1], arr[P + 1 : P + 1 + K]))

    domain_names = sorted(by_domain.keys())
    rounds = []
    cursors = {d: 0 for d in domain_names}
    while len(rounds) < max_rounds:
        added = False
        for d in domain_names:
            c = cursors[d]
            if c < len(by_domain[d]):
                rounds.append(by_domain[d][c])
                cursors[d] = c + 1
                added = True
                if len(rounds) >= max_rounds:
                    break
        if not added:
            break

    for r_idx, (domain, pref_np, _) in enumerate(rounds):
        prefix_ids = torch.from_numpy(pref_np).unsqueeze(0).to(device=device, dtype=torch.long)
        P = prefix_ids.shape[1] - 1
        out_pref = target.forward_taps(prefix_ids[:, :P])
        ctx_taps = out_pref.taps
        pos_full = sample_anchor_offset_positions(1, P + 1, device, num_sinks=64, p_offset=0.0, fixed_offset=fixed_offset)
        pos_ctx = pos_full[:, :P]

        for temp in (0.0, 0.6):
            for vname, mode in (("eaglespark_topk64", "topk64"), ("eaglespark_dense", "dense"), ("eaglespark_base", "base")):
                res_d = es.draft_k_tokens(
                    ctx_taps, prefix_ids, pos_ctx, target.embed_weight, target.lm_head_weight, mode=mode, temperature=temp
                )
                ver = verify_speculative_round(
                    target, prefix_ids, res_d["draft_tokens"], res_d["draft_probs"], temp, rng
                )
                st = stats[vname]
                if temp == 0.0:
                    st["greedy_tau"].append(ver["tau"])
                    st["greedy_acc_draft"].append(ver["accepted_draft"])
                    for k in range(K):
                        st["greedy_pos_match"][k].append(1.0 if ver["pos_match"][k] else 0.0)
                        st["greedy_prefix_match"][k].append(1.0 if ver["prefix_match"][k] else 0.0)
                    st["by_domain_greedy_tau"].setdefault(domain, []).append(ver["tau"])
                    if vname == "eaglespark_topk64":
                        conf_preds.extend(res_d["conf_probs"][0].cpu().tolist())
                        conf_labels.extend([1.0 if m else 0.0 for m in ver["pos_match"]])
                else:
                    st["t06_expected_tau"].append(ver["expected_tau"])
                    st["t06_mc_tau"].append(ver["tau"])
                    st["by_domain_t06_tau"].setdefault(domain, []).append(ver["expected_tau"])

        if (r_idx + 1) % 32 == 0 or r_idx + 1 == len(rounds):
            print(
                f"  [R3 EVAL offset={fixed_offset or 0:6d}] round {r_idx+1:3d}/{len(rounds)} | "
                f"ES(top64) greedy={np.mean(stats['eaglespark_topk64']['greedy_tau']):.3f} "
                f"base={np.mean(stats['eaglespark_base']['greedy_tau']):.3f}",
                flush=True,
            )

    summary = {"num_rounds": len(rounds), "fixed_offset": fixed_offset or 0, "heads": {}}
    for vname in variants:
        st = stats[vname]
        summary["heads"][vname] = {
            "greedy_tau": round(float(np.mean(st["greedy_tau"])), 4),
            "greedy_accepted_draft": round(float(np.mean(st["greedy_acc_draft"])), 4),
            "greedy_top1_by_pos_k1_8": [round(float(np.mean(st["greedy_pos_match"][k])), 4) for k in range(K)],
            "greedy_prefix_match_k1_8": [round(float(np.mean(st["greedy_prefix_match"][k])), 4) for k in range(K)],
            "t06_expected_tau": round(float(np.mean(st["t06_expected_tau"])), 4),
            "t06_mc_tau": round(float(np.mean(st["t06_mc_tau"])), 4),
            "by_domain_greedy_tau": {d: round(float(np.mean(vs)), 4) for d, vs in st["by_domain_greedy_tau"].items()},
            "by_domain_t06_expected_tau": {d: round(float(np.mean(vs)), 4) for d, vs in st["by_domain_t06_tau"].items()},
        }
    if conf_preds:
        cp, cl = np.array(conf_preds, dtype=np.float64), np.array(conf_labels, dtype=np.float64)
        summary["confidence_calibration"] = {
            "n_samples": len(conf_preds),
            "mean_pred_prob": round(float(cp.mean()), 4),
            "empirical_accept_rate": round(float(cl.mean()), 4),
            "brier_score": round(float(np.mean((cp - cl) ** 2)), 4),
            "binary_decision_acc": round(float(np.mean((cp >= 0.5) == (cl >= 0.5))), 4),
        }
    return summary


@torch.no_grad()
def bench_latency_es(target: FrozenLFM3Target, es: EagleSparkHead, device: torch.device, prefix_lens=(256, 2048)):
    results = {}
    for P in prefix_lens:
        torch.manual_seed(99 + P)
        ids = torch.randint(100, 50000, (1, P + 1), device=device, dtype=torch.long)
        ids[:, 0] = 124894
        out_pref = target.forward_taps(ids[:, :P])
        ctx_taps = out_pref.taps
        pos_ctx = torch.arange(P, device=device, dtype=torch.long).unsqueeze(0)
        taps_prev = {k: v[:, : P - 1, :] for k, v in ctx_taps.items()}
        taps_anch = {k: v[:, P - 1 : P, :] for k, v in ctx_taps.items()}
        kv = es.prefill_prefix_kv(taps_prev, ids[:, :P], pos_ctx[:, : P - 1], target.embed_weight)
        anchor_tok = ids[:, P]
        anchor_pos = torch.tensor([P - 1], device=device, dtype=torch.long)

        ref = es.draft_k_tokens(ctx_taps, ids, pos_ctx, target.embed_weight, target.lm_head_weight, mode="topk64", temperature=0.0)["draft_tokens"]
        chk = es.draft_k_tokens_cached(kv, taps_anch, anchor_tok, anchor_pos, target.embed_weight, target.lm_head_weight, mode="topk64", temperature=0.0)["draft_tokens"]
        cache_exact = bool((ref == chk).all().item())

        def _time(mode):
            for _ in range(20):
                es.draft_k_tokens_cached(kv, taps_anch, anchor_tok, anchor_pos, target.embed_weight, target.lm_head_weight, mode=mode, temperature=0.0)
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(100):
                ev0.record()
                es.draft_k_tokens_cached(kv, taps_anch, anchor_tok, anchor_pos, target.embed_weight, target.lm_head_weight, mode=mode, temperature=0.0)
                ev1.record()
                torch.cuda.synchronize(device)
                ts.append(ev0.elapsed_time(ev1))
            ts.sort()
            return {"median_ms": round(float(ts[len(ts) // 2]), 4), "mean_ms": round(float(sum(ts) / len(ts)), 4), "p95_ms": round(float(ts[int(0.95 * len(ts))]), 4)}

        ld, lt, lb = _time("dense"), _time("topk64"), _time("base")
        results[f"P{P}"] = {
            "cache_parity_exact": cache_exact,
            "eaglespark_dense_markov": ld,
            "eaglespark_topk64_markov": lt,
            "eaglespark_base_only": lb,
            "topk64_vs_dense_speedup_x": round(ld["median_ms"] / max(1e-6, lt["median_ms"]), 3),
        }
        print(
            f"  [R3 LAT B=1 P={P:4d}] dense={ld['median_ms']:.3f}ms | top64={lt['median_ms']:.3f}ms "
            f"({results[f'P{P}']['topk64_vs_dense_speedup_x']:.2f}x) | base={lb['median_ms']:.3f}ms | exact={cache_exact}",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/LFM3-1.7B")
    ap.add_argument("--ckpt", default="./checkpoints/r3_eaglespark/eaglespark_best.pt")
    ap.add_argument("--eval-bin", default="./data/eval_heldout.bin")
    ap.add_argument("--eval-meta", default="./data/eval_heldout_meta.json")
    ap.add_argument("--r2-report", default="./results/eval_report_50m.json")
    ap.add_argument("--max-rounds", type=int, default=192)
    ap.add_argument("--extrap-rounds", type=int, default=60)
    ap.add_argument("--out-json", default="./results/eval_report_r3_eaglespark.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))
    es, step, toks = load_eaglespark(args.ckpt, device)
    seqs = load_eval_sequences(args.eval_bin, args.eval_meta)

    eval_std = evaluate_es(target, es, seqs, device, max_rounds=args.max_rounds, fixed_offset=None, seed=123)
    eval_64k = evaluate_es(target, es, seqs, device, max_rounds=args.extrap_rounds, fixed_offset=65536, seed=123)
    eval_128k = evaluate_es(target, es, seqs, device, max_rounds=args.extrap_rounds, fixed_offset=131072, seed=123)
    lat = bench_latency_es(target, es, device)

    gate_eval = None
    if args.r2_report and Path(args.r2_report).exists():
        r2 = json.loads(Path(args.r2_report).read_text())
        r2h = r2["heldout_standard"]["heads"]
        r2_p = r2h["peagle"]
        r2_d = r2h["dspark_topk64"]
        es_t64 = eval_std["heads"]["eaglespark_topk64"]
        es_den = eval_std["heads"]["eaglespark_dense"]
        es_bas = eval_std["heads"]["eaglespark_base"]

        max_r2_greedy = max(r2_p["greedy_tau"], r2_d["greedy_tau"])
        max_r2_t06 = max(r2_p["t06_expected_tau"], r2_d["t06_expected_tau"])
        c1_greedy_gain = round(es_t64["greedy_tau"] - max_r2_greedy, 4)
        c1_t06_gain = round(es_t64["t06_expected_tau"] - max_r2_t06, 4)
        c2_k1_delta = round(es_t64["greedy_top1_by_pos_k1_8"][0] - r2_p["greedy_top1_by_pos_k1_8"][0], 4)
        c3_coding_gain = round(es_t64["by_domain_greedy_tau"]["coding"] - r2_p["by_domain_greedy_tau"]["coding"], 4)
        c3_tool_delta = round(es_t64["by_domain_greedy_tau"]["tool_call"] - r2_p["by_domain_greedy_tau"]["tool_call"], 4)
        c4_t64_vs_dense_gap = round(abs(es_den["t06_expected_tau"] - es_t64["t06_expected_tau"]), 4)
        c5_lat_p2048 = lat["P2048"]["eaglespark_topk64_markov"]["median_ms"]

        checks = {
            "c1_beats_max_r2_greedy_ge_0.15": c1_greedy_gain >= 0.15,
            "c1_beats_max_r2_t06_ge_0.12": c1_t06_gain >= 0.12,
            "c2_k1_ge_peagle_minus_1pp": c2_k1_delta >= -0.01,
            "c3_coding_gain_ge_0.20": c3_coding_gain >= 0.20,
            "c3_tool_call_ge_minus_0.05": c3_tool_delta >= -0.05,
            "c4_topk64_vs_dense_t06_gap_le_0.05": c4_t64_vs_dense_gap <= 0.05,
            "c5_lat_p2048_le_3.35ms": c5_lat_p2048 <= 3.35,
        }
        gate_eval = {
            "r2_report": args.r2_report,
            "verdict": "CROWNED_CHAMPION" if all(checks.values()) else "PARTIAL_OR_FALSIFIED",
            "all_passed": all(checks.values()),
            "checks": checks,
            "deltas": {
                "greedy_tau_vs_max_r2": c1_greedy_gain,
                "t06_tau_vs_max_r2": c1_t06_gain,
                "k1_vs_r2_peagle": c2_k1_delta,
                "coding_greedy_vs_r2_peagle": c3_coding_gain,
                "tool_call_greedy_vs_r2_peagle": c3_tool_delta,
                "topk64_vs_dense_t06_gap": c4_t64_vs_dense_gap,
                "b1_p2048_median_ms": c5_lat_p2048,
                "base_k2_top1": es_bas["greedy_top1_by_pos_k1_8"][1],
            },
        }

    report = {
        "model_dir": args.model_dir,
        "eval_bin": args.eval_bin,
        "gpu": torch.cuda.get_device_name(device),
        "checkpoint": {"path": args.ckpt, "step": step, "tokens_seen": toks, "tap_layers": list(es.cfg.tap_layers)},
        "heldout_standard": eval_std,
        "long_context_extrapolation": {"offset_64k": eval_64k, "offset_128k": eval_128k},
        "b1_draft_latency_ms": lat,
        "falsification_gate_vs_r2": gate_eval,
        "wall_eval_s": round(time.perf_counter() - t0, 1),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[R3 EVAL DONE] Saved -> {out_path} ({report['wall_eval_s']}s)", flush=True)
    if gate_eval:
        print(json.dumps(gate_eval, indent=2), flush=True)


if __name__ == "__main__":
    main()
