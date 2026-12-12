#!/usr/bin/env python3
"""Generate crisp 2-panel publication figure for EAGLE-Spark Tech Report #3."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("~/projetos/ia/publish-release/report3_eagle_spark/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

BLUE, TEAL, AMBER, PURPLE, SLATE = "#1D4ED8", "#0F766E", "#D97706", "#6D28D9", "#334155"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

# Panel A: Real E2E Speculative Decode TPS (FP16 Exact-Parity, RTX 3090)
domains = ["Coding\nP=256", "Tool Call\nP=256", "Compact.\nP=256",
           "Coding\nP=2K", "Tool Call\nP=2K", "Compact.\nP=2K",
           "Coding\nP=8K", "Tool Call\nP=8K", "Compact.\nP=8K"]
hf_tps = [125.3, 123.5, 117.0, 121.1, 123.0, 122.3, 114.5, 117.5, 96.3]
cg_tps = [151.2, 152.2, 152.3, 150.9, 150.2, 149.5, 148.8, 148.7, 144.2]
es_tps = [200.4, 347.9, 336.6, 169.9, 364.4, 368.4, 200.2, 429.7, 265.1]

x = np.arange(len(domains))
w = 0.27
ax1.bar(x - w, hf_tps, width=w, color="#94A3B8", label="HF Eager Dense")
ax1.bar(x,     cg_tps, width=w, color=AMBER, label="CUDA-Graph Dense")
ax1.bar(x + w, es_tps, width=w, color=TEAL, label="EAGLE-Spark E2E (L=4, K=8)")
ax1.annotate("429.7 tok/s\n(2.89x CG / 3.66x HF)", xy=(7 + w, 429.7), xytext=(4.2, 420),
             fontsize=7.6, fontweight="bold", color=TEAL,
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1))
ax1.set_xticks(x)
ax1.set_xticklabels(domains, fontsize=7.2)
ax1.set_ylim(0, 480)
ax1.set_ylabel("End-to-End Throughput (tok/s, RTX 3090)")
ax1.set_title("(a) Real E2E Speculative Decode (Overall 298.1 tok/s)")
ax1.grid(axis="y", linestyle="--", alpha=0.3)
ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

# Panel B: Long-Context Extrapolation (Trained only on 2K-4K -> Tested at 0, 64K, 128K!)
ctxs = ["Standard\n(0-4K)", "64K Offset\n(65,536)", "128K Offset\n(131,072)"]
xc = np.arange(len(ctxs))
overall_tau  = [5.000, 5.400, 5.417]
tool_tau     = [6.797, 8.150, 8.150]
compact_tau  = [5.188, 5.950, 6.000]
coding_tau   = [3.016, 2.100, 2.100]

ax2.plot(xc, tool_tau,    "-o", color=TEAL, linewidth=2.2, markersize=6, label="Tool Call (peak 8.15/9.0)")
ax2.plot(xc, compact_tau, "--s", color=BLUE, linewidth=2.0, markersize=5.5, label="Compaction (6.00)")
ax2.plot(xc, overall_tau, "-^", color=PURPLE, linewidth=2.3, markersize=6, label="Overall Mean tau (5.00->5.42)")
ax2.plot(xc, coding_tau,  ":d", color=AMBER, linewidth=1.8, markersize=5, label="Coding (3.02->2.10)")
for i in range(3):
    ax2.text(xc[i], overall_tau[i] + 0.22, f"{overall_tau[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color=PURPLE)
    ax2.text(xc[i], tool_tau[i] + 0.22, f"{tool_tau[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color=TEAL)

ax2.set_xticks(xc)
ax2.set_xticklabels(ctxs)
ax2.set_ylim(1.0, 9.3)
ax2.set_ylabel("Greedy Accepted Length tau (out of 9.0 max)")
ax2.set_title("(b) Anchor-Offset Extrapolation @ 64K & 128K (Trained 2-4K)")
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white")

fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig1_eaglespark_e2e_extrap.pdf")
fig.savefig(OUT / "fig1_eaglespark_e2e_extrap.png", dpi=220)
plt.close(fig)
print("Generated EAGLE-Spark figure in", OUT)
