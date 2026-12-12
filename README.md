# EAGLE-Spark — Anchor-Offset Windowed Multi-Layer Speculative Decoding (`LFM3-1.7B`)

[![Technical Report PDF](https://img.shields.io/badge/Tech%20Report-PDF-b31b1b.svg)](report/main.pdf)
[![Weights](https://img.shields.io/badge/HuggingFace-Weights-FFD21E.svg)](https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`EAGLE-Spark` is a 4-layer (`147.87M`) speculative decoding drafter for frozen hybrid Conv/SWA/Full-Attention backbones (`LiquidAI/LFM3-1.7B`, **0% base weight mutation**), combining `Windowed-MTP` (`S=64` sink + `W=4096` local window) with **Anchor-Offset RoPE invariance**, Top-64 Markov drafting, and an exact hybrid conv/KV rollback CUDA-Graphed engine.

![EAGLE-Spark E2E & Extrapolation](report/figures/fig1_eaglespark_e2e_extrap.png)

## Verified Results (Single RTX 3090, 0% Base Mutation)

- **Held-out Acceptance (Trained strictly on 2K–4K):** Greedy `τ = 5.000` (`T=0.6: E[τ] = 4.795`, `31.25%` full `8/8` streaks).
- **Zero-Shot Long-Context Extrapolation:** `64K` offset `τ = 5.400` (`tool_call = 8.15/9.0`) and `128K` offset `τ = 5.417` (`tool_call = 8.15/9.0`).
- **Real Timed E2E Speculative Decode (45 held-out prompts × 96 tok, zero oracle):**
  - **FP16 Exact-Parity:** **`298.07 tok/s`** overall (`1.99×` CG Dense `149.78`, `2.53×` HF Dense `117.83`), peaking at **`429.7 tok/s`** on `8K tool_call` (`2.89×` CG / `3.66×` HF), **`43/45`** literal exact greedy match (2 exact `0.0000` FP16 bit-ties), **`72/72 (100%)`** zero-rollback invariance.
  - **Native BF16:** **`291.74 tok/s`** overall (`1.98×` CG / `2.77×` HF, peak `4.15×` HF).

## Technical Report & Weights

- Technical Report PDF: [report/main.pdf](report/main.pdf)
- Checkpoint (`eaglespark_best.pt`): [huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b](https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b)
