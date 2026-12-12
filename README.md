# EAGLE-Spark — Anchor-Offset Windowed Multi-Layer Speculative Decoding (`LFM3-1.7B`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25133584.svg)](https://doi.org/10.5281/zenodo.25133584)
[![Technical Report PDF (GitHub Release)](https://img.shields.io/badge/Tech%20Report-PDF%20(2%20pages)-b31b1b.svg)](https://github.com/JoaoZaokk/eagle-spark/releases/latest/download/tech_report_eagle_spark.pdf)
[![Weights](https://img.shields.io/badge/HuggingFace-Weights%20%26%20PDF-FFD21E.svg)](https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b)
[![Full Research Stack](https://img.shields.io/badge/HF%20Collection-Full%204--Pillar%20Stack-2563EB.svg)](https://huggingface.co/collections/JoaoZaokk/zero-mutation-sparse-attention-plss-and-eigen-stack-2026-6b1d4a0b3ab6ba3f9b2c7696)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **EAGLE-Spark: Anchor-Offset Windowed Multi-Layer Speculative Decoding for Frozen Hybrid Conv/SWA/Attention Models**  
> *Joao Zao (December 2026)*  
> **Direct Report PDF:** [Zenodo DOI (`10.5281/zenodo.25133584`)](https://doi.org/10.5281/zenodo.25133584) · [GitHub Release PDF](https://github.com/JoaoZaokk/eagle-spark/releases/latest/download/tech_report_eagle_spark.pdf) · [In-Repo PDF](report/main.pdf) · [Hugging Face Mirror](https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b/blob/main/tech_report_eagle_spark.pdf)

`EAGLE-Spark` is a 4-layer (`147.87M`) speculative decoding drafter for frozen hybrid Conv/SWA/Full-Attention backbones (`LiquidAI/LFM3-1.7B`, **0% base weight mutation**), combining `Windowed-MTP` (`S=64` sink + `W=4096` local window) with **Anchor-Offset RoPE invariance**, Top-64 Markov drafting, and an exact hybrid conv/KV rollback CUDA-Graphed engine.

![EAGLE-Spark E2E & Extrapolation](report/figures/fig1_eaglespark_e2e_extrap.png)

## Verified Results (Single RTX 3090, 0% Base Mutation)

- **Held-out Acceptance (Trained strictly on 2K–4K):** Greedy `τ = 5.000` (`T=0.6: E[τ] = 4.795`, `31.25%` full `8/8` streaks).
- **Zero-Shot Long-Context Extrapolation:** `64K` offset `τ = 5.400` (`tool_call = 8.15/9.0`) and `128K` offset `τ = 5.417` (`tool_call = 8.15/9.0`).
- **Real Timed E2E Speculative Decode (45 held-out prompts × 96 tok, zero oracle):**
  - **FP16 Exact-Parity:** **`298.07 tok/s`** overall (`1.99×` CG Dense `149.78`, `2.53×` HF Dense `117.83`), peaking at **`429.7 tok/s`** on `8K tool_call` (`2.89×` CG / `3.66×` HF), **`43/45`** literal exact greedy match (2 exact `0.0000` FP16 bit-ties), **`72/72 (100%)`** zero-rollback invariance.
  - **Native BF16:** **`291.74 tok/s`** overall (`1.98×` CG / `2.77×` HF, peak `4.15×` HF).

## Technical Report, Weights & Companion Releases

- **Technical Report PDF (2 pages):** [report/main.pdf](report/main.pdf) · [Release Download](https://github.com/JoaoZaokk/eagle-spark/releases/latest/download/tech_report_eagle_spark.pdf)
- **Reproducible LaTeX Source Bundle:** [report/latex_source_eagle_spark.tar.gz](report/latex_source_eagle_spark.tar.gz)
- **Checkpoint (`eaglespark_best.pt`, HF):** [huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b](https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b)
- **Companion Paper #1 (`Trace Condition` Sparse Attention & Trace-Tiered KV):** [github.com/JoaoZaokk/trace-condition](https://github.com/JoaoZaokk/trace-condition)
- **Companion Paper #2 (`Eigen` Beta + `Cassandra` JEPA + `PLSS`):** [github.com/JoaoZaokk/eigen](https://github.com/JoaoZaokk/eigen)
- **Unified Hugging Face Collection:** [Zero-Mutation Sparse Attention, PLSS & Eigen Stack (2026)](https://huggingface.co/collections/JoaoZaokk/zero-mutation-sparse-attention-plss-and-eigen-stack-2026-6b1d4a0b3ab6ba3f9b2c7696)

## Citation (BibTeX)

```bibtex
@misc{zao2026eaglespark,
  title     = {EAGLE-Spark: Anchor-Offset Windowed Multi-Layer Speculative Decoding for Frozen Hybrid Conv/SWA/Attention Models},
  author    = {Zao, Joao},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25133584},
  url       = {https://doi.org/10.5281/zenodo.25133584},
  note      = {Code: https://github.com/JoaoZaokk/eagle-spark | Weights: https://huggingface.co/JoaoZaokk/eagle-spark-lfm3-1.7b}
}
```
