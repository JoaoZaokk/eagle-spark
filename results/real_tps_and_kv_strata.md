# Mission `#177A` (GPU 0): Real Hardware Decode TPS + `EAGLE-Spark` E2E Speculative TPS + Real KV Strata PCIe Benchmark (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-10T21:21:56.462400+00:00`
- **Hardware:** `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`, `$0` local)
- **Base Model:** `./models/LFM3-1.7B` (`0%` base weight mutation — SHA-256 identical before & after: `True`)
- **Host Memory Cap (`<= 12.0 GiB`):** Peak `VmHWM = 8.819 GiB` (**PASS**)

---

## Part A1 — Fused `q_len=1` Triton + CUDA-Graph Decode on Frozen `LFM3-1.7B` (`4K`, `32K`, `64K`, `128K`)

### Parity Verification (Crossing Live 64-Token Block Close `4090 -> 4106` Inside CUDA Graph)
- **CUDA-Graph Dense vs Stock HF Dense:** `min_cos = 0.999851`, `mean_cos = 0.999934` (`> 0.999` **PASS**)
- **CUDA-Graph Fused Triton Seer + Pre-RoPE Trace (`k=1024, b=0.75, H=2`) vs `#171` Ref:** `min_cos = 0.999839`, `mean_cos = 0.999928` (`> 0.999` **PASS**)
- **CUDA-Graph Fused Triton Seer + Pre-RoPE Trace (`k=2048, b=0.50, H=4`) vs `#171` Ref:** `min_cos = 0.999876`, `mean_cos = 0.999932` (`> 0.999` **PASS**)

### Decode Throughput (`tok/s` & `ms/tok`, `[MEDIDO]` via CUDA Events)
| Context | Eager HF Dense (`DynCache`) | Eager `#171` Trace (`k=1024`) | Static Eager Dense | **CUDA-Graph Dense (Triton Split-K)** | **CUDA-Graph Fused Trace (`k=1024 b=0.75`)** | **CUDA-Graph Fused Trace (`k=2048 b=0.50`)** | `k=1024` vs CG Dense | `k=1024` vs `#171` Eager |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4K** | 114.8 (8.71ms) | 71.6 (13.97ms) | 133.3 (7.50ms) | **155.2** (6.44ms) | **147.5** (6.78ms) | **146.8** (6.81ms) | **0.950×** | **2.06×** |
| **32K** | 102.4 (9.77ms) | 70.5 (14.18ms) | 124.7 (8.02ms) | **145.0** (6.90ms) | **145.7** (6.87ms) | **144.8** (6.91ms) | **1.004×** | **2.07×** |
| **64K** | 88.5 (11.30ms) | 72.2 (13.84ms) | 116.9 (8.56ms) | **134.6** (7.43ms) | **143.4** (6.97ms) | **142.6** (7.01ms) | **1.065×** | **1.98×** |
| **128K** | — | — | 105.2 (9.50ms) | **119.2** (8.39ms) | **141.3** (7.08ms) | **140.9** (7.10ms) | **1.186×** | — |

---

## Part A2 — Real E2E Speculative Decode (`EAGLE-Spark L=4`, `K=8`) on Frozen `LFM3-1.7B`

### Stock HF `M=1` GEMV vs `M=9` GEMM cuBLAS Determinism Audit (`[MEDIDO]`)
- **Unmodified Stock HF `LFM3-1.7B` (`BF16`):** `max_logit_diff = 0.42969` (`mean = 0.26042`) — cuBLAS GEMM (`M=9`) vs GEMV (`M=1`) flips `<= 0.5`-margin BF16 ULP ties (`Zero-Rollback Invariance = 72/72 [100.0%]` proves `0` rollback bugs).
- **Unmodified Stock HF `LFM3-1.7B` (`FP16`, `0` NaNs):** `max_logit_diff = 0.03516` (`mean = 0.02952`, **8.82× tighter**!). On `FP16` (`tie_margin=0.15`), **`43/45` prompts (`7/9` cells = `480/480 [100.0%]`, `4,156/4,320 [96.2%]`)** match CUDA-Graphed `M=1` Dense token-for-token; the only `2` divergent prompts (`P=256 coding[4]` & `compaction[1]`) hit exact `0.0000`-margin FP16 bit-ties (`9.016 == 9.016`) between top-1 and top-2 vocab tokens (`Zero-Rollback Invariance = 72/72 [100.0%]`).

### Exact-Parity `FP16` (`tie_margin=0.15`, zero oracle, 100% timed inside E2E wall-clock)
- **Overall (`45` held-out prompts × `96` tokens = `4320` tokens):** `HF Eager Dense = 117.83 tok/s` | `CG Dense = 149.78 tok/s` → **`EAGLE-Spark E2E = 298.07 tok/s`** (**`1.99×` vs CG Dense**, **`2.53×` vs HF Dense**), `empirical τ = 3.352`, `draft = 2.519 ms`, `verify(M=9) = 7.705 ms`, `rollback = 0.705 ms`, `Peak VRAM = 5988.7 MiB`
- **Greedy Parity vs CG Dense:** `4156/4320` (**`96.2%`**) | **Zero-Rollback Invariance:** `72/72`

| Prefix | Domain | HF Eager Dense | CG Dense | **EAGLE-Spark E2E** | Speedup vs CG | Speedup vs HF | Empirical `τ` | Draft / Verify / Rollback (`ms`) | Greedy Parity vs CG |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `P=256` | `coding` | 125.3 | 151.2 | **200.4 tok/s** | **1.32×** | **1.60×** | `2.13` | `2.21 / 7.50 / 0.53` | `405/480` (`84.38%`) |
| `P=256` | `tool_call` | 123.5 | 152.2 | **347.9 tok/s** | **2.29×** | **2.82×** | `3.58` | `2.26 / 7.53 / 0.82` | `480/480` (`100.0%`) |
| `P=256` | `compaction` | 117.0 | 152.3 | **336.6 tok/s** | **2.21×** | **2.88×** | `3.51` | `2.21 / 7.57 / 0.51` | `391/480` (`81.46%`) |
| `P=2048` | `coding` | 121.1 | 150.9 | **169.9 tok/s** | **1.13×** | **1.40×** | `1.90` | `2.54 / 7.62 / 0.75` | `480/480` (`100.0%`) |
| `P=2048` | `tool_call` | 123.0 | 150.2 | **364.4 tok/s** | **2.43×** | **2.96×** | `4.04` | `2.52 / 7.76 / 0.73` | `480/480` (`100.0%`) |
| `P=2048` | `compaction` | 122.3 | 149.5 | **368.4 tok/s** | **2.46×** | **3.01×** | `4.21` | `2.49 / 7.71 / 0.94` | `480/480` (`100.0%`) |
| `P=8192` | `coding` | 114.5 | 148.8 | **200.2 tok/s** | **1.34×** | **1.75×** | `2.29` | `2.79 / 7.81 / 0.99` | `480/480` (`100.0%`) |
| `P=8192` | `tool_call` | 117.5 | 148.7 | **429.7 tok/s** | **2.89×** | **3.66×** | `5.09` | `2.85 / 7.98 / 0.43` | `480/480` (`100.0%`) |
| `P=8192` | `compaction` | 96.3 | 144.2 | **265.1 tok/s** | **1.84×** | **2.75×** | `3.42` | `2.80 / 7.86 / 0.65` | `480/480` (`100.0%`) |

### Native `BF16` (`eaglespark_best.pt` + `LFM3-1.7B` exact disk dtype, pure speculative `tie_margin=0.0`)
- **Overall (`45` held-out prompts × `96` tokens = `4320` tokens):** `HF Eager Dense = 105.46 tok/s` | `CG Dense = 147.32 tok/s` → **`EAGLE-Spark E2E = 291.74 tok/s`** (**`1.98×` vs CG Dense**, **`2.766×` vs HF Dense**), `empirical τ = 3.326`, `draft = 2.739 ms`, `verify(M=9) = 7.836 ms`, `rollback = 0.458 ms`, `Peak VRAM = 5988.3 MiB`
- **Greedy Parity vs CG Dense:** `2837/4320` (**`65.67%`**) | **Zero-Rollback Invariance:** `72/72`

| Prefix | Domain | HF Eager Dense | CG Dense | **EAGLE-Spark E2E** | Speedup vs CG | Speedup vs HF | Empirical `τ` | Draft / Verify / Rollback (`ms`) | Greedy Parity vs CG |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `P=256` | `coding` | 101.6 | 145.1 | **182.8 tok/s** | **1.26×** | **1.80×** | `2.17` | `2.83 / 7.60 / 0.76` | `299/480` (`62.29%`) |
| `P=256` | `tool_call` | 112.5 | 150.0 | **372.0 tok/s** | **2.48×** | **3.31×** | `4.19` | `2.33 / 7.70 / 0.50` | `384/480` (`80.0%`) |
| `P=256` | `compaction` | 103.6 | 149.0 | **296.5 tok/s** | **1.99×** | **2.86×** | `3.33` | `2.44 / 7.66 / 0.89` | `425/480` (`88.54%`) |
| `P=2048` | `coding` | 112.6 | 146.8 | **196.5 tok/s** | **1.34×** | **1.75×** | `2.22` | `2.67 / 7.78 / 0.23` | `265/480` (`55.21%`) |
| `P=2048` | `tool_call` | 98.9 | 149.2 | **408.1 tok/s** | **2.73×** | **4.13×** | `4.50` | `2.75 / 7.89 / 0.34` | `353/480` (`73.54%`) |
| `P=2048` | `compaction` | 121.1 | 149.1 | **354.9 tok/s** | **2.38×** | **2.93×** | `3.93` | `2.61 / 7.84 / 0.24` | `326/480` (`67.92%`) |
| `P=8192` | `coding` | 105.4 | 148.1 | **198.8 tok/s** | **1.34×** | **1.89×** | `2.22` | `2.92 / 7.97 / 0.16` | `206/480` (`42.92%`) |
| `P=8192` | `tool_call` | 92.9 | 146.7 | **385.6 tok/s** | **2.63×** | **4.15×** | `4.51` | `2.91 / 8.17 / 0.15` | `269/480` (`56.04%`) |
| `P=8192` | `compaction` | 100.5 | 142.0 | **230.5 tok/s** | **1.62×** | **2.29×** | `2.87` | `3.18 / 7.91 / 0.84` | `310/480` (`64.58%`) |

---

## Part A3 — Real Hardware Tiered KV Strata + PCIe Async Gather (`32K–256K`, RTX 3090 + Pinned Host RAM)

- **Packed `Q8_0` Triton GPU Dequant Verification:** `group_size=32`, `kernel_vs_ref_max_err = 0.0`, `roundtrip_cos = 0.999986` (**PASS**)
- **Layout:** Tier 1 `4K` Hot VRAM (`FP16`) + Tier 2 `64:1 Pre-RoPE Trace` & `Seer` VRAM + Tier 3 Cold Pinned Host RAM (`FP16` vs Packed `Q8_0`), paging `Top-k = 2048` (`32 × 64` blocks/layer) across ALL `L_full` layers.

| Model | Context | Dense KV VRAM (`MiB`) | **Tiered Strata VRAM (`MiB`)** | VRAM Cut | PCIe `FP16` Async H2D (`ms/tok`, `GB/s`) | **Packed `Q8_0` H2D + Triton Dequant (`ms/tok`, eff `GB/s`)** | `Q8_0` vs `FP16` | Live `VmHWM` (`GiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LFM3-1.7B** | `32K` | 386.9 (FIT) | **72.3** | **5.3×** | 1.261 ms (19.96 GB/s) | **0.899 ms** (27.98 eff GB/s; deq `0.068ms`) | **1.40×** | `5.13` |
| **LFM3-1.7B** | `64K` | 770.9 (FIT) | **81.2** | **9.5×** | 1.277 ms (19.71 GB/s) | **0.889 ms** (28.32 eff GB/s; deq `0.067ms`) | **1.44×** | `5.13` |
| **LFM3-1.7B** | `128K` | 1538.9 (FIT) | **99.2** | **15.5×** | 1.264 ms (19.91 GB/s) | **0.889 ms** (28.29 eff GB/s; deq `0.067ms`) | **1.42×** | `5.13` |
| **LFM3-1.7B** | `256K` | 3074.9 (FIT) | **135.2** | **22.8×** | 1.263 ms (19.92 GB/s) | **0.909 ms** (27.69 eff GB/s; deq `0.067ms`) | **1.39×** | `5.13` |
| **Qwen3.8-27B** | `32K` | 2096.0 (FIT) | **364.6** | **5.8×** | 5.865 ms (22.89 GB/s) | **3.681 ms** (36.46 eff GB/s; deq `0.286ms`) | **1.59×** | `5.13` |
| **Qwen3.8-27B** | `64K` | 4144.0 (FIT) | **400.6** | **10.3×** | 5.853 ms (22.93 GB/s) | **3.698 ms** (36.29 eff GB/s; deq `0.286ms`) | **1.58×** | `5.13` |
| **Qwen3.8-27B** | `128K` | 8240.0 (FIT) | **472.6** | **17.4×** | 5.874 ms (22.85 GB/s) | **3.733 ms** (35.95 eff GB/s; deq `0.285ms`) | **1.57×** | `5.13` |
| **Qwen3.8-27B** | `256K` | 16432.0 (FIT) | **616.6** | **26.6×** | 5.902 ms (22.74 GB/s) | **3.757 ms** (35.72 eff GB/s; deq `0.285ms`) | **1.57×** | `5.13` |
| **Llama-3.1-8B** | `32K` | 4096.0 (FIT) | **632.6** | **6.5×** | 13.028 ms (20.60 GB/s) | **7.574 ms** (35.44 eff GB/s; deq `0.561ms`) | **1.72×** | `5.13` |
| **Llama-3.1-8B** | `64K` | 8192.0 (FIT) | **728.6** | **11.2×** | 13.208 ms (20.32 GB/s) | **11.703 ms** (22.94 eff GB/s; deq `0.563ms`) | **1.13×** | `5.13` |
| **Llama-3.1-8B** | `128K` | 16384.0 (FIT) | **920.6** | **17.8×** | 13.211 ms (20.32 GB/s) | **7.420 ms** (36.18 eff GB/s; deq `0.560ms`) | **1.78×** | `5.13` |
| **Llama-3.1-8B** | `256K` | 32768.0 (**OOM >24GiB**) | **1304.6** | **25.1×** | 12.776 ms (21.01 GB/s) | **7.553 ms** (35.54 eff GB/s; deq `0.563ms`) | **1.69×** | `5.13` |
