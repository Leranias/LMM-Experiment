# LMM_Experiment: Low-Memory Models (`1.58-Bit` / Sub-1-Bit MLA + Engram + Hyperloop) & Ultra-Low-VRAM Training

[![CI (CPU Tests)](https://github.com/Leranias/LMM-Experiment/actions/workflows/ci.yml/badge.svg)](https://github.com/Leranias/LMM-Experiment/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

> **Naming Note:** *LMM* stands for **Low-Memory Model** — a text-only, open-source LLM architecture and low-precision training systems research repository (not a multimodal/vision model).

An independent, reproducible systems & architecture research repository building **sub-1-GB ternary language models** (`Full-Rank 1.58-Bit BitLinear` / `LowRankBitLinear` + `Multi-Head Latent Attention` + `Hadamard-INT4 Engram` + `Adaptive MoD Hyperloop`) and **ultra-low-VRAM training (`16.0 → 5.39 → 2.03 B/Param`)** on consumer (`RTX 3060 12 GB`) and single-GPU cloud hardware (`L4`, `A100`, `RTX PRO 6000 Blackwell`).

| Dimension | Summary |
| :--- | :--- |
| **Problem** | Standard 1B–3B LLMs require 16+ B/Param static VRAM for training (`>16–48 GB`) and 2–6 GB for inference, locking independent researchers and everyday users out of training and running high-capacity models locally. |
| **Architecture (`v3`)** | Full-Rank `1.58-Bit BitLinear` + DeepSeek-style **MLA** (`90.6%` KV-cache compression) + **Hadamard-INT4 Engram** (`51.5B` virtual N-gram slots) + **Hyperloop Adaptive MoD** (`28` virtual / `18.0` effective layers, strictly causal) + lossless **Base-3 (`1.60 b/w`) + INT8-g64 + INT4 + MTP-2** inference packing (`~355–395 MiB` for 1B). |
| **Training Stack** | Bitwise IEEE-754 Stochastic Rounding (`BF16` & `FP8 E4M3` masters), custom ABI-free CUDA-C kernels (`16.6×` optimizer speedup), fast compiled **`NorMuonInt8SR`** (`5.39 B/Param` static VRAM), native `cuBLASLt` FP8 forward/backward, Pure-GPU LOMO (`2.03 B/Param`), and shard-level `IterableDataset.state_dict()` streaming resume. |
| **Verification** | `208` automated `pytest` unit tests, 59 controlled knowledge-density ablations, reproducible downstream eval harness (`scripts/eval_benchmarks.py`), and full publication of negative results. See [`docs/ROADMAP.md`](docs/ROADMAP.md). |

```mermaid
flowchart LR
    Tok["Tokens (Qwen2.5 Vocab 152k)"] --> Emb["Factorized Tied Embed (INT8-g64)"]
    Emb --> Pre["Prelude: 2 MLA Layers (100% Tokens + Hadamard-INT4 Engram)"]
    Pre --> Core["Hyperloop Core: 8 MLA Layers x 3 Loops (2x2 Sinkhorn mHC + Causal Adaptive MoD 100%/50%/25%)"]
    Core --> Coda["Coda: 2 MLA Layers (100% Tokens + Hadamard-INT4 Engram)"]
    Coda --> Head["Tied LM Head (ChunkedCE) + Sparse MTP-2 (50% Train / Speculative Decode)"]
    Core -. "All Linear Weights: Full-Rank 1.58-Bit BitLinear (Base-3 1.60 b/w Packed)" .-> Coda
```

> **Transparency Note (AI-Assisted Development):**  
> I am an independent developer without a formal CS degree or university cluster. All architectural hypotheses, experimental designs, A/B controls, and ablation decisions in this repository are human-directed; PyTorch, Triton, and native CUDA C implementations were developed iteratively with AI assistance (Gemini / Antigravity). Every claim below is backed by runnable scripts, `208` automated `pytest` unit tests, and raw hardware measurements—including failed experiments and honest limitations.

---

## Key Empirical Findings

### 1. Architecture Evolution: `v2` (`0.64-Bit LowRank`) → `v3` (`Full-Rank 1.58-Bit + Hyperloop + Hadamard-INT4`)
* **Engram Compensation (`M2C`, 3k steps, `4.61M` TinyStories tokens):** Compressing linear layers by `6.3×` (`1.58-bit` → `0.25-bit`, `3.15M` → `500k` linear params) causes severe degradation without external memory. Adding a deterministic Multi-Head N-Gram `EngramTable` recovers **`+0.4074` loss (`> 61%` of the compression gap)** (`3.1862` vs. `3.5936`).
* **Mixed-Precision Edge Blocks (`M3/M4`, 5k steps, `122.88M` FineWeb-Edu tokens):** Keeping only the first and last transformer blocks at `1.58-bit` (`BitLinear`) and inner blocks at `0.50-bit` (`LowRankBitLinear`, weighted `EffBits = 0.6343`, `~25.2×` weight-bit compression vs. BF16) reduces the quantization gap against an identical 16-bit MLA baseline (`4.2860` L10) to **`+0.1625` L10 loss (`4.4485`)**.
* **Mamba → MLA Pivot:** Replacing `Mamba` with DeepSeek-inspired **Multi-Head Latent Attention (MLA)** (with decoupled `k_rope` kept in BF16) matched sub-1-bit loss (`4.4485` vs. `4.4482`), achieved **`90.62%` KV-cache compression**, eliminated `mamba-ssm` build/graph-break issues (`1` contiguous TorchDynamo graph), and scaled to `72.3k tok/s` on Blackwell.
* **Phase-0 Iso-Byte Discovery (`v3` Flagship Pivot, `2,500` steps, `5.12M` tokens, fixed `hidden_size=512`, `-0.006%` linear byte match):** Comparing `LowRankBitLinear` against **Full-Rank `1.58-Bit BitLinear`** at identical packed linear bytes proved that Full-Rank `1.58-Bit` (`1` GEMM, `0` `mid_norm`) strictly beats `LowRankBitLinear` at **10/10** evaluation checkpoints: **`Val = 6.2596` (`2.323×` TVM, #1 all-time)**, **`+37.1%` higher throughput**, **`+43.2%` higher wall-clock TVM**, `-119 MiB` lower VRAM, and richer Hyperloop diversity (`inter_loop_cos = 0.706` vs. `0.782`). This directly defines flagship config [`configs/v3_1b_fullrank_hyperloop.yaml`](configs/v3_1b_fullrank_hyperloop.yaml) (`922.9M` real params, `~355 MiB` packed, `5.39 B/Param` static VRAM).

### 2. Lossless Low-Precision Training (`16.00 → 6.03 → 5.03 → 2.03 B/Param`)
* **Eliminating FP32 Master Weights & States (`40M` proxy, 2,000 steps, Seed 42):** Naive `BF16` (RNE) drifts (`+0.0559` loss) due to sub-ULP underflow. Using **`BF16` master weights with bitwise IEEE-754 Stochastic Rounding (SR)** + block-wise **`int8` (`m_t` with SR) / `uint8` (`sqrt(v_t)` with 1-LSB floor)** reaches **`6.03 B/Param`** (`-62.3%` static VRAM) with **zero convergence loss** (`6.7228` vs. `6.7255` FP32 baseline, `-0.0027`).
* **1-Pass Native CUDA C Kernels & `int4` States (`5.03 B/Param`):** Custom `nvcc` kernels (`src/model/cuda_kernels.cu`, compiled without `--use_fast_math` for exact IEEE-754 parity) accelerate the 1B optimizer step by **`16.6×`** (`930.7 ms` → `56.2 ms`) and drop static memory to `5.03 B/Param`.
* **Training Speed v2 (`main`):** Fixing historical prefix masking (`train_on_context: true`), adding `ChunkedLinearCE(512/auto)`, `rank_align: 64`, `FastTernaryLinearFn` with `weight._version` caching, and native `cuBLASLt` `FP8` matmuls boosted 1B throughput by **`3.22×`** locally on RTX 3060 (`447` → `1,438 loss_tok/s`) and **`2.44×`** on Colab L4 (`2,097` → `5,119 loss_tok/s`).

### 3. Local Packed Inference (`1B` Model in `~355–395 MiB` VRAM)
* **Track-4E Lossless Sweet Spot (`Base-3` + `INT8-g64` + `INT4`):** Packing ternary linear weights with **Base-3 (`5` trits/byte = `1.60 b/w`)**, tied embeddings with **per-group `INT8-g64`**, and Engram tables with **per-group `INT4`** shrinks the `976.65M` `v2-1B` checkpoint from `3,756.1 MiB` down to **`395.2 MiB`** (`-53.7%` vs. 2-bit/FP16-embed `853.5 MiB`) at **`+0.14%` PPL** (`v3-1B` targets `~355 MiB` packed, `~1.14 GiB` including a 32k MLA KV-cache).
* **Self-Speculative Decoding (`--speculative-mtp`):** Exporting the already-trained `MTP-2` head (`--include-mtp`) unlocks bit-exact greedy 2-token self-speculative decoding with full `MLAKVCache` + `EngramTable`/`HadamardInt4STEEngram` `Conv1d` state rollback on draft rejection.
* Legacy 2-bit PyTorch decode runs on an RTX 3060 at **`16.2–18.9 tok/s`** (`1,115 MiB` VRAM with CUDA Graphs, or **`415–676 MiB`** with CPU-pinned Engram).

### 4. Ultra-Low-VRAM Research Fork (`exp/ultra-low-vram-8b`)
Tested on a single **RTX 3060 (12 GB VRAM) + 32 GB System RAM** (`141 passed, 1 skipped`):

| Model (Real / Virtual) | Strategy | GPU Static (`B/P`) | Steady / Peak VRAM | Peak RAM | `loss_tok/s` | Loss |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **1B** (`0.98B / 1.86B`) | Baseline v2 (`BF16+INT4`, `GC100`) | `5.03` | `5,375 / 8,358 MiB` | `0 GiB` | `1,027` | `11.0047` (8 st.) |
| **1B** (`0.98B / 1.86B`) | **Pure-GPU LOMO** (`0` offload) | `3.03` | `3,464 / 4,543 MiB` | `0 GiB` | `642` | `10.7617` (8 st.) |
| **1B** (`0.98B / 1.86B`) | **2-Bit GPU + RAM Master + CPU-Eng** | `0.86` | **`624 / 1,962 MiB`** | `3.02 GiB` | `527` | **`10.9934`** (8 st.) |
| **4.19B / 10.12B** | **LOMO + 2-Bit GPU + CPU-Eng** | **`0.434`** | **`1,739 / 2,780 MiB`** | `13.87 GiB` | `93–100` | `12.29 → 11.00` (10 st.) |
| **5.26B / 12.55B** | **LOMO + 2-Bit GPU + CPU-Eng** | **`0.403`** | **`2,113 / 3,308 MiB`** | `16.86 GiB` | `75` | `12.38 → 12.04` (3 st.) |

* **Pure-GPU 1-Byte Master + SR (`2.03–2.05 B/Param`, 2,500-step cosine-decay gate passed):** `FP8 E4M3` without SR froze completely (`0.000%` weight flips at 100 steps). Over a full **2,500-step, `5.12M`-token FineWeb-Edu cosine-decay run (`LR 8e-4 → 3e-5`, `204.8k` held-out val tokens)** on the 40M proxy, both **`FP8 E4M3 + bitwise IEEE-754 SR + INT4` (`2.03 B/Param`, Val `6.6213`, PPL `750.9`, `+7.3%` faster)** and **`Block-INT8 + SR + INT4` (`2.05 B/Param`, Val `6.6357`, PPL `761.8`, `+11.0%` faster)** outperformed `BF16 + SR + INT4` (`3.03 B/Param`, Val `6.6378`, PPL `763.4`) with **lower mean `gnorm`** (`1.72`/`1.74` vs. `1.76`) and **zero late-decay freezing** (`Val` drop Step 2000→2500: `-0.0377` vs. `-0.0367`).

### 5. Opt-In Ultra-Low-VRAM & `v3` Architecture Modes on `main`
All advanced memory, kernel, and `v3` architecture modes are integrated on `main` as **strictly opt-in YAML flags** (all disabled by default so existing configs such as `configs/p4_1b_v2_maxspeed.yaml` remain 100% bit-identical). Invalid combinations fail loudly via `ConfigValidationError` (zero silent fallbacks):

| Opt-In YAML Flag | Default | Effect | Required / Validated Config Constraints |
| :--- | :--- | :--- | :--- |
| `precision.master_dtype: "fp8_e4m3"` | `"bf16"` / `"fp32"` | Linear master weights in raw FP8 E4M3FN + exact IEEE-754 SR + INT4 states (`4.03 B/P`, or **`2.03 B/P`** with LOMO) | `stochastic_rounding: true`, `optimizer_state_dtype: "int4"`, `optimizer_state_stochastic_rounding: true`, `optimizer_state_block_size` in `[64, 1024]`, `optimizer` in `("adamw", "adamw_fused")`, `bitlinear.enabled: true`, `device: "cuda..."`, `torch_compile: false` |
| `training.in_backward_step: true` *(optional `lomo_per_param_clip`, default `0.35`)* | `false` | Pure-GPU LOMO in-backward updates freeing `param.grad` immediately (`-2.0 B/P` grad VRAM; `3.03 B/P` on `bf16+int4`, **`2.03 B/P`** with `fp8_e4m3`) | `master_dtype` in `("bf16", "fp8_e4m3")`, `optimizer_state_dtype` in `("int4", "int8")`, `optimizer` in `("adamw", "adamw_fused")`, **`grad_accum_steps: 1`**, `torch_compile: false`, `lomo_per_param_clip >= 0` |
| `model.engram.offload_to_cpu: true` | `false` | Keeps `EngramTable.embeddings` + sparse moments strictly in host RAM (`0 MiB` VRAM for Engram tables); single hoisted D2H transfer + sparse CPU AdamW | `model.engram.enabled: true`, `torch_compile: false` *(combinable with `fp32`, `bf16`, `fp8_e4m3`, and `in_backward_step: true`)* |
| `model.bitlinear.cutlass_int8_epilogue_fwd: true` & `cutlass_int8_backward_dx: true` | `false` | `sm_80+` 3-stage `cp.async.cg + ldmatrix.x4 + mma.m16n8k32` INT8 Tensor Core GEMM with fused register→BF16 epilogue (`@torch.library.custom_op` CUDAGraph-safe) | `model.bitlinear.enabled: true`, `fast_ternary_autograd: true` *(auto-fallback on `< sm_80` or without `nvcc`; set `LMM_CUDA_CACHE_DIR` for `< 5 ms` `.so` reload)* |
| `model.bitlinear.matmul_backend: "fp8"` & `fp8_backward: true` *(`fp8_grad_dtype: "e5m2" \| "e4m3"`, `fp8_fast_accum: false`)* | `"auto"` / `false` | Full native `cuBLASLt` FP8 Tensor Core training (`torch._scaled_mm`) for Ada/Hopper/Blackwell (`sm_89`/`sm_90`/`sm_100`/`sm_120`): 100% exact dynamic scaling, fused CUDA-C quant+transpose, compile-safe in-place FP8 caches | `model.bitlinear.enabled: true`, `fast_ternary_autograd: true`, `matmul_backend: "fp8"` *(auto-fallback to BF16/INT8 on `< sm_89` or non-mult-16 dims such as `M=1` decoding)* |
| `training.optimizer: "normuon_int8_sr"` *(`compile_muon_step`, `mtp_t2_weight`, `mtp_t2_keep_frac`, `entity_contrastive_weight`, `value_residual`, `data.dataset_mix`)* | `"adamw_fused"` / `0.0` / `false` | Streaming `<=32M` sub-bucketed compiled 8-bit NorMuon-QAT (`5.39–5.67 B/P`) + `SparseMTP2(keep_frac=0.50)` (`-50%` MTP FLOPs/HBM) + zero-sync Entity-Contrastive InfoNCE + optional `c_kv` value residual + shard-level `IterableDataset.state_dict()` streaming resume | `precision.master_dtype: "bf16"`, `model.bitlinear.enabled: true`, `in_backward_step: false` *(all opt-in flags default OFF)* |
| **`v3` Architecture:** `model.mla.hyperloop.enabled: true` & `model.engram.mode: "hadamard_int4_ste"` | `false` / `"standard"` | `HyperloopMLAStack` (`Prelude + Core × L + Coda`, exact `2×2` Sinkhorn mHC, per-loop FiLM, strictly causal ascending-sorted Adaptive MoD with mult-16 FP8 rounding) + coprime Hadamard-Product INT4-STE Engram (`51.5B` virtual slots) | `model.backend: "mla"`, `prelude + core + coda == num_layers`, `engram.layer_indices` strictly on `100%`-routed layers (`Conv1d` parity), `gcd(prime_u, prime_v) == 1`, `len(mod_loop_caps) == num_loops - 1` |

All modes support rotating checkpoints (`save_total_limit <= 2`), `--resume`, and cached `generate()`. The experimental `2-Bit-on-GPU + RAM-Master` offload engine (Exp 1 / 4.19B–5.26B probes) remains isolated on branch `exp/ultra-low-vram-8b`.

### 6. Knowledge-Density & Token-Value Multiplier Lab (`exp/knowledge-density-lab`)
An isolated multi-track research branch (`59` controlled RTX 3060 experiments across Rounds 1–4 + Phase-0 Iso-Byte Gate on the `40M` proxy, streaming FineWeb-Edu + `640` synthetic fact/paraphrase/counterfactual probes, strict iso-byte cap `<= 51.2634 MiB`, all `59` raw JSON logs committed):

| Run (`2,500` steps, `eval_every=250`, Seed 42) | Val Loss (Δ) | Val PPL | `TVM_unique` | Fact NLL | Entity Binding (`bits/MB`) | Packed Size (Δ) | Static VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_40m` (`BF16+SR+INT8`, `m_sr`, LowRank) | `6.5599` | `706.2` | `1.000×` | `1.1129` | `3.74` | `51.2634 MiB` (`0 B`) | `6.03 B/P` |
| `r2_super_vnext` *(7-winner Round-2 stack)* | `6.2832` (`-0.2767`) | `535.5` | `2.084×` | `1.1095` | `4.77` | `51.2631 MiB` (`-298 B`) | `5.67 B/P` |
| `r4_dream_combo_v4_bf16` *(LowRank + Hyperloop MoD + Hadamard-INT4)* | `6.2625` (`-0.2974`) | `524.5` | `2.224×` | `1.0894` | `5.75` | `51.2403 MiB` (`-23.6 KB`) | `5.67 B/P` |
| **`r4_iso_byte_fullrank_158bit`** *(**Phase-0 Winner:** Full-Rank `1.58-Bit` + `v3` stack)* | **`6.2596` (`-0.3003`)** | **`523.0`** | **`2.323×`** | **`1.0798`** | **`6.35`** | **`51.2269 MiB` (`-37.3 KB`)** | **`5.67 B/P`** |

* **Round-4 Frontier Highlights:** `r4c_fp8_normuon_int8` passed full 2,500-step cosine decay with `0.000%` FP8 saturation (`2.048 B/P` steady) via a 0-byte `w_scale=0.125` exponent shift; `r4_dream_combo_v4_fp8` verified `TIER1` lossless convergence (`Δ=+0.0124`) at `+10.5%` speed and `-765 MiB` VRAM; `r4e_inference_pareto` mapped the exact `<350 MiB` `INT4`-Embed Lobotomy Cliff (`+50%..+137%` PPL) vs. the lossless `395.2 MiB` `Base-3 + INT8-g64 + INT4` Sweet Spot (`+0.14%` PPL).

### 7. Real Downstream Benchmarks (`scripts/eval_benchmarks.py`)
Initial zero-shot evaluation of the **`v2-1B` Cooldown checkpoint** (`step_00127000`, `~3.3B` tokens seen, `976.6M` real / `1.86B` virtual params, `395 MiB` packed, `n=250` per multiple-choice task, `128k` tokens on WikiText-2 test split):

| Model (Packed Size) | Tokens Seen | WikiText-2 PPL ↓ | HellaSwag (`acc_norm`) ↑ | ARC-Easy (`acc_norm`) ↑ | PIQA (`acc` / `acc_norm`) ↑ | WinoGrande (`acc`) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Random Chance* | — | — | *25.0%* | *25.0%* | *50.0%* | *50.0%* |
| **`v2-1B` (`0.64-Bit LowRank`, `395 MiB`)** | `~3.3B` | **`44.36`** | **`42.00%`** *(±3.1%)* | **`45.60%`** *(±3.2%)* | **`62.40%`** / `60.40%` | `50.40%` *(±3.2%)* |
| **`v3-1B` (`Full-Rank 1.58-Bit + Hyperloop`, `~355 MiB`)** | *Training* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

> **Honest takeaway:** At `~3.3B` tokens (`~16%` Chinchilla) and `0.64-bit` Low-Rank compression, `v2-1B` already shows clear above-chance commonsense/science signal (`PIQA 62.4%`, `ARC-Easy 45.6%`, `HellaSwag 42.0%`), while `WinoGrande` (`50.4%`) remains at chance—directly motivating our **`v3-1B` Full-Rank `1.58-Bit + Hyperloop + Hadamard-INT4`** pretraining run (`configs/v3_1b_fullrank_hyperloop.yaml`) and full `n>=1000` `--compare-baseline` runs against standard open models.

---

## Honest Negative Results & Limitations

To keep expectations grounded, here is what **did not work** or remains unproven:

1. **Offloading is not for pretraining:** Training `4.19B` in `2.71 GiB` VRAM on an RTX 3060 proves memory feasibility and is useful for local prototyping/SFT, but at `~93–100 loss_tok/s` (PCIe-bound at `GA=1`), 1B tokens would take ~124 days. Real pretraining requires Pure-GPU (`LOMO` / `v2` / `v3` stack) on cloud GPUs.
2. **FP8 RNE & Scaled FP8 failed:** `FP8 E4M3` without stochastic rounding froze ternary weights (`0.000%` flips, `gnorm = 3.60`). Scaling FP8 (`amax -> 16.0`) increased SR variance and worsened loss (`+0.021`).
3. **Liger-Kernel regression (`-22.9%`):** With factorized embeddings (`embed_dim=768, V=151,936`), Liger's chunk heuristic shrank to `32` tokens, streaming `lm_head` `1,536×` per step. Replaced by Pure-PyTorch `ChunkedLinearCE(512/auto)` (`3.3×` faster on L4).
4. **PyTorch Inference Roofline:** Unfused unpacking in PyTorch reads/writes `~2.5 GB/token` instead of `~260–395 MiB`, capping RTX 3060 decode speed at `~16–19 tok/s`. True `200–400+ tok/s` requires a fused CUDA/C++ decode kernel (`T-MAC LUT` / `llama.cpp` integration — see [`docs/ROADMAP.md`](docs/ROADMAP.md)).
5. **Undertrained `v2-1B` & Pending Full Baseline Evals:** `v2-1B` (`step_00127000`, `~3.3B` tokens) still lags heavily trained 100B–15T-token baselines (notably `WinoGrande 50.4%` at `n=250`, weak math and rare world facts). Full `n >= 1000` side-by-side `--compare-baseline` tables against `Qwen2.5-0.5B` / `SmolLM2-360M` will be published once `v3-1B` completes training.
6. **Scale-Horizon Caveat for `int4`/`fp8`:** `6.03 B/Param` (`BF16+SR+INT8+mSR`) and `2.03–2.05 B/Param` (`FP8/Block-INT8+SR+INT4`) are verified over `2,000–2,500` steps (`4–5.1M` tokens) on the 40M proxy with full cosine decay, but have not yet been stress-tested over multi-billion-token runs at `1B–5B` scale.
7. **Packed 2-Bit Training Mainloop & Grouped Low-Rank GEMMs at `BS=32`:** At `BS=32 × T=768` (`M = 24,576`), weights are only `0.2%–5.2%` of linear HBM traffic (`AI = 349–2,411 FLOP/B` vs. A100 INT8 ridge `306 FLOP/B`). Unpacking 2-bit ternary weights inside the Tensor Core mainloop added `+2.9%` to `+7.9%` compute-bound slowdown on Ampere (`sm_86`), and concatenating sibling Low-Rank weights slowed INT8 GEMMs (`0.41–0.44×`). Packed Base-3 / 2-bit therefore remains reserved for memory-bound decode inference (`scripts/export_packed.py`).
8. **Knowledge-Density Lab Failures & Trade-Offs (`exp/knowledge-density-lab`):** Full unfiltered post-mortems and all 59 raw JSONs are published on the branch. Notable failures: raw-NLL surprise weighting (`c3_surprise_loss`, `+0.0225` Val regression / `0.905×` TVM), `d2_recurrent_mhc` under AdamW (`+0.0155` Val regression despite `#1` Fact Recall — cured by NorMuon!), `d1_bottleneck_routing` (`alpha=0` bilinear saddle), cold-start `a3_engram_latent_key` (`1.5046` Fact NLL), `r4c_normuon_e3b_consensus` (`+0.0761` Val polar-vs-raw sign flip), `r4d_no_midnorm_rankdrop` (`+0.2106` collapse proving the `97.7%` Zero-Spare-Rank Law), `INT4`-Embed Lobotomy Cliff (`<350 MiB`, `+50%..+137%` PPL), and 40M / `5.12M`-token proxy scope.

---

## Quickstart & Reproducibility

### 1. Setup & Verification
```bash
git clone https://github.com/Leranias/LMM-Experiment.git
cd LMM-Experiment
pip install -e ".[dev,eval]"

# Run full unit-test suite (208 tests on CUDA; CPU-safe subset runs automatically in GitHub Actions CI)
pytest -v
```

### 2. Run Flagship `v3-1B` or Legacy `v2-1B` Pretraining (Streaming, `save_total_limit <= 2`)
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# v3 Flagship: Full-Rank 1.58-Bit + Hyperloop Adaptive MoD + Hadamard-INT4 Engram + NorMuonInt8SR
# Defaults to Colab L4 24 GB (BS=4xGA=8); set BS=32xGA=1, GradCkpt=false on 80-96 GB Blackwell/H100
python scripts/train.py --config configs/v3_1b_fullrank_hyperloop.yaml --resume

# Legacy v2: 0.64-Bit LowRankBitLinear 1B baseline
python scripts/train.py --config configs/p4_1b_v2_maxspeed.yaml --resume
```

### 3. Export Lossless Base-3 Model, Evaluate Benchmarks & Run Local Inference
```bash
# Lossless Base-3 (1.60 b/w) + INT8-g64 Embed + INT4 Engram + opt-in MTP-2 speculative head
python scripts/export_packed.py --checkpoint path/to/checkpoint.pt --config configs/v3_1b_fullrank_hyperloop.yaml \
  --linear-pack-mode base3 --embed-dtype int8_g64 --engram-dtype int4 --include-mtp \
  --output model_base3_sweetspot.safetensors

# Reproducible downstream benchmarks (optionally side-by-side against a Hugging Face baseline)
python scripts/eval_benchmarks.py --checkpoint model_base3_sweetspot.safetensors \
  --tasks wikitext2,hellaswag,arc_easy,piqa,winogrande --limit 1000 \
  --compare-baseline Qwen/Qwen2.5-0.5B --output runs/evals/model_eval.json

# Local inference (standard chat or bit-exact greedy --speculative-mtp)
python scripts/infer_local.py --checkpoint model_base3_sweetspot.safetensors --chat
python scripts/infer_local.py --checkpoint model_base3_sweetspot.safetensors --speculative-mtp
```

### 4. Reproduce 4.19B / 10.12B-Virtual Probe on 12 GB VRAM (Research Branch)
```bash
git checkout exp/ultra-low-vram-8b
python scripts/run_ultra_low_vram_probe.py --config configs/exp_8b_virtual_12gb.yaml --steps 10
```

---

## Detailed Reports & Roadmap
* [`docs/ROADMAP.md`](docs/ROADMAP.md) — Public engineering & research roadmap (completed phases, `v3-1B` acceptance criteria, native `Base-3`/`T-MAC` decode kernel, Round-5 persistent vector session memory, and `v3-3B` compute-grant track).
* [`docs/BENCHMARK_SPEED_V2.md`](docs/BENCHMARK_SPEED_V2.md) — Full profiling breakdown, kernel benchmarks, and cloud cost projections (`$11.77–$13.79 / 1B Loss-Tokens` on RTX 5090).
* [`docs/RESEARCH_ULTRA_LOW_VRAM.md`](https://github.com/Leranias/LMM-Experiment/blob/exp/ultra-low-vram-8b/docs/RESEARCH_ULTRA_LOW_VRAM.md) — Experiments 1, 2, 3 and 4.19B/5.26B memory ceilings on RTX 3060 12 GB (on branch `exp/ultra-low-vram-8b`).
* [`docs/RESEARCH_KNOWLEDGE_DENSITY.md`](https://github.com/Leranias/LMM-Experiment/blob/exp/knowledge-density-lab/docs/RESEARCH_KNOWLEDGE_DENSITY.md) — Full 59-run Rounds 1–4 + Phase-0 Iso-Byte Gate report, unfiltered failure post-mortems, and raw JSON logs (on branch `exp/knowledge-density-lab`).

---

## License & Third-Party Notices
* **Repository Code:** Licensed under the [Apache License 2.0](LICENSE) (provided `"AS IS"`, without warranty or liability).
* **External Datasets & Tokenizers:** This repository does **not** redistribute third-party datasets or pretrained weights. Training scripts stream data and load tokenizers directly from Hugging Face under their respective licenses (e.g., `Qwen/Qwen2.5-0.5B` tokenizer: Apache-2.0; `HuggingFaceFW/fineweb-edu`: ODC-By 1.0; `HuggingFaceTB/smollm-corpus`: Apache-2.0; `HuggingFaceTB/smoltalk2`: Apache-2.0). Users are responsible for complying with the licenses of any external datasets or models they choose to use.
