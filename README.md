# LMM_Experiment: Sub-1-Bit MLA + Engram & Ultra-Low-VRAM Training

> **Naming Note:** *LMM* here stands for **Low-Memory Model** — a text-only ultra-low-precision LLM architecture & training systems research repository (not a multimodal/vision model).

An independent, reproducible systems & architecture research repository exploring **0.64-bit Low-Rank ternary language models** (`LowRankBitLinear` + `Multi-Head Latent Attention` + `Engram` N-gram lookup tables) and **low-precision training (`6.03` → `5.03` → `2.05 B/Param`)** on consumer (`RTX 3060 12 GB`) and single-GPU cloud hardware (`L4`, `A100`, `RTX PRO 6000 Blackwell`).

> **Transparency Note (AI-Assisted Development):**  
> I am an independent developer without a formal CS degree or university cluster. All architectural hypotheses, experimental designs, A/B controls, and ablation decisions in this repository are human-directed; PyTorch, Triton, and native CUDA C implementations were developed iteratively with AI assistance (Gemini / Antigravity). Every claim below is backed by runnable scripts, `140+` automated `pytest` unit tests, and raw hardware measurements—including failed experiments and honest limitations.

---

## Key Empirical Findings

### 1. Architecture: `0.64-Bit LowRankBitLinear` + `MLA` + `Engram`
* **Engram Compensation (`M2C`, 3k steps, `4.61M` TinyStories tokens):** Compressing linear layers by `6.3×` (`1.58-bit` → `0.25-bit`, `3.15M` → `500k` linear params) causes severe degradation without external memory. Adding a deterministic Multi-Head N-Gram `EngramTable` recovers **`+0.4074` loss (`> 61%` of the compression gap)** (`3.1862` vs. `3.5936`).
* **Mixed-Precision Edge Blocks (`M3/M4`, 5k steps, `122.88M` FineWeb-Edu tokens):** Keeping only the first and last transformer blocks at `1.58-bit` (`BitLinear`) and inner blocks at `0.50-bit` (`LowRankBitLinear`, weighted `EffBits = 0.6343`, `~25.2×` weight-bit compression vs. BF16) reduces the quantization gap against an identical 16-bit MLA baseline (`4.2860` L10) to **`+0.1625` L10 loss (`4.4485`)**.
* **Mamba → MLA Pivot:** Replacing `Mamba` with DeepSeek-inspired **Multi-Head Latent Attention (MLA)** (with decoupled `k_rope` kept in BF16) matched sub-1-bit loss (`4.4485` vs. `4.4482`), achieved **`90.62%` KV-cache compression**, eliminated `mamba-ssm` build/graph-break issues (`1` contiguous TorchDynamo graph), and scaled to `72.3k tok/s` on Blackwell.

### 2. Lossless Low-Precision Training (`16.00 → 6.03 → 5.03 B/Param`)
* **Eliminating FP32 Master Weights & States (`40M` proxy, 2,000 steps, Seed 42):** Naive `BF16` (RNE) drifts (`+0.0559` loss) due to sub-ULP underflow. Using **`BF16` master weights with bitwise IEEE-754 Stochastic Rounding (SR)** + block-wise **`int8` (`m_t` with SR) / `uint8` (`sqrt(v_t)` with 1-LSB floor)** reaches **`6.03 B/Param`** (`-62.3%` static VRAM) with **zero convergence loss** (`6.7228` vs. `6.7255` FP32 baseline, `-0.0027`).
* **1-Pass Native CUDA C Kernels & `int4` States (`5.03 B/Param`):** Custom `nvcc` kernels (`src/model/cuda_kernels.cu`, compiled without `--use_fast_math` for exact IEEE-754 parity) accelerate the 1B optimizer step by **`16.6×`** (`930.7 ms` → `56.2 ms`) and drop static memory to `5.03 B/Param`.
* **Training Speed v2 (`main`):** Fixing historical prefix masking (`train_on_context: true`), adding `ChunkedLinearCE(512)`, `rank_align: 64`, `FastTernaryLinearFn` with `weight._version` caching, and `FP8` matmuls boosted 1B throughput by **`3.22×`** locally on RTX 3060 (`447` → `1,438 loss_tok/s`) and **`2.44×`** on Colab L4 (`2,097` → `5,119 loss_tok/s`).

### 3. Local 2-Bit Inference (`1B` Model in `< 1 GB` VRAM)
* A `976.65M` real (`1.86B` virtual) 1B MLA model trained for 40k steps (`983M` tokens, `L10 = 3.6256`) + 2k SFT steps (`L10 = 2.4544`) packs losslessly from `3,756.1 MiB` down to **`853.5 MiB`** (`636.5 MiB` with INT8 Engram; all 224 linear layers occupy `144.2 MiB`).
* Runs locally on an RTX 3060 at **`16.2–18.9 tok/s`** (`1,115 MiB` VRAM with CUDA Graphs, or **`415–676 MiB`** with CPU-pinned Engram).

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

### 5. Opt-In Ultra-Low-VRAM Modes on `main`
The three verified Pure-GPU / sparse-Engram winners are integrated on `main` as **strictly opt-in YAML flags** (all disabled by default so existing configs such as `configs/p4_1b_v2_maxspeed.yaml` remain 100% bit-identical). Invalid combinations fail loudly via `ConfigValidationError` (zero silent fallbacks):

| Opt-In YAML Flag | Default | Memory Effect | Required / Validated Config Constraints |
| :--- | :--- | :--- | :--- |
| `precision.master_dtype: "fp8_e4m3"` | `"bf16"` / `"fp32"` | Linear master weights in raw FP8 E4M3FN + exact IEEE-754 SR + INT4 states (`4.03 B/P`, or **`2.03 B/P`** with LOMO) | `stochastic_rounding: true`, `optimizer_state_dtype: "int4"`, `optimizer_state_stochastic_rounding: true`, `optimizer_state_block_size` in `[64, 1024]`, `optimizer` in `("adamw", "adamw_fused")`, `bitlinear.enabled: true` (`1.58bit`/`1bit`/`lowrank_bitlinear`), `device: "cuda..."`, `torch_compile: false` |
| `training.in_backward_step: true` *(optional `training.lomo_per_param_clip`, default `0.35`)* | `false` | Pure-GPU LOMO in-backward updates freeing `param.grad` immediately (`-2.0 B/P` grad VRAM; `3.03 B/P` on `bf16+int4`, **`2.03 B/P`** combined with `fp8_e4m3`) | `master_dtype` in `("bf16", "fp8_e4m3")`, `optimizer_state_dtype` in `("int4", "int8")`, `optimizer` in `("adamw", "adamw_fused")`, **`grad_accum_steps: 1`**, `torch_compile: false`, `lomo_per_param_clip >= 0` |
| `model.engram.offload_to_cpu: true` | `false` | Keeps `EngramTable.embeddings` + sparse moments strictly in host RAM (`0 MiB` VRAM for Engram tables); sparse CPU AdamW on touched rows | `model.engram.enabled: true`, `torch_compile: false` *(combinable with `fp32`, `bf16`, `fp8_e4m3`, and `in_backward_step: true`)* |
| `model.bitlinear.cutlass_int8_epilogue_fwd: true` & `cutlass_int8_backward_dx: true` | `false` | `sm_80+` 3-stage `cp.async.cg + ldmatrix.x4 + mma.m16n8k32` INT8 Tensor Core GEMM with fused register→BF16 epilogue (0 INT32 HBM, 0 register spills on `sm_80..sm_90`, `@torch.library.custom_op` CUDAGraph-safe) for Forward (`~98%` of 1B FLOPs) & Backward `dX` (`100%` of 1B `dX` FLOPs, `cos > 0.9999`) | `model.bitlinear.enabled: true`, `fast_ternary_autograd: true` *(auto-fallback on `< sm_80` or without `nvcc`; set `LMM_CUDA_CACHE_DIR` on Google Drive for `< 5 ms` `.so` reload across Colab sessions)* |
| `model.bitlinear.matmul_backend: "fp8"` & `fp8_backward: true` *(optional `fp8_grad_dtype: "e5m2" \| "e4m3"`, `fp8_fast_accum: false`)* | `"auto"` / `false` | Full native `cuBLASLt` FP8 Tensor Core training (`torch._scaled_mm`) for Ada/Hopper/Blackwell (`sm_89`/`sm_90`/`sm_100`/`sm_120`): 100% exact dynamic scaling (`E4M3` Fwd + `E5M2`/`E4M3` Bwd `dX` & `dW`), fused CUDA-C `Quant+Transpose`, `RMSNorm+FP8`, `SwiGLU+RMSNorm+FP8`, shared-input FP8 pre-quant, compile-safe in-place FP8 weight caches (`0` `state_dict` keys, `0` Dynamo breaks, CUDAGraph-safe), BF16 master weights preserved | `model.bitlinear.enabled: true`, `fast_ternary_autograd: true`, `matmul_backend: "fp8"` *(auto-fallback to BF16/INT8 on GPUs `< sm_89` or non-mult-16 dims such as `M=1` decoding)* |
| `training.optimizer: "normuon_int8_sr"` *(optional `training.compile_muon_step: true`, `training.mtp_t2_weight: 0.25`, `training.entity_contrastive_weight: 0.025`, `model.mla.value_residual: false`, `data.dataset_mix`, `checkpoint.allow_optimizer_switch`, `checkpoint.allow_new_aux_modules`)* | `"adamw_fused"` / `0.0` / `false` | Promoted from `exp/knowledge-density-lab` (`r3_prod_core`, `2.084×` TVM, `+29.4%` counterfactual entity binding): fast `mult-16` Tensor-Core super-bucketed & `torch.compile`'d long-axis 8-bit NorMuon-QAT (`5.67 B/P` < 8-bit AdamW) + training-only `ChunkedCE` MTP-2 head (`0 B` inf, stored outside `model_state_dict`) + zero-sync Entity-Contrastive InfoNCE (`0` params) + optional `c_kv` value residual (`+2 B/layer`) + deterministic schema-agnostic weighted streaming `dataset_mix` + safe mid-run optimizer-switch resume with 50-step LR micro-ramp | `precision.master_dtype: "bf16"`, `model.bitlinear.enabled: true` (`1.58bit`/`1bit`/`lowrank_bitlinear`), `in_backward_step: false` *(all opt-in flags default OFF; existing checkpoints remain 100% inference/export compatible)* |

All three modes (and their full combination) support rotating checkpoints (`save_total_limit <= 2`), `--resume`, and cached `generate()`. The experimental `2-Bit-on-GPU + RAM-Master` offload engine (Exp 1 / 4.19B–5.26B probes) remains isolated on branch `exp/ultra-low-vram-8b`.

### 6. Knowledge-Density & Token-Value Multiplier Lab (`exp/knowledge-density-lab`)
An isolated multi-track research branch (`20` single-feature Round-1 ablations @ `1,000` steps + `3` Round-2 `2,500`-step cosine runs on RTX 3060, `40M` proxy, streaming FineWeb-Edu + `640` synthetic fact/paraphrase/counterfactual probes, strict iso-byte cap `<= 51.2634 MiB`, all `23` raw JSON logs committed):

| Run (`2,500` steps, `eval_every=250`, Seed 42) | Val Loss (Δ) | Val PPL | Unique Tokens | `TVM_unique` | `TVM_total` | Fact NLL | Entity Binding (`bits/MB`) | Packed Size (Δ) | Static VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_40m` (`BF16+SR+INT8`, `m_sr`) | `6.5599` | `706.2` | `5.120M` | `1.000×` | `1.000×` | `1.1129` | `3.74` | `51.2634 MiB` (`0 B`) | `6.03 B/P` |
| **`r2_super_vnext`** *(7-winner iso-byte stack)* | **`6.2832` (`-0.2767`)** | **`535.5` (`-24.2%`)** | `5.120M` | **`2.084×`** | **`2.084×`** | **`1.1095`** | **`4.77` (`+27.5%`)** | **`51.2631 MiB` (`-298 B`)** | **`5.67 B/P`** |
| **`r2_super_rehearsal`** *(+ Contrast Active Recall)* | **`6.2902` (`-0.2697`)** | **`539.3` (`-23.6%`)** | **`4.180M` (`81.6%`)** | **`2.294×`** | `1.880×` | `1.1317` | **`3.87` (`+3.5%`)** | **`51.2631 MiB` (`-298 B`)** | **`5.67 B/P`** |

* **Top Isolated Drivers (Round 1, `17/19` beat baseline on Val Loss):** `b2_normuon_int8_sr` (long-axis NorMuon + INT8 SR on `LowRankBitLinear`: `-0.2350` Val, `1.755×` TVM, `0%` dead ranks, `5.666 B/Param` < 8-bit AdamW), `c1_mtp_t2` (`-0.0771`, `0 B` inf), `e3b_fast_slow_consolidate` (`-0.0438`, `0 B` inf), `e4b_ngram_future_bag` (`-0.0324`), `e1b_span_denoise_aux` (`-0.0307`), `a2_engram_int4_ste` (`-0.0306`, `3.555×` physical Engram rows at `-320 B`), `e4a_entity_contrastive_nce` (`-0.0292`, `0` params), `c2_mla_value_res` (`-0.0187`, `+22 B`), and specialist `d2_recurrent_mhc` (`#1` Fact Top-1 `54.54%` / Exact Span `3.61%` at `-23.3 KB`).
* **Round-4 Grand Frontier & Phase-0 Iso-Byte Gate (`exp/knowledge-density-lab`):** Full-stack `Hyperloop + Adaptive MoD (9L) + Hadamard-INT4 Engram + Sparse MTP-2 (50%) + Entity-NCE + NorMuonInt8SR` broke every record on `exp/knowledge-density-lab`—and the controlled **Phase-0 Iso-Byte Gate** (`r4_iso_byte_fullrank_158bit` vs. `r4_dream_combo_v4_bf16`, fixed `hidden_size=512`, `-0.00595%` linear match) proved that **Full-Rank `1.58-Bit BitLinear` beats `LowRankBitLinear` at identical bytes**: **`Val = 6.2596` (`2.323×` TVM, #1 all-time)**, `-13.7 KB` smaller, `-119 MiB` lower VRAM, and **`+37.1%` faster (`+43.2%` wall-clock TVM)**! Track 4E further mapped the real 1B lossless **`395.2 MiB` Sweet Spot** (`Base-3 1.60 b/w + INT8-g64 Embed + INT4-g32 Engram`, `+0.14%` PPL) vs. the `<350 MiB` INT4-Embed Lobotomy Cliff (`+50%..+137%` PPL).
* **Clean-Room v3 Modules & Downstream Evals on `main`:** Opt-in `HybridMLATransformer` (`src/model/hybrid_model.py`, backward-compatible shim in `dummy_model.py`), `HyperloopMLAStack` (`src/model/v3_hyperloop.py`), `HadamardInt4STEEngram` (`src/model/engram_hadamard.py`), `SparseMTP2(keep_frac=0.50)`, shard-level HF `IterableDataset.state_dict()` streaming resume, `Base-3`/`INT8-g64`/`--include-mtp`/`--speculative-mtp` inference export, `pyproject.toml`, and reproducible downstream benchmarks (`scripts/eval_benchmarks.py`: WikiText-2 PPL, HellaSwag, ARC-Easy/Challenge, PIQA, WinoGrande).

---

## Honest Negative Results & Limitations

To keep expectations grounded, here is what **did not work** or remains unproven:

1. **Offloading is not for pretraining:** Training `4.19B` in `2.71 GiB` VRAM on an RTX 3060 proves memory feasibility and is useful for local prototyping/SFT, but at `~93–100 loss_tok/s` (PCIe-bound at `GA=1`), 1B tokens would take ~124 days. Real pretraining requires Pure-GPU (`LOMO` / `v2` stack) on cloud GPUs.
2. **FP8 RNE & Scaled FP8 failed:** `FP8 E4M3` without stochastic rounding froze ternary weights (`0.000%` flips, `gnorm = 3.60`). Scaling FP8 (`amax -> 16.0`) increased SR variance and worsened loss (`+0.021`).
3. **Liger-Kernel regression (`-22.9%`):** With factorized embeddings (`embed_dim=768, V=151,936`), Liger's chunk heuristic shrank to `32` tokens, streaming `lm_head` `1,536×` per step. Replaced by Pure-PyTorch `ChunkedLinearCE(512)` (`3.3×` faster on L4).
4. **PyTorch Inference Roofline:** Unfused 2-bit unpacking in PyTorch reads/writes `~2.5 GB/token` instead of `~260 MiB`, capping RTX 3060 decode speed at `~16–19 tok/s`. True `400+ tok/s` requires a fused CUDA/C++ decode kernel (e.g., `llama.cpp` integration).
5. **Undertrained 1B Base Model & Missing Downstream Evals:** The 1B checkpoint has only seen `~1B` tokens (`~5%` Chinchilla) and lacks a fixed held-out validation set or standard benchmarks (HellaSwag/ARC/MMLU). World knowledge and math are currently weak.
6. **Scale-Horizon Caveat for `int4`/`fp8`:** `6.03 B/Param` (`BF16+SR+INT8+mSR`) and `2.03–2.05 B/Param` (`FP8/Block-INT8+SR+INT4`) are verified over `2,000–2,500` steps (`4–5.1M` tokens) on the 40M proxy with full cosine decay, but have not yet been stress-tested over multi-billion-token runs at `1B–5B` scale.
7. **Packed 2-Bit Training Mainloop & Grouped Low-Rank GEMMs at `BS=32`:** At `BS=32 × T=768` (`M = 24,576`), weights are only `0.2%–5.2%` of linear HBM traffic (`AI = 349–2,411 FLOP/B` vs. A100 INT8 ridge `306 FLOP/B`). Unpacking 2-bit ternary weights inside the Tensor Core mainloop added `+2.9%` to `+7.9%` compute-bound slowdown on Ampere (`sm_86`), and concatenating sibling Low-Rank weights slowed INT8 GEMMs (`0.41–0.44×`) since individual `M = 24,576` projections already saturate all 108 A100 SMs. Packed 2-bit therefore remains reserved for memory-bound decode inference (`scripts/export_packed.py`).
8. **Knowledge-Density Lab Failures & Trade-Offs (`exp/knowledge-density-lab`):** Full unfiltered post-mortems and raw JSONs are published on the branch. Notable failures: raw-NLL surprise weighting (`c3_surprise_loss`, `+0.0225` Val regression / `0.905×` TVM due to starving lower-entropy structured facts), `d2_recurrent_mhc` under AdamW (`+0.0155` FineWeb-Edu Val regression despite `#1` Fact Recall), `d1_bottleneck_routing` (`alpha=0` bilinear saddle), cold-start `a3_engram_latent_key` (`1.5046` Fact NLL), Round-2 sub-additivity (`~46–50%` retention vs. naive product), a verbatim `fact_exact_span_acc` dip under `e1b` cloze views (`6.40%` vs. `7.32%` baseline despite `+27.5%` stronger counterfactual entity binding), and 40M / `5.12M`-token proxy scope.

---

## Quickstart & Reproducibility

### 1. Setup & Verification
```bash
git clone https://github.com/Leranias/LMM-Experiment.git
cd LMM-Experiment
pip install -e ".[dev,eval]"

# Run full unit-test suite (200+ tests, incl. CUDA kernel, SR, FP8, LOMO, v3 Hyperloop & Base-3/MTP checks)
pytest -v
```

### 2. Run 1B v2 Training (Streaming FineWeb-Edu, `save_total_limit <= 2`)
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/train.py --config configs/p4_1b_v2_maxspeed.yaml --resume
```

### 3. Export Lossless Base-3 / 2-Bit Model, Evaluate Benchmarks & Run Local Inference
```bash
# Lossless Base-3 (1.60 b/w) + INT8-g64 Embed + INT4 Engram + opt-in MTP-2 speculative head
python scripts/export_packed.py --checkpoint path/to/checkpoint.pt --config configs/p4_1b_v2_maxspeed.yaml \
  --linear-pack-mode base3 --embed-dtype int8_g64 --engram-dtype int4 --include-mtp \
  --output model_base3_sweetspot.safetensors

# Reproducible downstream benchmarks (WikiText-2 PPL, HellaSwag, ARC-Easy, PIQA, WinoGrande)
python scripts/eval_benchmarks.py --checkpoint model_base3_sweetspot.safetensors \
  --tasks wikitext2,hellaswag,arc_easy,piqa,winogrande --output runs/evals/model_eval.json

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

## Detailed Reports
* [`docs/BENCHMARK_SPEED_V2.md`](docs/BENCHMARK_SPEED_V2.md) — Full profiling breakdown, kernel benchmarks, and RunPod cost projections (`$11.77–$13.79 / 1B Loss-Tokens` on RTX 5090).
* [`docs/RESEARCH_ULTRA_LOW_VRAM.md`](https://github.com/Leranias/LMM-Experiment/blob/exp/ultra-low-vram-8b/docs/RESEARCH_ULTRA_LOW_VRAM.md) — Experiments 1, 2, 3 and 4.19B/5.26B memory ceilings on RTX 3060 12 GB (on branch `exp/ultra-low-vram-8b`).
* [`docs/RESEARCH_KNOWLEDGE_DENSITY.md`](https://github.com/Leranias/LMM-Experiment/blob/exp/knowledge-density-lab/docs/RESEARCH_KNOWLEDGE_DENSITY.md) — Full 20-run Round-1 + 2,500-step Round-2 Knowledge-Density & Token-Value Multiplier report, unfiltered failure post-mortems, `3×–10×` blueprint, and raw JSON logs in [`runs/knowledge_lab/`](https://github.com/Leranias/LMM-Experiment/tree/exp/knowledge-density-lab/runs/knowledge_lab) & [`runs/knowledge_lab_r2/`](https://github.com/Leranias/LMM-Experiment/tree/exp/knowledge-density-lab/runs/knowledge_lab_r2) (on branch `exp/knowledge-density-lab`).

---

## License & Third-Party Notices
* **Repository Code:** Licensed under the [Apache License 2.0](LICENSE) (provided `"AS IS"`, without warranty or liability).
* **External Datasets & Tokenizers:** This repository does **not** redistribute third-party datasets or pretrained weights. Training scripts stream data and load tokenizers directly from Hugging Face under their respective licenses (e.g., `Qwen/Qwen2.5-0.5B` tokenizer: Apache-2.0; `HuggingFaceFW/fineweb-edu`: ODC-By 1.0; `HuggingFaceTB/smoltalk2`: Apache-2.0). Users are responsible for complying with the licenses of any external datasets or models they choose to use.

