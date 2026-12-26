# LMM_Experiment — Public Research & Engineering Roadmap

**Mission:** Build an open, strictly reproducible, Apache-2.0 language model architecture and low-precision training stack (**LMM = Low-Memory Model**) that maximizes reasoning and factual knowledge density per megabyte of VRAM—enabling both **single-GPU low-precision pretraining** (`2.03–5.4 B/Param`) and **sub-1-GB local inference** on everyday consumer hardware (`4–12 GB VRAM`).

> All claims in this repository are verified by runnable scripts, automated `pytest` suites, and raw hardware telemetry—including honest negative results and failed ablations.

---

## Phase Overview

| Phase | Status | Core Deliverable & Verified Outcome |
| :--- | :--- | :--- |
| **1. Foundations (`M1–M4`)** | ✅ Complete | Sub-1-bit `BitLinear` / `LowRankBitLinear`, deterministic multi-head `EngramTable` (`>61%` compression gap recovery), and `Mamba → MLA` pivot (`90.62%` KV-cache compression, single contiguous `torch.compile` graph). |
| **2. Low-Precision Training (`P1–P4`)** | ✅ Complete | Lossless `BF16` master weights with exact bitwise IEEE-754 Stochastic Rounding + block-wise `INT8`/`INT4` optimizer states (`16.0 → 5.03 B/Param`), custom ABI-free CUDA-C kernels (`16.6×` optimizer speedup), native FP8 Ada/Hopper/Blackwell training (`torch._scaled_mm`), Pure-GPU `FP8 E4M3 + SR + INT4` (`2.03 B/Param`, 2,500-step cosine-decay gate passed), Pure-GPU LOMO, and sparse CPU-offloaded Engram. |
| **3. Knowledge-Density Lab (`R1–R4` + `Phase 0`)** | ✅ Complete | 59 controlled RTX 3060 experiments on `exp/knowledge-density-lab`: `NorMuonInt8SR`, `HadamardInt4STEEngram` (`51.5B` virtual slots), `Hyperloop + Adaptive MoD` (28 virtual / 18 eff. layers, strictly causal), `Sparse MTP-2 (50%)`, lossless `Base-3 (1.60 b/w) + INT8-g64 + INT4` inference sweet spot (`395 MiB` for 1B), and **Phase-0 Discovery #14**: Full-Rank `1.58-Bit BitLinear` strictly outperforms `LowRankBitLinear` at identical bytes (`Val 6.2596 / 2.323× TVM`, `+37.1%` faster). |
| **4. Clean-Room `v3` Core & `v2-1B` Baseline** | ✅ Complete | Clean-room opt-in `v3` modules (`HybridMLATransformer`, `HyperloopMLAStack`, `HadamardInt4STEEngram`, `SparseMTP2`, `Base-3` + `--speculative-mtp` export/decode), shard-level HF `IterableDataset.state_dict()` streaming resume, `pyproject.toml`, `scripts/eval_benchmarks.py`, and first downstream baseline on `v2-1B` (`step_00127000`, `~3.3B` tokens). |
| **5. `v3-1B` Pretraining & Open Benchmark Release** | 🔄 In Progress | Pretraining flagship `configs/v3_1b_fullrank_hyperloop.yaml` (`923M` real params, `~355 MiB` packed, `5.39 B/Param` static VRAM) on 60% FineWeb-Edu + 40% Cosmopedia-v2 (`5B–10B+` tokens), followed by apples-to-apples `--compare-baseline` evals and an open Hugging Face checkpoint + Model Card. |
| **6. Native Decode Kernel & Speculative Inference** | 📋 Planned | Fused C++/CUDA/CPU `Base-3` / `T-MAC LUT` GEMV decode kernel (`llama.cpp` / standalone runtime bridge) paired with lossless `--speculative-mtp` self-speculative decoding to lift local RTX 3060 decode from unfused PyTorch (`~19 tok/s`) toward true memory-bandwidth speed (`200–400+ tok/s`). |
| **7. Persistent Vector Session Memory (`Round 5`)** | 📋 Planned | Controlled ablations comparing Sparse Session-Slot Memory vs. Fast-Weights/Titans-style Neural Memory (+ Pinned Rules) as a persistent `16–32 MB` `.mem` working scratchpad for zero-context-rot multi-turn reasoning and long-horizon agentic tasks. |
| **8. `v3-3B` Scaling & Compute Grant Track** | 📋 Planned | Scaling the verified `v3` Full-Rank `1.58-Bit + Hyperloop + Hadamard-INT4` recipe to `~3B` real parameters (`~1.1 GiB` packed) over `30B+` tokens, contingent on open-source research funding / compute grants (e.g., NLnet NGI Zero, Prototype Fund, Hugging Face / Cloud Research Grants). |

---

## Immediate Milestone Acceptance Criteria (`Phase 5: v3-1B`)

Before declaring `v3-1B` complete and publishing weights on Hugging Face Hub, the release must meet all five verifiable criteria:

1. **Controlled Iso-Byte Comparison (`v3-1B` vs. `v2-1B`):** Evaluate `v3-1B` at the same `~3.3B`-token checkpoint milestone (and at final `5B–10B+` tokens) using the exact same `scripts/eval_benchmarks.py` harness on `WikiText-2`, `HellaSwag`, `ARC-Easy`, `ARC-Challenge`, `PIQA`, and `WinoGrande`.
2. **External Open-Model Baselines:** Run `scripts/eval_benchmarks.py --compare-baseline` against standard open models (`Qwen2.5-0.5B`, `SmolLM2-360M`, `Pythia-410M`/`1B`) under identical prompt formatting, tokenization rules, and sample counts (`n >= 1000` / full validation splits).
3. **Lossless Packed Export Audit:** Verify `Base-3 + INT8-g64 Embed + INT4 Engram + MTP-2` packed file size (`~355–395 MiB`), zero-drift perplexity (`<= +0.5%` PPL vs. BF16 checkpoint), and bit-exact greedy parity under `--speculative-mtp`.
4. **SFT & Practical Usability Check:** Run lightweight instruction tuning (`scripts/sft.py`) and publish reproducible interactive prompt samples alongside honest failure cases (math, rare facts, long-context limits).
5. **Full Artifact Release:** Publish weights, training curves (CSV/JSON), config YAML, and Model Card under permissive open licensing.

---

## Open-Science & Reproducibility Commitments

- **No black-box claims:** Every headline metric in `README.md` maps to a runnable config in `configs/` and a test or benchmark script in `scripts/` / `tests/`.
- **Negative results stay published:** Failed ideas (e.g., FP8 without SR, Liger-CE chunk collapse, raw-NLL surprise weighting, `INT4` embedding lobotomy cliff, packed 2-bit compute-bound training slowdowns) remain permanently documented so other researchers do not repeat dead ends.
- **Zero-leak public hygiene:** No bundled credentials, personal paths, or proprietary datasets; all datasets stream directly from public Hugging Face repositories under their original licenses.
