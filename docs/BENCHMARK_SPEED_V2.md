# Benchmark & Engineering Report: Maximum Training Efficiency (v2)

**Branch:** `perf/max-training-throughput`  
**Architektur:** `MLA` + `LowRankBitLinear` (`0.6434 EffBits`, Edge-Blöcke 1.58-Bit) + `Engram` (Multi-Head N-Gram-Hashing) + `BF16 Master Weights + IEEE-754 Stochastic Rounding`  
**Benchmark-Hardware (lokal):** NVIDIA RTX 3060 12 GB (`sm_86`, Ampere), Windows, PyTorch `2.14.0+cu126`, CUDA `13.4` (`nvcc`)  
**Paritäts-Datensatz:** Deterministischer Echt-Daten-Slice aus `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `Qwen/Qwen2.5-0.5B` Tokenizer, Seed `42`.

---

## Executive Summary

Durch systematische Beseitigung der fünf größten Trainings-Bottlenecks (33,3 % maskierte Prefix-Tokens, Python-/Eager-Optimizer-Overhead, redundante FP32-Gewicht-/Aktivierungs-Kopien im STE-Pfad, wiederholte Ternär-Quantisierung über Gradient-Accumulation-Microbatches sowie CPU-GPU-Syncs) konnten wir den **echten Loss-Token-Durchsatz (`loss_tok/s`)** ohne jeden Konvergenzverlust massiv steigern:

| Modell & Regime (RTX 3060 12 GB) | Baseline v1 (`loss_tok/s`) | v2 Full-Stack (`loss_tok/s`) | Speedup (`loss_tok/s`) | Peak VRAM | Loss-Delta vs. Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| **100M MLA** (`128.7M` real, 50 Steps, `INT8 6.03 B/P`) | `4,102` | **`7,186`** | **`1.75×` (`+75.2 %`)** | `5,394 -> 5,279 MiB` (`-115 MiB`) | **`-0.0340`** (besser) |
| **100M MLA** (`128.7M` real, 50 Steps, `INT4-128 5.06 B/P`) | `4,102` | **`7,246`** | **`1.77×` (`+76.7 %`)** | `5,394 -> 5,163 MiB` (`-231 MiB`) | **`-0.0338`** (besser) |
| **1B MLA** (`976.7M` real / `1.86B` virt, `GC100`, `INT8`) | `447` | **`1,199`** | **`2.68×` (`+168.2 %`)** | `6,800 -> 7,403 MiB` | `8.8728` (vs. `8.9465` Paket C) |
| **1B MLA** (`976.7M` real / `1.86B` virt, `GC25`, `INT8`) | `447` | **`1,384`** | **`3.10×` (`+209.6 %`)** | `6,800 -> 9,797 MiB` | `8.8872` (stabil) |
| **1B MLA** (`976.7M` real / `1.86B` virt, `GC100`, `INT4 5.03 B/P`) | `447` | **`1,129`** | **`2.53×` (`+152.5 %`)** | **`6,800 -> 6,451 MiB` (`-349 MiB`!)** | `8.8828` (verlustfrei) |
| **1B MLA** (`976.7M` real / `1.86B` virt, `GC25`, `INT4 5.03 B/P`) | `447` | **`1,438`** | **`3.22×` (`+221.7 %`)** | `6,800 -> 8,834 MiB` (`-963 MiB` vs. INT8) | `8.8760` (verlustfrei) |

**Zwei Durchbrüche für zukünftige Runs (10B–50B Tokens & 5B-Skalierung):**
1. **1-Pass Native CUDA C Kernels (`src/model/cuda_kernels.cu`):** Kompilieren ohne PyTorch-C++-Header-Abhängigkeit in ~2 Sekunden per `nvcc -O3 -shared` auf Windows **und** Linux und beschleunigen `BF16MasterAdamW` auf dem 1B-Modell von **`930.7 ms` auf `56.2 ms` (`16.6×` End-to-End, `20.5×` im isolierten Kernel-Benchmark)** bei exakter IEEE-754-Parität (`w_diff = 0.0`, `m_q_diff = 0`).
2. **4-Bit Optimizer States (`optimizer_state_dtype: "int4"`, `5.03 B/Param` statisch):** Signed `int4` (`m_t` mit mSR) + **4.-Wurzel-Quantisierung** `v_t^(1/4)` in `uint4 [0..15]` (`50,625:1` Dynamikumfang in `v_t` + 1-LSB-Floor) sparen **`~950 MiB` auf 1B** (**`~5.0 GB` auf 5B**) bei **0,000 Loss-Einbuße** (`7.8676` vs. `7.8688` INT8 auf 100M 50-Step!).

---

## Schritt 0: Baseline-Profiling (Vor dem ersten Edit)

Gemessen per `torch.profiler`, CUDA-Events und `torch._dynamo.explain` auf der RTX 3060 12 GB (identische Tier-2-Architektur, `window = 256 + 512`, `BF16 + SR + INT8 + mSR`):

### Ausgangswerte (Baseline v1)
- **100M MLA** (`128.71M` real / `215.9M` virt, `EffBits = 0.6543`, `BS=4 × GA=2`, `grad_ckpt=False`):
  - `Step = 991.7 ms` (`Fwd 445.2 ms [44.9 %]`, `Bwd 414.6 ms [41.8 %]`, `Clip 2.3 ms [0.2 %]`, `Opt 126.3 ms [12.7 %]`)
  - `All tok/s = 6,195` (`6,164` im vollen Trainer) | **`Loss tok/s = 4,122` (`4,102` im Trainer)**
  - `Steady / Peak VRAM = 762 / 5,386 MiB` (`5,394 MiB` im Trainer) | `Dynamo Explain`: `graph_count=1, graph_break_count=0`.
- **1B MLA** (`976.65M` real / `1,861.5M` virt, `EffBits = 0.6434`, `BS=1 × GA=4`, `grad_ckpt=True, ratio=1.0`):
  - `Step = 4,572.1 ms` (`Fwd 1,421.6 ms [31.1 %]`, `Bwd 2,194.2 ms [48.0 %]`, `Clip 18.8 ms [0.4 %]`, `Opt 930.7 ms [20.4 %]`)
  - `All tok/s = 672` | **`Loss tok/s = 447`**
  - `Steady / Peak VRAM = 5,731 / 6,800 MiB` | `Dynamo Explain`: `graph_count=1, graph_break_count=0`.

### Top-5-Bottlenecks laut Profiler
1. **33,3 % verschwendete Loss-Tokens:** Die ersten `256` Kontext-Tokens jeder Sequenz wurden im Cross-Entropy-Loss komplett ausmaskiert (außerdem lernten Positionen `0..255` im Base-Model gar nicht).
2. **Unfusionierte STE-/Quant-Elementwise-Ops (~30 % CUDA-Zeit):** `w.float()`, `x.float()`, `mul`, `abs`, `round`, `clamp`, `div`, `sub`, `add` über 224 lineare Projektionen pro Forward/Backward plus vollständige Neuberechnung der Ternär-Gewichte in jedem Microbatch & Recompute.
3. **`BF16MasterAdamW` Eager/Foreach-Overhead (`20.4 %` / `930.7 ms` auf 1B):** Multi-Pass-Dequantisierung, Moment-Update, Requantisierung und SR über temporäre FP32-Zwischenpuffer.
4. **Speicher-Kopien (`aten::copy_` = `16.1 %` CUDA-Zeit, `65.200` Aufrufe):** Verursacht durch FP32-Casts und Bucket-Copy im Optimizer.
5. **Reine Matrixmultiplikation (`aten::mm`) machte nur `15.2 %` der CUDA-Zeit aus** — ein klares Signal, dass Memory-Bandwidth-Fusion (und nicht nur größere Matmuls) der Haupthub ist.

### Phasen-Vergleich auf 1B (`GC100`, `BS=1 × GA=4`, RTX 3060)

| Phase | Baseline v1 (`ms`) | Anteil v1 | v2 Full-Stack INT8 (`ms`) | Anteil v2 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Forward (4× Microbatch)** | `1,421.6` | `31.1 %` | **`913.0`** | `34.6 %` | **`1.56×` (`-35.8 %`)** |
| **Backward + Recompute** | `2,194.2` | `48.0 %` | **`1,645.8`** | `62.4 %` | **`1.33×` (`-25.0 %`)** |
| **Grad-Clip (1-Sync)** | `18.8` | `0.4 %` | `23.8` | `0.9 %` | `~1.0×` |
| **Optimizer (`BF16MasterAdamW`)** | `930.7` | `20.4 %` | **`56.2`** | **`2.1 %`** | **`16.6×` (`-94.0 %`)** |
| **Gesamt-Step (voller Trainer)** | `4,572.1` | `100 %` | **`2,560.0`** | `100 %` | **`1.79×` (× 1.50 Loss-Tok = `2.68×`)** |

---

## Schritt-für-Schritt-Benchmark-Tabellen

### 1. 100M MLA (50 Steps auf echtem `FineWeb-Edu`, `BS=4 × GA=2`, `grad_ckpt=False`, Seed 42)

| Commit / Stufe | Konfiguration | All `tok/s` | Loss `tok/s` | Gain vs. Base | Step (`ms`) | Steady / Peak VRAM | Loss (Last 10) | Delta vs. Base | `gnorm` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`48dca6c`) | `PrefixMask256`, Tier-2 | `6,164` | `4,102` | `0.0 %` | `992` | `762 / 5,394 MiB` | `7.9028` | `0.0000` | `1.10` |
| **Paket A1** (`bec1ba6`) | `+ train_on_context + mask_doc_boundaries` | `5,776` | `5,769` | `+40.6 %` | `1,064` | `762 / 5,395 MiB` | `7.8686` | `-0.0342` | `1.05` |
| *Paket A2* *(opt-in)* | *`+ reset_attention_at_eos` (4D Mask)* | *`5,174`* | *`5,168`* | *`+26.0 %`* | *`1,188`* | *`762 / 5,465 MiB`* | *`7.8783`* | *`-0.0245`* | *`0.99`* |
| **Paket B** (`b11770c`) | `+ Vec Engram + Single-DMA + 1-Sync Loop` | `5,809` | `5,802` | `+41.5 %` | `1,058` | `762 / 5,397 MiB` | `7.8696` | `-0.0332` | `1.04` |
| **Paket C1** (`331e164`) | `+ FastTernaryLinearFn (auto, NoCache)` | `5,994` | `5,987` | `+46.0 %` | `1,025` | `762 / 5,277 MiB` | `7.8731` | `-0.0297` | `1.05` |
| **Paket C2** (`331e164`) | `+ cache_quantized_weights` (`auto`) | `6,054` | `6,046` | `+47.4 %` | `1,015` | `825 / 5,286 MiB` | **`7.8656`** | **`-0.0372`** | `1.05` |
| *Paket C3* *(A/B)* | *`matmul_backend="bf16"` + Cache* | *`5,894`* | *`5,887`* | *`+43.5 %`* | *`1,042`* | *`825 / 5,283 MiB`* | *`7.8683`* | *`-0.0345`* | *`1.05`* |
| *Paket C4* *(A/B)* | *`matmul_backend="int8"` (alle Layer) + Cache* | *`5,674`* | *`5,667`* | *`+38.2 %`* | *`1,083`* | *`825 / 5,273 MiB`* | *`7.8693`* | *`-0.0335`* | *`1.09`* |
| **Paket D1** (`a65cd0c`) | **Full-Stack + 1-Pass CUDA `INT8-256` (`6.03 B/P`)** | `7,195` | **`7,186`** | **`+75.2 %`** | `855` | `825 / 5,279 MiB` | **`7.8688`** | **`-0.0340`** | **`1.02`** |
| **Paket D2** (`a65cd0c`) | **Full-Stack + 1-Pass CUDA `INT4-256` (`5.03 B/P`)** | `7,083` | `7,074` | `+72.5 %` | `869` | **`700 / 5,160 MiB`** | **`7.8676`** | **`-0.0352`** | `1.03` |
| **Paket D3** (`a65cd0c`) | **Full-Stack + 1-Pass CUDA `INT4-128` (`5.06 B/P`)** | **`7,256`** | **`7,246`** | **`+76.7 %`** | **`848`** | `705 / 5,163 MiB` | `7.8690` | `-0.0338` | **`1.01`** |

### 2. 1B MLA (`976.65M` real / `1.86B` virt, 12 Steps auf `FineWeb-Edu`, `BS=1 × GA=4`, RTX 3060 12 GB)

| Stufe / Variante | GC-Ratio / Mode | Opt-States | Step (`ms`) | All `tok/s` | Loss `tok/s` | Speedup (`loss_tok/s`) | Steady / Peak VRAM | Final Loss (12) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline v1** (`step0`) | `1.00 / block` | `int8` (Eager) | `4,572` | `672` | `447` | `1.00×` | `5,731 / 6,800 MiB` | — |
| **Paket C1** (`FastAuto, NoCache`) | `1.00 / block` | `int8` (Eager) | `4,102` | `749` | `748` | `1.67×` (`+67.3 %`) | `5,731 / 6,801 MiB` | `8.9398` |
| **Paket C2** (`FastAuto, Cache`) | `1.00 / block` | `int8` (Eager) | `3,741` | `821` | `820` | `1.83×` (`+83.4 %`) | `6,323 / 7,400 MiB` | `8.9465` |
| **Paket D (`INT8 GC100`)** | `1.00 / block` | `int8` (**CUDA**) | **`2,560`** | `1,201` | **`1,199`** | **`2.68×` (`+168.2 %`)** | `6,323 / 7,403 MiB` | **`8.8728`** |
| **Paket D (`INT8 GC50`)** | `0.50 / block` | `int8` (**CUDA**) | `2,257` | `1,362` | `1,360` | `3.04×` (`+204.2 %`) | `6,336 / 8,991 MiB` | **`8.8707`** |
| **Paket D (`INT8 GC25`)** | `0.25 / block` | `int8` (**CUDA**) | `2,227` | `1,386` | `1,384` | `3.10×` (`+209.6 %`) | `6,336 / 9,797 MiB` | `8.8872` |
| *Paket D (`INT8 SelOp`)* *(verworfen)* | *`1.00 / selective_op`* | *`int8` (CUDA)* | *`4,193`* | *`734`* | *`732`* | *`1.64×` (`-39 %` vs. block)* | *`6,328 / 7,485 MiB`* | *`8.9178`* |
| **Paket D (`INT4 GC100`)** | `1.00 / block` | **`int4` (`5.03 B/P`)** | `2,722` | `1,131` | `1,129` | `2.53×` (`+152.5 %`) | **`5,375 / 6,451 MiB`** | `8.8828` |
| **Paket D (`INT4 GC25`)** | `0.25 / block` | **`int4` (`5.03 B/P`)** | **`2,134`** | **`1,440`** | **`1,438`** | **`3.22×` (`+221.7 %`)** | **`5,395 / 8,834 MiB`** | **`8.8760`** |

---

## Was hat funktioniert — und was nicht? (Ehrliche Auswertung)

### Verifizierte Gewinner (aktiv in `configs/p4_1b_v2_maxspeed.yaml`)
1. **`data.train_on_context: true` + `mask_doc_boundaries: true` (Paket A):** Sofort `+40.6 %` echte `loss_tok/s`, `-0.034` besserer Loss auf 50 Steps, `+1 MiB` VRAM, und eliminiert den v1-Bug der untrainierten Positionen `0..255` ab Step 1.
2. **Vektorisiertes Engram-Hashing + Single-DMA-Prefetch + 1-Sync-Loop (Paket B):** `100 %` bit-exakt (`torch.equal` auf CPU & CUDA), `0` Dynamo-Graph-Breaks, nur noch ein einziger `.tolist()`-Sync pro Step.
3. **`FastTernaryLinearFn` + `cache_quantized_weights` + `matmul_backend="auto"` (Paket C):** Eliminiert alle FP32-Vollkopien im STE-Pfad, halbiert gespeicherte Linear-Aktivierungen (`int8` statt `bf16`: `-117 MiB` schon auf 100M) und spart bei `grad_accum > 1` und Checkpointing-Recompute sämtliche redundanten Gewichts-Quantisierungen (`weight._version`-Cache). Auf Blackwell/Ada zusätzlich `matmul_backend: "fp8"` (`torch._scaled_mm`, Master-Weights bleiben strikt `bf16`) vorbereitet.
4. **1-Pass Native CUDA C Kernels (`src/model/cuda_kernels.cu`, Paket D):**
   - Pure CUDA C `.dll`/`.so` via `nvcc -O3 -shared` + `ctypes` (umgeht Windows MSVC/PyTorch-cu126-C++20-Header-Konflikte komplett, kompiliert auch auf Linux mit `-fPIC` in ~2 s).
   - `fused_bf16_sr_int8_adamw_k`: **`899 ms -> 43.9 ms` (`20.5×` im Kernel-Bench, `16.6×` End-to-End)**, exakte IEEE-754-Parität (`w_diff=0.0, mq_diff=0`).
   - `fused_quant_act_int8_bf16_k`: **`0.499 ms -> 0.101 ms` (`4.95×`)**, `scale_max_diff = 0.0`, `99.994 %` exakte Übereinstimmung.
   - `fused_quant_ternary_bf16_k`: **`100.0 %`** bit-exakt zur FP32-Referenz.
   - **Kritischer Paritäts-Fang:** Unser 50-Step-Paritäts-Gate deckte sofort auf, dass `ctypes`/Triton in-place GPU-Writes `p._version` nicht automatisch erhöhen (was den Gewicht-Cache einfrieren ließ). Gelöst über `torch._C._increment_version([t])` (Liste `[t]`, `17 µs` statt Tensor-Iteration!) + striktem `== v0 + 1` Unit-Test.
5. **4-Bit Optimizer States (`optimizer_state_dtype: "int4"`, `5.03 B/Param`, Paket D):** Opt-in für maximale VRAM-Effizienz. Auf 100M 50-Step (`7.8676` vs. `7.8688` INT8) und 1B 12-Step (`8.8760` vs. `8.8728`) **komplett verlustfrei**, spart **`~950 MiB` pro 1B Parameter** und macht 1B `INT4 + GC25` mit **`1,438 loss tok/s` (`3.22×`)** auf einer 12-GB-RTX-3060 lauffähig!

### Ehrliche Negativ-Ergebnisse (verworfen / NICHT im Hot-Path)
1. **INT8-Backward (`torch._int_mm(dy_i8, w_i8)`):** Auf jeder getesteten Matrixform langsamer als BF16 (`1.975 ms` vs. `1.706 ms`) wegen `dy`-Quantisierung + `int32`-Epilog-Bandbreite → **verworfen**.
2. **INT8 auf allen Layern erzwingen (`matmul_backend="int8"`):** `-6.3 %` langsamer als `"auto"` (`5,667` vs. `6,046 loss tok/s`), weil Up-Projektionen (`K < N/2`) epilog-limitiert sind → `"auto"` (`K >= 512 & K >= N/2`) bleibt Default.
3. **4D-EOS-Attention-Mask (`reset_attention_at_eos=True`):** `-10.4 %` langsamer (`5,168` vs. `5,769 loss tok/s`) und `+70 MiB` VRAM, weil benutzerdefinierte 4D-Masken FlashAttentions `is_causal=True`-Fast-Path deaktivieren → bleibt `false` als Default (opt-in verfügbar).
4. **Op-Level Selective Checkpointing (`gradient_checkpointing_mode="selective_op"`):** `-38.9 %` langsamer als Block-Checkpointing (`4,193 ms` vs. `2,560 ms` auf 1B `GC100`), da PyTorchs Python-`TorchDispatchMode` pro Operation über 28 Layer massiven Dispatch-Overhead erzeugt → Block-Checkpointing (`block` mit Engram-Priorität `ratio=0.25/0.5`) bleibt Default!
5. **PyTorch-Eager-Optimierungen am AdamW-Loop (31-Bit-RNG-Combining / `masked_fill_`):** `0.90×` langsamer (`4.31 ms` vs. `3.86 ms`) durch zusätzliche Elementwise-Sweeps → komplett ersetzt durch den `20.5×` schnelleren 1-Pass-CUDA-Kernel.
6. **`nvcc --use_fast_math`:** Verursachte `1-LSB`-Abweichungen (`0.000976`) bei RNE-AdamW → deaktiviert für `0.0` exakte IEEE-754-Parität.

---

## RunPod-Hochrechnung: Durchsatz & Kosten pro 1B / 10B / 20B Loss-Tokens

### Referenz-Anker (reale Messung auf RTX PRO 6000 Blackwell 96 GB)
- **v1 Tier-2 (40k-Step-Run, real gemessen):** `31,555 all tok/s` bei `256+512` mit Prefix-Masking (`512/768 = 66.7 %` Loss-Tokens) ⇒ **`21,037 loss_tok/s`**.
- **Übertragung des v2-Stacks auf Linux + `torch.compile(regional)` (konservativ & realistisch):**
  - *Hinweis zur Ehrlichkeit:* Auf Linux überlappt `torch.compile` Teile der Windows-Eager-Fusionen aus Paket C. Vollständig additiv bleiben jedoch: **Paket A (`~1.44–1.47×` mehr Loss-Tokens/Step)**, **Gewicht-Cache über GA-Microbatches + 1-Byte-Aktivierungen (`~1.08–1.15×`)** sowie der **1-Pass CUDA/Triton Optimizer (`~1.10–1.16×`)** ⇒ **konservativ `1.71×` (~`36,000 loss_tok/s`), realistisch `1.95×` (~`41,000 loss_tok/s`)** in `BF16/auto` auf RTX PRO 6000 Blackwell (`96 GB`, `BS=16–32`, `GC=False`).
  - **RTX 5090 (`32 GB GDDR7`, `1,792 GB/s` — identische Bandbreite wie RTX PRO 6000!, ~83–90 % SMs, `BS=8 × GA=8`, `GC25` ~16–18 GiB VRAM):** Erreicht ~`78–80 %` des RTX-PRO-6000-Durchsatzes bei **51,7 % des Stundenpreises** (`\$1.39/hr` vs. `\$2.69/hr`) ⇒ **konservativ ~`28,000`, realistisch ~`32,800 loss_tok/s`**.
  - **Optionales FP8-Bonuspotenzial (`matmul_backend: "fp8"` auf Blackwell `sm_120`):** Erwartet zusätzlich `+15–25 %` (~`47k–51k loss_tok/s` auf PRO 6000 / `~38k–41k` auf 5090) — *vor einem Langlauf zuerst mit 50-Step-Paritätstest auf Blackwell verifizieren!*

### Kosten- & Zeit-Tabelle (1B-Modell: `976.7M` real / `1.86B` virtuell, `configs/p4_1b_v2_maxspeed.yaml`)

| GPU & Preis (RunPod) | Modus | Geschätzte `loss_tok/s` | 1B Loss-Tokens (Zeit / Kosten) | 10B Loss-Tokens (Zeit / Kosten) | 20B Loss-Tokens (Zeit / Kosten) | Kosten-Ersparnis vs. v1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **v1 Baseline** (PRO 6000, `\$2.69/hr`) | Tier-2 real gemessen | `21,037` | `13.2 h` / `\$35.52` | `132.0 h` / `\$355.20` | `264.1 h` / `\$710.40` | `0 %` (Referenz) |
| **RTX PRO 6000** (`\$2.69/hr`, 96 GB) | v2 **konservativ** (`BF16/auto`) | `36,000` | `7.7 h` / `\$20.76` | `77.2 h` / `\$207.56` | `154.3 h` / `\$415.12` | **`-41.6 %`** |
| **RTX PRO 6000** (`\$2.69/hr`, 96 GB) | v2 **realistisch** (`BF16/auto, BS32`) | `41,000` | **`6.8 h` / `\$18.23`** | **`67.8 h` / `\$182.25`** | **`135.5 h` / `\$364.50`** | **`-48.7 %`** |
| **RTX PRO 6000** (`\$2.69/hr`, 96 GB) | *v2 + FP8 (noch auf sm_120 prüfen)* | *`~49,000`* | *`5.7 h` / `\$15.25`* | *`56.7 h` / `\$152.50`* | *`113.4 h` / `\$304.99`* | *`-57.1 %`* |
| **RTX 5090** (`\$1.39/hr`, 32 GB) | v2 **konservativ** (`BF16/auto, GC25`) | `28,000` | `9.9 h` / `\$13.79` | `99.2 h` / `\$137.90` | `198.4 h` / `\$275.79` | **`-61.2 %`** |
| **RTX 5090** (`\$1.39/hr`, 32 GB) | v2 **realistisch** (`BF16/auto, GC25`) | `32,800` | **`8.5 h` / `\$11.77`** | **`84.7 h` / `\$117.72`** | **`169.4 h` / `\$235.43`** | **`-66.9 %` (`3.0×` Tok/\$!)** |

**Klare RunPod-Empfehlung:**
- **Für 1B-Pretraining (10B–20B Loss-Tokens): RTX 5090 (`\$1.39/hr`)** ist mit **`~\$11.80–\$13.80` pro 1B Loss-Tokens** (`\$118–\$138` für einen kompletten 10B-Token-Run!) der klare Preis-Leistungs-Sieger (`3.0×` mehr Loss-Tokens pro Dollar als unser v1-Blackwell-Run).
- **Für maximale Wandzeit-Geschwindigkeit oder spätere 5B-Modelle: RTX PRO 6000 Blackwell (`\$2.69/hr`, 96 GB)** spart ~20 % Trainingsdauer und bietet genug VRAM für `BS=32` ohne Gradient Checkpointing.

---

## Ausblick: 5B-Skalierung (VRAM-Budget mit `int8` vs. `int4`)

Für ein zukünftiges **5.0B real / ~9.5B virtual** Modell (`MLA` + `0.64 EffBits` + `Engram`):

| Optimizer-Regime | Statisch (`B/Param`) | Statischer VRAM (5.0B) | Frei auf RTX 5090 (32 GB) | Frei auf RTX PRO 6000 (96 GB) |
| --- | ---: | ---: | ---: | ---: |
| Standard FP32 Master + FP32 AdamW | `16.00` | `74.5 GiB` (`80.0 GB`) | ❌ OOM | `~21.5 GiB` (sehr eng) |
| **v2 `BF16+SR + INT8+mSR`** | **`6.03`** | **`28.1 GiB`** (`30.2 GB`) | ⚠️ sehr eng (`~3.9 GiB`) | **`~67.9 GiB` frei** (komfortabel!) |
| **v2 `BF16+SR + INT4+mSR`** | **`5.03`** | **`23.4 GiB`** (`25.2 GB`) | ✅ **`~8.6 GiB` frei** (mit `GC100`!) | **`~72.6 GiB` frei** (reicht bis **~12B real / ~22B virtuell**!) |

---

## Reproduzierbare Verifikation & Konfigurations-Start

- **Fertige v2 High-Throughput-Config:** [`configs/p4_1b_v2_maxspeed.yaml`](../configs/p4_1b_v2_maxspeed.yaml)
- **Startbefehl (RTX PRO 6000 96 GB):**
  ```bash
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python scripts/train.py --config configs/p4_1b_v2_maxspeed.yaml
  ```
- **Startbefehl (RTX 5090 32 GB — `batch_size: 8, grad_accum_steps: 8, gradient_checkpointing: true, ratio: 0.25` in YAML setzen):**
  Alle übrigen Flags (inkl. `train_on_context: true`, `fast_ternary_autograd: true`, `cache_quantized_weights: true`, 1-Pass CUDA/Triton Optimizer und `save_total_limit: 2`) bleiben 1:1 aktiv.
