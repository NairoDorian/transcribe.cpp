# Confucius4-R2T2 — Quantization (1.7B & 0.6B)

Companion to [`docs/porting/families/confucius4_r2t2.md`](confucius4_r2t2.md) (porting, architecture, and BF16 parity) and [`docs/tools/quantization-arms.md`](../../tools/quantization-arms.md) (general per-tensor quantization and imatrix methodology). This document records every verified measurement across **Confucius4-R2T2-1.7B** and **Confucius4-R2T2-0.6B**, including the December 2026 audit of earlier September 2026 claims, our 93-clip multilingual speech importance matrix, and controlled head-to-head benchmarks against published community GGUFs (`mradermacher`, `FIT17`, `cstr`/CrispASR) plus Artefact2's quantization scaling rules.

---

## Shipped Models (Accuracy-First Proportionality)

Each model family ships **two** accuracy-first quantized tiers — a **Flagship** tier targeting near-lossless F16/Q8_0 accuracy, and a **Compact** tier (~120 MB smaller) with clean multilingual stability and zero empty/loop failures across all 4,733 FLEURS utterances. Both tiers are provided as:
- **Single-file `audiocpp` GGUFs** (streaming-ready in `transcribe.cpp` and `audio.cpp`, all tokenizer/config sidecars embedded), and
- **Split `llama.cpp` pairs** (`llama.cpp/` subfolder: `LM.gguf` + `mmproj.gguf`, lossless raw-block copies of the exact same quantized tensors for `llama-mtmd-cli` / `llama-server`, offline mode).

> **CUDA-safe token embeddings (December 16, 2026 revision):**
> `thinker.model.embed_tokens.weight` (tied with the output projection) is stored as **`Q5_1`** in all four files. The stock CUDA `GET_ROWS` kernel in `audio.cpp`'s vendored ggml only accepts `F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0` sources, and the first upload used K-quant embeddings (`Q4_K`/`Q2_K`/`Q6_K`) that aborted `audio.cpp` on CUDA (`getrows.cu: unsupported src0 type: q4_K`, reported by the `audio.cpp` maintainer in [PR #1727](https://github.com/0xShug0/audio.cpp/pull/1727)). We re-quantized with a `Q5_1` embedding, which also turned out equal or better on accuracy: with the same imatrix, a `Q5_1` embedding matched `Q8_0` within noise on `eval600` while being smaller, and it beats the previous K-quant embeddings on both 1.7B files.

> **Test Hardware Disclaimer (Speed & RTFx):**
> All throughput and real-time multiplier (**RTFx**) figures in this document were measured on our local test machine (**NVIDIA GeForce RTX 4070 Laptop GPU, 8 GiB VRAM** and **Intel Core i9-13900H CPU**, Windows 11). Real-time multipliers depend directly on your own GPU/CPU hardware, memory bandwidth, thermal headroom, and backend (CUDA / Metal / Vulkan / CPU). Use the **relative speedup vs F16** as a more portable guide across different machines.

### Confucius4-R2T2-1.7B (Original BF16/F16: 4,092.1 MB · Q8_0: 2,477.5 MB)

Published at [**`Nairod785/Confucius4-R2T2-1.7B-GGUF`**](https://huggingface.co/Nairod785/Confucius4-R2T2-1.7B-GGUF):

| Tier | File | Size | vs F16 / Q8_0 | Full 6-Lang FLEURS (N=4,733) | `eval600` (N=600) | Speed vs F16 (RTX 4070 / i9-13900H) | Recipe |
|---|---|---:|---:|---:|---:|---|---|
| **Flagship (Recommended)** | **`r2t2-1.7b-q4_k_m.gguf`** | **1,318.2 MB** | **−67.8% / −46.8%** | **4.37%** (+0.13 pp) | **4.06%** (−0.18 pp) | **+117% CUDA / +32% CPU** | [`r2t2-1.7b-q4_k_m.recipe`](../../../scripts/quant/recipes/r2t2-1.7b-q4_k_m.recipe) |
| **Compact** | **`r2t2-1.7b-q3_k_m.gguf`** | **1,194.4 MB** | **−70.8% / −51.8%** | **4.52%** (+0.28 pp) | **4.41%** (+0.17 pp) | **+141% CUDA / +100% CPU** | [`r2t2-1.7b-q3_k_m.recipe`](../../../scripts/quant/recipes/r2t2-1.7b-q3_k_m.recipe) |
| Reference | `r2t2-1.7b-q8_0.gguf` | 2,477.5 MB | −39.5% / — | 4.27% (+0.03 pp) | 4.11% (−0.13 pp) | — | Standard Q8_0 |
| Reference | `r2t2-1.7b-f16.gguf` | 4,092.1 MB | — | **4.24%** | **4.24%** | Baseline | Lossless GPU ref |
| *Legacy Sept 2026 release* | *`r2t2-q4_k_m.gguf` (no imatrix)* | *1,186.9 MB* | *−71.0% / −52.1%* | *5.24% (+1.00 pp)* | *5.41% (+1.17 pp)* | — | *Superseded* |

**Why `r2t2-1.7b-q4_k_m.gguf` (1,318.2 MB) supersedes September's `r2t2-q4_k_m.gguf` (1,186.9 MB):**
- Our 93-clip multilingual speech imatrix plus a higher-precision tied embedding (`Q5_1` instead of `Q2_K`) and all-`Q6_K` `down_proj` cut full 6-language FLEURS WER by **−0.87 pp** (`5.24% → 4.37%`, including **−2.31 pp on Russian**: `9.10% → 6.79%`), landing within **+0.13 pp of F16** (`4.24%`) at **about half the size of Q8_0**, and loading on CPU and CUDA in `transcribe.cpp`, `audio.cpp` and `llama.cpp`.
- Our compact **`r2t2-1.7b-q3_k_m.gguf`** (**1,194.4 MB**, **4.52%** full 4,733-clip FLEURS, 0 empty / 0 loops) is about the same size as the September file (+7 MB) and **−0.72 pp** more accurate.

### Confucius4-R2T2-0.6B (Original BF16/F16: 1,580.9 MB · Q8_0: 997.4 MB)

Published at [**`Nairod785/Confucius4-R2T2-0.6B-GGUF`**](https://huggingface.co/Nairod785/Confucius4-R2T2-0.6B-GGUF):

| Tier | File | Size | vs F16 / Q8_0 | Full 6-Lang FLEURS (N=4,733) | `eval600` (N=600) | Speed vs F16 (RTX 4070 / i9-13900H) | Recipe |
|---|---|---:|---:|---:|---:|---|---|
| **Flagship (Lossless)** | **`r2t2-0.6b-q6_k.gguf`** | **680.5 MB** | **−57.0% / −31.8%** | **7.10%** (+0.08 pp) | **6.67%** (−0.22 pp) | **+53% CUDA / -8% CPU** | [`r2t2-0.6b-q6_k.recipe`](../../../scripts/quant/recipes/r2t2-0.6b-q6_k.recipe) |
| **Compact Fast** | **`r2t2-0.6b-iq4_xs.gguf`** | **560.8 MB** | **−64.5% / −43.8%** | **7.29%** (+0.27 pp) | **7.16%** (+0.27 pp) | **+66% CUDA / -25% CPU** | [`r2t2-0.6b-iq4_xs.recipe`](../../../scripts/quant/recipes/r2t2-0.6b-iq4_xs.recipe) |
| Reference | `r2t2-0.6b-q8_0.gguf` | 997.4 MB | −36.9% / — | 7.01% (−0.01 pp) | 6.80% (−0.09 pp) | +22% CUDA / +18% CPU | Standard Q8_0 (embed F16) |
| Reference | `r2t2-0.6b-f16.gguf` | 1,580.9 MB | — | **7.02%** | **6.89%** | Baseline | Lossless GPU ref |

> **Cross-Model Scaling Rule (Artefact2 Principle Validated on Speech ASR):**
> If your storage/RAM budget is **≥ 1.2 GB**, **choose `1.7B Q3_K_M` (`1,194.4 MB`, `4.52%` full FLEURS) or `1.7B Q4_K_M` (`1,318.2 MB`, `4.37%`) over `0.6B F16` (`1,580.9 MB`, `7.02%`) or `0.6B Q8_0` (`997.4 MB`, `7.01%`)**. Quantized 1.7B cuts WER by **> 2.4 pp** (~35% fewer errors). **Confucius4-R2T2-0.6B's niche is `< 700 MB`** (`560.8–680.5 MB`), where 1.7B cannot fit without collapsing and 0.6B delivers much higher throughput on constrained hardware.

---

## Provenance & Architecture Census

| Property | Confucius4-R2T2-1.7B | Confucius4-R2T2-0.6B |
|---|---|---|
| Upstream HF repo | `netease-youdao/Confucius4-R2T2` | `netease-youdao/Confucius4-R2T2-0.6B` |
| Pinned commit | `185ce639118ad1362d049ca0d8ed04b6ec5cd6c9` | `2b9b0422c8b76f855f3bc4c4ee3960288d720221` |
| Source safetensors | 4,075.9 MB BF16 (707 tensors) | 1,564.9 MB BF16 (611 tensors, 782.43M params) |
| Audio encoder | 24 layers, `d_model=1024` (div256), `ffn=4096` | 18 layers, **`d_model=896` (`896 % 256 != 0`, div32 only!)**, `ffn=3584` (div256) |
| Causal LM decoder | 28 layers, `hidden=2048`, 16Q/8KV GQA, tied `embed_tokens` (311.2M) | 28 layers, `hidden=1024`, 16Q/8KV GQA, tied `embed_tokens` (155.6M) |
| Linear tensor census | 344 linear+embed + 3 conv2d + 360 norms/biases | 308 linear+embed (92 `ne0=896` div32-only + 216 div256) + 3 conv2d + 300 norms/biases |
| Reference GGUF packaging | `audiocpp_gguf --type orig` (`r2t2-1.7b-bf16.gguf`, 4,092.1 MB) | `audiocpp_gguf --type orig` (`r2t2-0.6b-bf16.gguf`, 1,580.9 MB) |
| Quantizer | Native `transcribe-quantize` (`--base-type keep --override-file ... --imatrix ...`) | Same |

### Architectural Super-Outlier Discovery (Why `down_proj` Breaks Without Calibration)

Activation statistics collected across our 93-clip multilingual calibration set (`scripts/quant/collect_r2t2_imatrix.py`, completely disjoint from all evaluation splits) revealed massive channel outliers concentrated in a handful of `mlp.down_proj` layers on **both** model sizes:

| Model | Highest Outlier Layer | `rms_outlier_ratio` | `peak_abs` | Secondary Outlier Layers |
|---|---|---:|---:|---|
| **1.7B** | **`L2.mlp.down_proj`** | **3,709.0** | **14,976** | `L27.down_proj` (`r=96.4, pk=2224`), `L24–26.down_proj` (`pk=680–856`), `L25–26.qkv` (`pk=596–696`), `L27.gate/up` (`pk=416`), `L2.gate/up` (`r=31.4`), `tower.L23.fc2` (`pk=76`) |
| **0.6B** | **`L2.mlp.down_proj`** | **710.9** | **3,744** | `L27.down_proj` (`pk=1208`), `L26.down_proj` (`pk=924`), `L23–25.down_proj` (`pk=183–186`), `L25–26.qkv` (`pk=440–448`), `L27.gate/up` (`pk=592`), `tower.L14.fc2` (`pk=57`) |

This single physical mechanism explains **both** the September 2026 static failures and our December 2026 breakthroughs:
1. Without an importance matrix, quantizing `L2.mlp.down_proj` (peak `14,976`!) to `Q5_K` or `Q4_K` destroys the residual stream on non-EN/ZH languages, causing German/Russian to switch to English (`18–24%` WER).
2. Protecting **just `L2` at `Q6_K`** (with imatrix on the other 27 `down_proj` layers at `Q4_K`) immediately rescues 1.7B from `18.27% → 4.93%` (`dev256`)! Protecting `L2` + `L24–27` drops it to `4.89–4.90%`, and holding all 28 `down_proj` at `Q6_K` + a `Q5_1` tied embedding + imatrix hits **`4.37%` across all 4,733 FLEURS utterances** (F16: `4.24%`).

---

## Audit of September 2026 Claims (What Held Up vs What Was Corrected)

Every key claim from the September 2026 notes was re-built from lossless `BF16` and re-measured on the 256-utterance 4-language FLEURS dev set (`dev256`: DE/FR/RU/EN, auto-detect):

| September 2026 Claim | December 2026 Verification (`dev256` macro WER) | Verdict |
|---|---|---|
| `down_proj` below `Q6_K` collapses without imatrix (`D5`, `E`, `G`, `q5_k`) | `audit_D5=21.1%`, `audit_E=23.8%`, `audit_G=18.3%`, `q5_k` RU=`42.96%` | **CONFIRMED** (static only — **rescued by imatrix + L2/L24–27 protection**: `audit_G_imx` drops `18.3% → 5.34%`, `down_q4k_L2_24to27_q6k` hits **`4.90%`**!) |
| "`Q3_K` on matmuls (`Dt3`, `P`) is an empty-output cliff" | After adding `Q3_K` to `TRANSCRIBE_QUANT_LINEAR_TYPES`: **`audit_Dt3_noimx = 6.50%`**, **`audit_P_noimx = 6.59%`**, **`audit_P_imx = 5.54%`** (zero empties!) | **REFUTED** — September's "empty output" was 100% loader allowlist rejection, NOT a numerical cliff! |
| "Arm J (`embed=Q3_K`) is worse than Arm M (`embed=Q2_K`)" | `audit_J_noimx = 5.42%` vs `audit_M_noimx = 6.30%` (**J beats M by −0.88 pp!**) | **REFUTED** — September's single-clip `fr5` observation was 1-clip noise; `embed` precision IS monotone (`Q4_K > Q3_K > Q2_K`)! |
| "1.187 GB Arm M is the absolute floor" | `r2t2-1.7b-q3_k_m.gguf` (`1,194.4 MB`, `4.52%` full FLEURS) beats Sept Arm M (`5.24%` full FLEURS) by −0.72 pp at about the same size, with zero empties/loops | **SUPERSEDED**: imatrix + outlier protection + a `Q5_1` tied embedding give far better accuracy at the same footprint. |
| "`transcribe-quantize` cannot build per-tensor arms" | Extended `tools/transcribe-quantize` with `--base-type`, `--fallback-type`, `--override`, `--override-file`, `--imatrix` (TIMX v1), `--threads`, and all 19 GGML quant types. | **RESOLVED** — native `transcribe-quantize` now builds every recipe directly from BF16. |

---

## Authoritative Verification Tables

### 1. Full 6-Language FLEURS (4,733 Utterances, Auto-Detect, Greedy, CUDA)

Every shipped model and reference baseline was evaluated across every utterance of `fleurs-en` (647), `fleurs-de` (862), `fleurs-fr` (676), `fleurs-es` (908), `fleurs-it` (865), and `fleurs-ru` (775) — see [`BENCHMARKS.md`](BENCHMARKS.md) for 95% bootstrap confidence intervals and raw JSON logs:

| Model | Size (MB) | EN (647) | DE (862) | FR (676) | ES (908) | IT (865) | RU (775) | **6-Lang Macro** | **Δ vs F16** | Empty / Loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1.7b` F16 Reference | 4,092.1 | 3.35% | 4.30% | 4.83% | 3.43% | 2.77% | 6.78% | **4.24%** | 0.00 pp | 0 / 0 |
| `1.7b` Q8_0 Reference | 2,477.5 | 3.29% | 4.21% | 4.80% | 3.43% | 2.84% | 7.03% | **4.27%** | +0.03 pp | 0 / 0 |
| **`r2t2-1.7b-q4_k_m.gguf` (Shipped Flagship)** | **1,318.2** | **3.40%** | **4.54%** | **4.98%** | **3.47%** | **3.03%** | **6.79%** | **4.37%** | **+0.13 pp** | **0 / 0** |
| **`r2t2-1.7b-q3_k_m.gguf` (Shipped Compact)** | **1,194.4** | **3.54%** | **4.62%** | **5.20%** | **3.51%** | **3.27%** | **6.99%** | **4.52%** | **+0.28 pp** | **0 / 0** |
| *Legacy Sept 2026 `r2t2-q4_k_m.gguf` (no imatrix)* | *1,186.9* | *3.50%* | *5.57%* | *5.85%* | *3.80%* | *3.62%* | *9.10%* | *5.24%* | *+1.00 pp* | *0 / 0* |
| `0.6b` F16 Reference | 1,580.9 | 4.66% | 7.36% | 8.65% | 5.25% | 5.39% | 10.79% | **7.02%** | 0.00 pp | 0 / 0 |
| `0.6b` Q8_0 Reference | 997.4 | 4.61% | 7.40% | 8.67% | 5.24% | 5.34% | 10.81% | **7.01%** | −0.01 pp | 0 / 0 |
| **`r2t2-0.6b-q6_k.gguf` (Shipped Flagship)** | **680.5** | **4.66%** | **7.47%** | **8.64%** | **5.46%** | **5.36%** | **11.00%** | **7.10%** | **+0.08 pp** | **0 / 0** |
| **`r2t2-0.6b-iq4_xs.gguf` (Shipped Compact)** | **560.8** | **4.40%** | **7.85%** | **8.46%** | **5.37%** | **5.82%** | **11.84%** | **7.29%** | **+0.27 pp** | **0 / 0** |

### 2. External Ecosystem & Competitor Comparison (`mradermacher`, `FIT17`, `cstr`/CrispASR, `Artefact2`)

We inspected the exact GGUF tensor headers of all published community conversions via HTTP Range reads:
- **`mradermacher/Confucius4-R2T2-GGUF` & `0.6B-GGUF`**: Split `llama.cpp` format (`qwen3vl` LM + separate `clip` `mmproj-Q8_0`), static (no imatrix), offline-only in `llama.cpp`. Uses stock `llama-quantize` rules (14/28 `attn_v` & `ffn_down` at `Q6_K`: layers `0,1,2,5,8,11,14,17,20,23–27`, `token_embd=Q6_K`, `conv_out=F16`; on `0.6B IQ4_XS`, only `L0–2 down_proj` are upgraded to `Q5_K`, missing the `L26–27` outlier layers).
- **`FIT17/Confucius4-R2T2-GGUF`**: Split `llama.cpp` (`1,107.4 + 221.0 = 1,328.4 MB`), stock `llama.cpp` LM `Q4_K_M` + quantized `mmproj-Q4_K_M` holding all 24 audio-tower `fc2` (`ffn_down`) and 12/24 audio-tower `v_proj` at `Q6_K`.
- **`cstr/confucius4-r2t2-GGUF` (CrispASR, 2026-12-08)**: Single-file `qwen3asr` (`1,607.2 MB`, static/no imatrix, untied duplicate `output.weight` adding ~165 MB). Holds all 24 audio-tower layers at `Q8_0`, audio bridge (`conv_out`, `proj1`, `proj2`) at `F16`, and all 28 LM `v_proj` + `down_proj` at `Q6_K`.

**What we adopted from community analysis:** Adding `all LM v_proj = Q6_K` (+4–15 MB), `conv_out/proj1/proj2 = F16` (+12–16 MB), and (on 0.6B) `all tower fc2 = Q6_K` (+8–15 MB) on top of our speech imatrix delivered substantial accuracy gains on our compact models (`r2t2-1.7b-q3_k_m.gguf` and `r2t2-0.6b-iq4_xs.gguf`).

**Controlled Same-Engine Head-to-Head Showdown (`eval600`: 100 utterances × 6 FLEURS languages = 600 utterances, auto-detect, CUDA):**
Every competitor recipe was replicated tensor-for-tensor onto our lossless BF16 GGUF (without imatrix, matching their published static builds) so the comparison isolates quantization recipe quality with zero engine or prompt confounders (`reports/quant/v2_verified/eval600_all_merged.json`; our rows re-measured on the CUDA-safe files in `reports/quant/embed_cuda_safe/`):

| Model / Source | Size (MB) | `eval600` 6-Lang Macro | EN | DE | FR | ES | IT | RU | Empty / Loop | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **1.7B — Ours `r2t2-1.7b-q4_k_m.gguf`** | **1,318.2** | **4.06%** | 2.47% | 4.97% | 5.03% | 3.08% | 2.62% | 6.21% | 0 / 0 | **Most accurate, below every community 4-bit build in size** |
| 1.7B — Q8_0 Reference | 2,477.5 | 4.11% | 2.66% | 4.04% | 5.43% | 3.24% | 2.81% | 6.47% | 0 / 0 | 1.9× larger |
| 1.7B — F16 Reference | 4,092.1 | 4.24% | 2.75% | 4.00% | 5.54% | 3.52% | 2.93% | 6.68% | 0 / 0 | 3.1× larger |
| 1.7B — `cstr` (CrispASR 2026-12-08, static) | 1,441.8 *(1,607 HF)* | 4.27% | 3.03% | 4.47% | 5.29% | 2.97% | 2.93% | 6.94% | 0 / 0 | +124–289 MB larger & +0.21 pp worse |
| 1.7B — `mradermacher` `Q4_K_M+mmproj-Q8_0` (static) | 1,466.1 | 4.42% | 3.03% | 4.38% | 5.65% | 3.28% | 2.85% | 7.30% | 0 / 0 | +148 MB larger & +0.36 pp worse |
| **1.7B — Ours `r2t2-1.7b-q3_k_m.gguf`** | **1,194.4** | **4.41%** | 3.08% | 5.31% | 5.65% | 3.52% | 2.85% | 6.06% | 0 / 0 | **Beats `FIT17` (−0.35 pp) at −137 MB smaller** |
| 1.7B — `FIT17` `Q4_K_M+mmproj-Q4_K_M` (static) | 1,331.4 | 4.76% | 3.22% | 4.55% | 5.76% | 3.24% | 3.35% | 8.44% | **0 / 1** | 14/28 `down_proj` misses key RU layers |
| 1.7B — Legacy Sept `r2t2-q4_k_m.gguf` (no imatrix) | 1,186.9 | 5.41% | 3.03% | 5.81% | 7.04% | 3.24% | 4.01% | 9.32% | 0 / 0 | Superseded |
| **0.6B — Ours `r2t2-0.6b-q6_k.gguf`** | **680.5** | **6.67%** | 3.73% | 7.16% | 8.97% | 4.90% | 6.13% | 9.11% | 0 / 0 | **Lossless: beats F16 and `mrad Q5_K_M`** |
| 0.6B — F16 Reference | 1,580.9 | 6.89% | 3.73% | 7.25% | 9.59% | 4.94% | 6.40% | 9.43% | 0 / 0 | 2.3× larger |
| 0.6B — `mradermacher` `Q5_K_M+mmproj-Q8_0` (static) | 662.9 | 6.90% | 4.24% | 7.75% | 8.68% | 4.63% | 6.13% | 9.99% | 0 / 0 | Offline-only split |
| **0.6B — Ours `r2t2-0.6b-iq4_xs.gguf`** | **560.8** | **7.16%** | 3.92% | 7.92% | 8.68% | 5.10% | 6.25% | 11.08% | 0 / 0 | **Beats `mrad Q4_K_M` by −0.64 pp at −54 MB smaller** |
| 0.6B — `mradermacher` `Q4_K_M+mmproj-Q8_0` (static) | 615.2 | 7.80% | 4.90% | 8.17% | 10.32% | 5.22% | 6.21% | 11.96% | 0 / 0 | +54 MB larger & +0.64 pp worse |

### 3. Engine Compatibility & Interleaved Speed

**Live verification of the four shipped files (December 16, 2026):**

| Engine | Backend | Modes | Clips | Result |
|---|---|---|---|---|
| `transcribe.cpp` (`transcribe-cli`) | CUDA (RTX 4070) | offline + native 320 ms streaming | EN/DE/ZH/FR | **32/32 pass**, all weights on `CUDA0` |
| `audio.cpp` (`audiocpp_cli`, PR #1727) | CUDA (RTX 4070) | offline + streaming | EN/DE/ZH/FR | **32/32 pass** (the previous K-quant-embedding files abort here) |
| `audio.cpp` (`audiocpp_cli`) | CPU | offline | EN/DE | **8/8 pass** |
| `llama.cpp` (`llama-mtmd-cli`, `llama.cpp/` pairs) | CUDA (`-ngl 99`) and CPU (`-ngl 0`) | offline | EN/DE/FR/ZH | **16/16 pass** on GPU |

> **Hardware Note:** The RTFx numbers below were measured on our specific test system (**NVIDIA GeForce RTX 4070 Laptop GPU 8 GiB VRAM** and **Intel Core i9-13900H CPU**, Windows 11; interleaved 4 reps, first dropped; CUDA on 64.07 s of multilingual audio, CPU on 45.95 s). Throughput and real-time multipliers depend directly on your GPU/CPU and memory bandwidth; the **vs F16** column is the more portable comparison.

| Model | Size (MB) | CUDA RTFx *(RTX 4070, vs F16)* | CPU RTFx *(i9-13900H, vs F16)* |
|---|---:|---:|---:|
| `1.7b` F16 Reference | 4,092.1 | 19.4× (+0%) | 0.3× (+0%) |
| **`r2t2-1.7b-q4_k_m.gguf`** | 1,318.2 | 42.3× (+117%) | 0.4× (+32%) |
| **`r2t2-1.7b-q3_k_m.gguf`** | 1,194.3 | 47.0× (+141%) | 0.7× (+100%) |
| `0.6b` F16 Reference | 1,580.9 | 43.4× (+0%) | 2.1× (+0%) |
| `0.6b` Q8_0 Reference | 997.4 | 53.1× (+22%) | 2.5× (+18%) |
| **`r2t2-0.6b-q6_k.gguf`** | 680.5 | 66.5× (+53%) | 1.9× (-8%) |
| **`r2t2-0.6b-iq4_xs.gguf`** | 560.8 | 72.0× (+66%) | 1.6× (-25%) |

---

## Key Empirical Lessons: What Worked & What Failed

### What Worked
1. **Multilingual speech imatrix (`scripts/quant/collect_r2t2_imatrix.py`)**: 93 clips across 10+ languages (21 tracked `samples/` clips + 12 tail clips × 6 FLEURS languages, zero overlap with eval splits) via fast teacher-forced `model.thinker(**inputs)` passes (~50 s on RTX 4070), giving `344/0` (1.7B) and `308/0` (0.6B) 100% tensor coverage. Cuts `1.7b` Arm M WER by `−1.42 pp` on `dev256`, rescues all-`Q4_K` `down_proj` from `18.3% → 5.34%`, and rescues `0.6b embed=Q2_K` from `44.58% → 10.10%`.
2. **Targeted super-outlier protection**: Protecting `L2` + `L24–27` `down_proj` at `Q6_K` and boundary `L0,2,26,27` `gate/up` at `Q4_K` enables compact `Q3_K` recipes on 1.7B with zero empties/loops.
3. **Asymmetric 32-block types (`Q5_1` / `Q4_1`) for 0.6B's `ne0=896` audio tower**: Because `896 % 256 != 0`, K-quants cannot quantize the 92 `ne0=896` tower tensors. `Q8_0` keeps the flagship lossless (`r2t2-0.6b-q6_k.gguf`), while `Q5_1` (per-32-block `min` offset) saves ~41 MB over `Q8_0`, runs faster on CPU when paired with `IQ4_XS`, and outperforms symmetric `Q4_0`/`Q5_0`.
4. **`IQ4_XS` on 0.6B LM**: Non-linear k-means centroids optimized by our speech imatrix beat `Q4_K` on every single 0.6B LM group (`attn`, `gate_up`, `down_proj`) by `−0.33 to −0.38 pp` while being smaller.
5. **Audio bridge (`conv_out`, `proj1`, `proj2`) at `F16` + all `LM v_proj` & `0.6B tower fc2` at `Q6_K`**: Costs only +25–35 MB and drops `eval600` WER by `−0.23 pp` on the 1.7B Q3_K_M recipe and `−0.32 pp` on the 0.6B IQ4_XS recipe.
6. **`Q5_1` tied embedding (`embed_tokens` = output projection)**: Required for CUDA `GET_ROWS` in `audio.cpp`, and measured as a free win. On `eval600`: 1.7B Q4_K_M `Q4_K→Q5_1` gives `4.10% → 4.06%` (`Q8_0` embed: `4.07%`, +97 MB), 1.7B Q3_K_M `Q2_K→Q5_1` gives `4.67% → 4.41%`, and 0.6B Q6_K `Q6_K→Q5_1` gives `6.82% → 6.67%` while being 11 MB smaller (`Q8_0` embed: `6.80%`). The 0.6B IQ4_XS recipe stays flat (`7.03% → 7.16%` on `eval600`, `7.30% → 7.29%` on full FLEURS).

### What Failed (Do Not Repeat)
1. **`IQ3_S` / `IQ2_S` / `IQ2_XS` on LM matmuls**: Collapsed (`77–100%` WER, empty outputs on both `bs=1` and `bs=8`, CUDA and CPU) — verified as genuine numerical instability on the Qwen3 LM decoder. Conversely, `IQ3_S` works cleanly on the 1.7B **audio tower** (`5.39%` `dev256`). Always use `Q3_K` / `IQ4_XS` / `Q4_K` on LM matmuls.
2. **`embed_tokens = Q2_K` on 0.6B**: Unlike 1.7B, on 0.6B it degrades `dev256` from `8.89% → 10.10%` even with imatrix (`44.58%` without, 54 empties). Keep 0.6B `embed_tokens` at `Q4_K` or `Q6_K`.
3. **3-bit LM quants (`Q3_K` / `Q2_K`) on 0.6B**: `06b_gu_q3k` (`10.13%`), `06b_attn_q3k` (`10.19%`), `06b_attn_qk_q2k` (`23.89%`, 34 empties) save only ~20 MB per group for heavy WER loss. Never quantize 0.6B LM below 4-bit (`IQ4_XS`/`Q4_K`).
4. **Wildcard `*.layers.*.weight` matching 1D norms**: Always enumerate linear suffixes explicitly (`self_attn.*_proj.weight`, `fc1.weight`, `fc2.weight`, `conv_out.weight`, `proj1.weight`, `proj2.weight`) so 1D LayerNorm weights stay `BF16`/`F32`.
5. **K-quant token embeddings for `audio.cpp` CUDA**: `Q2_K`/`Q4_K`/`Q6_K` `embed_tokens` load and run on CPU and in `transcribe.cpp` (whose newer ggml supports K-quant `GET_ROWS`), but abort `audio.cpp` on CUDA. Keep `embed_tokens` at `Q5_1`, `Q8_0` or `F16`.

### Known model trait: tentative `|` at an abrupt clip end (0.6B)
R2T2 marks its tentative boundary with `|`. When a clip ends mid-word without trailing silence, the **0.6B** model sometimes ends the transcript on that marker (for example `…for your|` on `samples/jfk.wav` with the Q6_K file on CUDA). It is a property of the 0.6B weights, not of quantization: across all 4,733 FLEURS clips the rate is **1.94% for 0.6B F16**, 2.00% for Q8_0, 2.60% for `r2t2-0.6b-q6_k.gguf` and 0.13% for `r2t2-0.6b-iq4_xs.gguf`, versus ≤ 0.11% for every 1.7B file. Native streaming drops the mark and the word it stood for, so finalize decodes with 0.5 s of silence after the last sample (`k_final_silence_samples`); for offline use, ~0.3–0.5 s of appended silence avoids it.

---

## Reproduction

### 1. Build lossless BF16 reference GGUFs (preserving embedded `audiocpp` sidecars)
```bash
# 1.7B
audiocpp_gguf --input <snap-1.7b>/model.safetensors --root <sidecars-1.7b> \
  --family confucius4_r2t2 --model-spec <audio.cpp>/model_specs/confucius4_r2t2.json \
  --output models/r2t2-1.7b/r2t2-1.7b-bf16.gguf --type orig --overwrite

# 0.6B
audiocpp_gguf --input <snap-0.6b>/model.safetensors --root <sidecars-0.6b> \
  --family confucius4_r2t2 --model-spec <audio.cpp>/model_specs/confucius4_r2t2.json \
  --output models/r2t2-0.6b/r2t2-0.6b-bf16.gguf --type orig --overwrite
```

### 2. Collect 93-clip multilingual speech imatrices (~50 s each on RTX 4070)
```bash
uv run --project scripts/envs/qwen3_asr scripts/quant/collect_r2t2_imatrix.py \
  --model-id netease-youdao/Confucius4-R2T2 --out build/r2t2-imatrix/r2t2-1.7b.timx

uv run --project scripts/envs/qwen3_asr scripts/quant/collect_r2t2_imatrix.py \
  --model-id netease-youdao/Confucius4-R2T2-0.6B --out build/r2t2-imatrix/r2t2-0.6b.timx
```

### 3. Quantize using checked-in recipes (`scripts/quant/recipes/`)
```bash
# 1.7B Flagship (1,318.2 MB)
build/bin/Release/transcribe-quantize models/r2t2-1.7b/r2t2-1.7b-bf16.gguf \
  models/r2t2-1.7b/r2t2-1.7b-q4_k_m.gguf --base-type keep \
  --override-file scripts/quant/recipes/r2t2-1.7b-q4_k_m.recipe \
  --imatrix build/r2t2-imatrix/r2t2-1.7b.timx --threads 16

# 1.7B Compact (1,194.4 MB)
build/bin/Release/transcribe-quantize models/r2t2-1.7b/r2t2-1.7b-bf16.gguf \
  models/r2t2-1.7b/r2t2-1.7b-q3_k_m.gguf --base-type keep \
  --override-file scripts/quant/recipes/r2t2-1.7b-q3_k_m.recipe \
  --imatrix build/r2t2-imatrix/r2t2-1.7b.timx --threads 16

# 0.6B Flagship (680.5 MB)
build/bin/Release/transcribe-quantize models/r2t2-0.6b/r2t2-0.6b-bf16.gguf \
  models/r2t2-0.6b/r2t2-0.6b-q6_k.gguf --base-type keep \
  --override-file scripts/quant/recipes/r2t2-0.6b-q6_k.recipe \
  --imatrix build/r2t2-imatrix/r2t2-0.6b.timx --threads 16

# 0.6B Compact Fast (560.8 MB)
build/bin/Release/transcribe-quantize models/r2t2-0.6b/r2t2-0.6b-bf16.gguf \
  models/r2t2-0.6b/r2t2-0.6b-iq4_xs.gguf --base-type keep \
  --override-file scripts/quant/recipes/r2t2-0.6b-iq4_xs.recipe \
  --imatrix build/r2t2-imatrix/r2t2-0.6b.timx --threads 16
```

### 4. Export lossless `llama.cpp` split pairs (`LM + mmproj`)
```bash
uv run --project scripts/envs/qwen3_asr scripts/quant/export_r2t2_llamacpp.py \
  --input models/r2t2-1.7b/r2t2-1.7b-q4_k_m.gguf \
  --out-lm models/r2t2-1.7b/llama.cpp/Confucius4-R2T2-1.7B-Q4_K_M.gguf \
  --out-mmproj models/r2t2-1.7b/llama.cpp/mmproj-Confucius4-R2T2-1.7B-Q4_K_M.gguf \
  --quant-label Q4_K_M
```

### 5. Verify dtype tables and evaluate
```bash
node scripts/quant/dtype-table.js \
  1.7b-q4_k_m=models/r2t2-1.7b/r2t2-1.7b-q4_k_m.gguf \
  1.7b-q3_k_m=models/r2t2-1.7b/r2t2-1.7b-q3_k_m.gguf \
  0.6b-q6_k=models/r2t2-0.6b/r2t2-0.6b-q6_k.gguf \
  0.6b-iq4_xs=models/r2t2-0.6b/r2t2-0.6b-iq4_xs.gguf

uv run scripts/quant/eval_r2t2_arms.py eval600 \
  --model models/r2t2-1.7b/r2t2-1.7b-q4_k_m.gguf --arm-name 1.7b_q4_k_m --batch-size 16
```

All raw JSON summaries, per-utterance transcripts, bootstrap CIs, parity checks, and benchmark logs are persisted under `reports/quant/` (`r2t2-1.7b/`, `r2t2-0.6b/`, `stage_c/`, `wave3_competitors/`, `v2_verified/`, `embed_cuda_safe/`).
