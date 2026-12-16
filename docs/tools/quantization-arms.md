# Per-Tensor Quantization Arms & Speech Imatrix Calibration

[`docs/tools/quantization.md`](quantization.md) covers `transcribe-quantize`'s standard whole-file presets (`F16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, etc.). This document covers **per-tensor quantization arms** — building controlled mixed-precision variants with glob overrides and importance-matrix (imatrix) calibration so the accuracy cost of every tensor group, layer, and quant type can be measured cleanly.

For worked end-to-end results on a real family, see [`docs/porting/families/confucius4_r2t2-quantization.md`](../porting/families/confucius4_r2t2-quantization.md).

## Native Per-Tensor Tooling in `transcribe-quantize`

As of December 2026, `transcribe-quantize` natively supports per-tensor recipes, importance matrices, multithreading, and all 19 GGML K/IQ/legacy quant types — removing the earlier need to call an external converter with 147 command-line overrides.

```bash
build/bin/Release/transcribe-quantize INPUT.gguf OUTPUT.gguf \
  --base-type keep \
  --fallback-type q8_0 \
  --override-file scripts/quant/recipes/<recipe>.recipe \
  --imatrix build/<family>-imatrix/<variant>.timx \
  --threads 16
```

### CLI Flags & Override Semantics

| Flag | Behavior |
|---|---|
| `--base-type TYPE` | Default target dtype for unmatched tensors (`keep` preserves input dtype, e.g., keeps 1D norms/biases in BF16/F32). |
| `--fallback-type TYPE` | Fallback dtype when a matched tensor's `ne0` is not divisible by the target block size (default `q8_0`). |
| `--override PAT=TYPE` | Inline glob rule (`*` matches any substring, including mid-string wildcards like `thinker.model.layers.*.mlp.down_proj.weight=q6_k`). Repeatable. |
| `--override-file PATH` | Line-delimited `PAT=TYPE` recipe file (`#` comments and blank lines ignored). |
| `--imatrix PATH` | Binary `TIMX` v1 importance matrix file (`uint32 magic`, `uint32 version=1`, `uint32 n_tensors`, then per-tensor name + `n_vals` + `float32[]` column-wise mean-squared input activations). |
| `--threads N` | Parallelizes tensor quantization across `N` worker threads (after sequential `ggml_quantize_init()`). |

**Rule precedence and safety traps:**
1. **First matching rule wins.** Put specific per-layer rules (e.g. `thinker.model.layers.2.mlp.down_proj.weight=q6_k`) **before** wildcard rules (`thinker.model.layers.*.mlp.down_proj.weight=q4_k`).
2. **Avoid overly broad wildcards that catch 1D norms/biases.** Patterns like `*.layers.*.weight` accidentally match 1D `layer_norm.weight`. Always target linear suffixes explicitly (`self_attn.*_proj.weight`, `fc1.weight`, `fc2.weight`, `conv_out.weight`, `proj1.weight`, `proj2.weight`).
3. **Preserve `audiocpp.*` / sidecar KVs.** `transcribe-quantize` copies all GGUF metadata KVs verbatim, so embedded tokenizers, model specs, and configs remain intact.
4. **Respect engine allowlists.** Every type in `TRANSCRIBE_QUANT_LINEAR_TYPES` (`src/transcribe-weights-util.h`) loads in `transcribe.cpp`. If targeting cross-engine compatibility with `audio.cpp`, restrict linear dtypes to `audio.cpp`'s subset: `{f32, f16, bf16, q8_0, q6_k, q4_k, q2_k}`.
5. **Respect architecture invariants.** Some loaders fuse pairs of tensors (e.g., Qwen3-ASR `pack_gate_up` requires `gate_proj` and `up_proj` in each layer to share the same dtype).

## Multilingual Speech Importance Matrix Calibration

Text-only LLMs calibrate imatrices on WikiText; **speech ASR models must calibrate on multilingual speech** covering both the audio encoder and the causal decoder:

1. **Leak-free calibration split**: Combine tracked multilingual samples with a held-out tail slice from evaluation manifests (e.g., last 12 utterances of each FLEURS language, strictly excluded from all dev/eval/test splits).
2. **Fast single-pass collection**: Forward-hook every `nn.Linear` (accumulating `sum(x^2)` per input channel `ne0`) and `nn.Embedding` (via tied `lm_head` / hidden input activations) in teacher-forced full-sequence passes (`scripts/quant/collect_r2t2_imatrix.py` calibrates 93 multilingual clips across 10+ languages in ~50 s on RTX 4070).
3. **Inspect activation outliers before designing recipes**: Log per-tensor `rms_outlier_ratio = max(rms) / median(rms)` and `peak_abs`. On Confucius4-R2T2, this immediately exposed `L2.mlp.down_proj` (`rms_outlier_ratio = 3,709`, `peak_abs = 14,976` on 1.7B; `711` / `3,744` on 0.6B) plus the final 3–5 layers (`L23–27`) — allowing surgical 5-layer `Q6_K` protection instead of guessing blindly.

## Verify What You Built, Not What You Meant to Build

After every build, inspect the actual on-disk GGUF tensor table with `scripts/quant/dtype-table.js`:

```bash
node scripts/quant/dtype-table.js arm=path/to/model.gguf
```

It reports file size (`MB`), `audio.cpp` compatibility (`acpp`), per-block dtype summary (`attn_qk`, `attn_vo`, `gate/up`, `down`, `embed`, `tower`), and exact `MIXED{...}` counts.

## Tiered Validation Protocol

1. **Never screen on English/Chinese alone.** High-resource training languages mask severe quantization damage on out-of-distribution languages (e.g., German and Russian switching to English in auto-detect mode).
2. **Stage A — Canary smoke (`canary`)**: 15 multilingual clips checking non-empty output, repetition loops, and `detected-language:`.
3. **Stage B — Fast stratified dev sweep (`dev` / `dev256`)**: 64 utterances × 4 languages (`de`, `fr`, `ru`, `en`), auto-detect mode, single model load with `--batch-size 16` (~25–30 s/arm on CUDA). Use for rapid screening of ablations.
4. **Stage B+ — Stratified 6-language showdown (`eval600`)**: 100 utterances × 6 FLEURS languages (`en`, `de`, `fr`, `es`, `it`, `ru`, excluding calibration tail), single model load (~50–85 s/model on CUDA, ~12,000 words, ±0.20 pp 95% CI). Ideal for comparing finalists and external community GGUFs head-to-head.
5. **Stage C — Authoritative release verification (`full`, streaming, parity, bench)**:
   - Full 6-language FLEURS (4,733 utterances) on flagship ships.
   - Streaming parity (`--stream-chunk-ms 320` / `160`) to ensure quantization does not break prefix rollback or commit stability.
   - CPU vs CUDA parity spot-check (`--batch-size 1`) across multilingual clips.
   - Interleaved 4-rep (drop 1st) speed benchmark (`bench`) on **both** CUDA and CPU.

## Empirical Principles That Generalize Across Speech Models

1. **Quantization error is cumulative, and block sensitivity is architectural**:
   - `mlp.down_proj` (writes directly into the residual stream, carries super-outliers like `L2` and final layers) → **strictest floor** (`Q6_K` on all or outlier layers).
   - `self_attn.v_proj` + audio-to-LLM bridge (`conv_out`, `proj1`, `proj2`) + encoder `fc2` → **high ROI upgrades** (typically only 15–40 MB total, consistently lowering multilingual WER by 0.15–0.35 pp).
   - `gate_proj`/`up_proj` (bounded by SwiGLU) → most tolerant LM matmuls on larger models (1.7B+ tolerates protected `Q3_K`; 0.6B stops at 4-bit `IQ4_XS`/`Q4_K`).
   - Tied `embed_tokens` (serves as `lm_head`): huge size lever, but its floor depends on model capacity (`Q4_K` near-lossless on 1.7B; `Q2_K` costs +0.31 pp on 1.7B and +1.21 pp on 0.6B).
2. **Handle non-256-divisible inner dimensions (`d_model=896`, `640`, `384`) explicitly**:
   - K-quants (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`) require `ne0 % 256 == 0`.
   - For `ne0=896` audio towers (e.g., Qwen3-ASR / R2T2 0.6B), asymmetric 32-block **`Q5_1` / `Q4_1`** (with per-block `min` offset) outperform symmetric `Q4_0`/`Q5_0` and deliver fast CPU matmul kernels, while `Q8_0` preserves `audio.cpp` compatibility.
3. **Never assume a quant type transfers across sub-networks or backends**:
   - `IQ3_S` worked cleanly on the 1.7B audio tower (`5.39%` `dev256`) yet collapsed completely (`77–100%` WER) on the 1.7B LM decoder.
   - `IQ4_XS` on 1.7B had 3.5× slower load time (`25.3 s` vs `7.1 s`) and slower CPU decode than `Q4_K`, whereas on 0.6B `IQ4_XS` was both more accurate and faster than `Q4_K`.
4. **Apply the Artefact2 Cross-Model Scaling Rule**:
   - Before shipping a high-bit quant of a smaller model (e.g., `0.6B F16`/`Q8_0` at 1.0–1.6 GB), compare it directly against a 3–4-bit quant of the next model size up (`1.7B Q3_K_M`/`Q4_K_M` at 1.06–1.26 GB). Larger models quantized cleanly almost always beat smaller unquantized models at the same footprint.
5. **Apply accuracy-first proportionality**:
   - Only ship distinct size tiers when each step saves a meaningful fraction of the model (e.g., ≥ 15–20% / ≥ 160–200 MB) without sacrificing multilingual stability. Always measure speed alongside accuracy on both GPU and CPU.
