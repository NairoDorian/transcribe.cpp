# Earshot 2.0.0 VAD & CPU Performance Pass (2026-12-14)

Measured on Intel Core i9-13900H (14C/20T, AVX2+FMA+F16C, MSVC 18.13 Release,
CPU-only `-DTRANSCRIBE_CUDA=OFF`, `-DTRANSCRIBE_MODEL_SET=full`).
Baseline commit: `c5d6ebe0`. Final code commit: `05128187`.

## Summary of Changes

1. **Earshot 2.0.0 VAD (`5515d09c`)**:
   - Ported `pykeio/earshot` 2.0.0 (inspired by `0xShug0/audio.cpp#1519`, 19 KB
     fixed-point network, 0.946 F1 vs 0.923 F1 for 1.2.2) as the default
     bundled VAD (`Version::V2`), retaining Earshot 1.2.2 selectable via
     `Version::V1` / `TRANSCRIBE_EARSHOT_VERSION=1`.
   - Added three bit-exact optimizations beyond the upstream port:
     - Fused per-ISA `predict_frame` in `src/transcribe-earshot2-kernels.inc`
       (1 indirect dispatch per 16 ms frame instead of 7).
     - Zero-OpenMP persistent `std::barrier<>` worker team across all
       4096-frame batch blocks in `score_frames`.
     - Contiguous per-worker `drive_slice` paying the 4-frame FFT warmup once
       per worker per block instead of once per 64-frame tile.
   - Verified 0 Q15 LSB diff vs upstream Rust `earshot 2.0.0` on both SSE2
     baseline and AVX2, and bit-identical across 1/2/3/4/8 threads and
     multi-block (>12,288-frame) clips.

2. **Mel & Kaldi-Fbank Frontends (`33b4f56e`)**:
   - Added `src/transcribe-fft-pow2.h` (`RealFftPow2`: half-size $N/2$ complex
     FFT with precomputed bit-reversal and twiddle tables + real-FFT unpack,
     zero runtime `cos`/`sin`), replacing duplicated `fft_radix2` loops.
   - Shared SIMD `compute_filterbank_dot` (AVX2+FMA / NEON / scalar) in
     `src/transcribe-spectrum-simd.h`.
   - In `MelFrontend`: cached `RealFftPow2` and `window_f32_`, eliminated the
     intermediate `emph` buffer, fused pow2 FFT + power + filterbank dot + log
     into a single worker pass (zero `power[]` heap allocation, single thread
     dispatch, capped at `max(1, n_frames / 32)` workers), and added radix-5
     `dft5_real_f32`/`dft25_real_f32` (zero `%` modulo) for non-pow2
     `n_fft=400` (Qwen3-ASR / Whisper / R2T2).
   - In `KaldiFbank`: wired `RealFftPow2`, fused pre-emphasis + DC removal +
     windowing, SIMD `compute_filterbank_dot`, and `run_on_threads` for
     `T_frames >= 64`.

3. **Parakeet TDT & Streaming RNN-T CPU Decoder (`dc9ca65b`)**:
   - Packed LSTM weights into `g_Wxh [2*H, 4*H]` (1 `mul_mat` per layer instead
     of 2) and fused bias + gate activations + state update + next-layer
     packing into a single-task `ggml_custom_4d` node (`lstm_cell_custom_op`),
     eliminating 22 of 26 8-thread barriers per 2-layer LSTM step.
   - Hoisted `pred_proj = pred_w @ h_last + pred_b` into `PredGraph` (computed
     once per emission instead of every frame) and collapsed `JointGraph` and
     `JointGraphBatch` from 6 ggml nodes (6 barriers) to 1 single `mul_mat`
     node with host activation + bias addition (100% F32-exact).
   - Extended `ParakeetStreamingDecoderGraph` with persistent `JointGraphBatch`,
     reusable host scratch buffers, `PoolLease` worker parking, and a
     bit-checked cross-chunk predictor state cache for consecutive all-blank
     streaming chunks; wired into offline TDT/RNN-T and streaming RNN-T
     (with adaptive `batch_W <= T_enc_new` and `TRANSCRIBE_RNNT_BATCH_CHECK=1`).
   - Pruned inactive logits (`d < -30.0f`) in `token_confidence` (`< 1e-6`
     exact match verified by unit test in `parakeet_language_mask_unit.cpp`).

4. **CUDA Pool-Trim Safety & RNNoise Benchmark (`2041d6fc`, `05128187`)**:
   - Added `ggml_cuda_lock` / `ggml_cuda_lock_cv.wait` guard to
     `ggml_backend_cuda_trim_pools` (and mirrored in
     `patches/ggml/0101-export-cuda-pool-trim-and-graph-evict.patch`) so
     multi-model pool trims never race an in-flight CUDA graph capture
     (ported from `audio.cpp#1598`).
   - Added opt-in `--bench` mode to `tests/rnnoise_unit.cpp`.

## Measured Results

All 8 ASR model × clip transcripts are **100% identical** before and after.

### Earshot VAD (60 min @ 16 kHz = 225,000 frames, best of 3)

| Version | ISA | Stream (ms) | Batch 1t (ms) | Batch 4t (ms) | Batch 8t (ms) | Peak Speed |
|---|---|---:|---:|---:|---:|---:|
| v1 (1.2.2) | baseline | 666.51 | 639.58 | 217.65 | 201.75 | 17,844× RT |
| v1 (1.2.2) | avx2 | 359.73 | 332.39 | 124.15 | 116.70 | 30,848× RT |
| **v2 (2.0.0)** | **baseline** | **432.71 (1.54×)** | **384.07 (1.67×)** | **138.34 (1.57×)** | **123.60 (1.63×)** | **29,126× RT** |
| **v2 (2.0.0)** | **avx2** | **247.27 (1.45×)** | **211.96 (1.57×)** | **71.42 (1.74×)** | **67.72 (1.72×)** | **53,160× RT** |

*(Cool-CPU run after `5515d09c`; warm back-to-back run in Phase 5 showed the same
1.52×–1.99× v2-over-v1 speedup ratio.)*

### RNNoise Denoiser (`transcribe_rnnoise_unit --bench`, 60 min @ 48 kHz = 360,000 frames)

| Kernel | Best of 3 (ms) | Speed | Per 10 ms frame |
|---|---:|---:|---:|
| 8-wide (default) | 17,868.89 | 201× RT | 49.6 µs |
| 4-wide | 28,265.62 | 127× RT | 78.5 µs |

### ASR Frontends & Decoders (Sequential CPU runs, `transcribe-cli -q`)

| Model & Clip | Metric | Before (`c5d6ebe0`) | After (`05128187`) | Speedup (raw / clock-norm*) |
|---|---|---:|---:|---:|
| Parakeet TDT v3 (`jfk.wav`, `-r 3`) | mel | 3.44 ms | **2.19 ms** | **1.57×** |
| Parakeet TDT v3 (`jfk.wav`, `-r 3`) | decode (joint / conf) | 36.49 ms (10.5 / 2.7) | **32.81 ms (8.9 / 1.1)** | **1.11× / 1.23×** (conf **2.45×**) |
| Parakeet TDT v3 (`dots.wav`, `-r 2`) | mel | 10.97 ms | **5.41 ms** | **2.03×** |
| Parakeet TDT v3 (`dots.wav`, `-r 2`) | decode (joint / conf) | 182.17 ms (55.3 / 15.9) | **151.79 ms (48.1 / 3.9)** | **1.20× / 1.29×** (conf **4.0×**) |
| Nemotron 3.5 (`--stream-chunk-ms 160`, `jfk.wav`) | mel | 14.65 ms | **7.61 ms** | **1.93×** |
| Nemotron 3.5 (`--stream-chunk-ms 160`, `jfk.wav`) | decode | 132.46 ms | **86.39–98.92 ms** | **1.34–1.53× / 1.69×** |
| Nemotron 3.5 (`--stream-chunk-ms 160`, `dots.wav`) | mel | 49.01 ms | **25.03 ms** | **1.96×** |
| Nemotron 3.5 (`--stream-chunk-ms 160`, `dots.wav`) | decode | 567.75 ms | **540.12 ms** | **1.05× / 1.47×** |
| Parakeet Redux TQ1 (`jfk.wav`, `-r 3`) | mel / conf | 3.89 ms / 4.7 ms | **3.16 ms / 0.9 ms** | **1.23× (1.81× norm) / 5.2×** |
| Fun-ASR-Nano Kaldi-Fbank (`jfk.wav`, `-r 3`) | mel | 8.94 ms | **3.90 ms** | **2.29× / 3.40×** |
| Qwen3-ASR 1.7B `n_fft=400` (`jfk.wav`) | mel | 4.89 ms | **2.02–3.09 ms** | **1.58–2.42× / 2.63×** |
| Confucius4 R2T2 (`--stream-chunk-ms 320`, `fleurs-fr.wav`) | mel | 0.74 ms | **0.43 ms** | **1.72× / 3.22×** |

*\*Clock-normalized speedup accounts for laptop thermal frequency drift during
the sustained back-to-back benchmark pass using untouched `encode` time on the
same clip as reference.*

## Verification

- `scripts/ci/clang-format.sh --check` (457 files): **PASS**
- `cmake -DSRC_DIR=src -P tests/lint_teardown.cmake`: **PASS**
- `cmake --build build --config Release --parallel`: **PASS** (0 errors)
- `ctest --test-dir build -C Release --output-on-failure`: **82/82 PASS** (1 skipped: `transcribe_cli_diarize_smoke`)
- `cargo test --workspace -- --test-threads=1`: **100% PASS** (unit, integration, and doc tests)
- `TRANSCRIBE_RNNT_BATCH_CHECK=1` on Nemotron streaming (`jfk.wav` & `dots.wav`): **0 argmax flips, 0 errors**
- `git apply --directory=ggml --check --reverse patches/ggml/0101-export-cuda-pool-trim-and-graph-evict.patch`: **PASS**
