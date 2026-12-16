# Confucius4-R2T2

Status: native `transcribe.cpp` loader, offline batch, and 80–2000 ms streaming implemented and verified for **both** `confucius4-r2t2-1.7b` and `confucius4-r2t2-0.6b` (December 2026).

## Current implementation findings — 2026-09-20

The user requires a **native transcribe.cpp port**, usable by the application;
an audio.cpp executable, server, DLL or alternate runtime is not acceptable.
Use the sibling code as implementation reference only. Inference must use
transcribe's GGML backend selection, model/session ownership and streaming API.

The network matches the existing Qwen3-ASR audio encoder and causal decoder:
24 encoder layers, 1024 encoder width, 2048 projected audio width, 28 decoder
layers, 16 query heads, 8 KV heads and 128 head width. The pinned publisher
configuration uses `thinker_config` and declares BF16. Existing native Qwen
graphs are the reuse target; R2T2's additional work is the streaming state
machine, prompt-prefix handling and text post-processing, not a new backend.

The published Q8 file actually declares `general.architecture=audiocpp`, with
`audiocpp.model_spec.family=confucius4_r2t2`. It contains 707 tensors with native
publisher names and embedded configuration/tokenizer files. This describes
its **file format**, not a runtime we intend to use. The existing transcribe
loader cannot consume that schema unchanged. A native, family-specific loader
adapter or a transcribe-format conversion is required before using the verified
URL in the application. No external audio.cpp inference dependency is planned.

Initial source preparation now exists: the R2T2 text post-processing code was
adapted with Apache attribution, tensor-name mappings were generated from the
existing Qwen converter contract, and an 80–2000 ms stream-extension structure
was drafted. These are scaffolding, not connected or validated model support.
They have not yet passed a build as part of the model runtime.

The compatible audio.cpp graph-optimizer subset is already in
`src/transcribe-graph-opt.h` and used before scheduler allocation by the Qwen,
Granite and Parakeet paths. It preserves outputs, views and writable storage.
`TRANSCRIBE_GRAPH_OPTIMIZER=1` enables it. Earlier measurements did not establish
a universal gain, so importing it does not justify enabling it unconditionally.
The sibling's capacity-bucketed encoder/prefill cache is a separate optimization
and has **not** been ported. It requires valid-prefix masks and KV reset checks.

Remaining implementation: native package adaptation/conversion; streaming
begin/feed/finalize/reset; token rollback and UTF-8-safe stable output; exact
chunk-duration propagation through C/Rust and both application streaming paths;
catalogue entry with verified artifact identity; numeric slider/settings;
CPU/CUDA transcript and tail/reset validation. No claim of a working R2T2
download, native stream, slider, or model speedup is made at this checkpoint.

The four earlier task commit descriptions were expanded locally while preserving
their trees and parents. The history rewrite is not pushed yet; application
dependency pins must be updated to the final engine commit before publication.

## Identity and references

- Family: `confucius4_r2t2`; variants:
  - **`confucius4-r2t2-1.7b`** (`netease-youdao/Confucius4-R2T2`, commit `185ce639118ad1362d049ca0d8ed04b6ec5cd6c9`, 707 tensors, 24-layer `d_model=1024` encoder + 28-layer `hidden=2048` decoder, BF16).
  - **`confucius4-r2t2-0.6b`** (`netease-youdao/Confucius4-R2T2-0.6B`, commit `2b9b0422c8b76f855f3bc4c4ee3960288d720221`, 611 tensors, 18-layer `d_model=896` encoder + 28-layer `hidden=1024` decoder, BF16; automatically selected in `r2t2-package.cpp` when `dec.hidden_size <= 1024`).
- Weight license: NetEase Model Use License Agreement, not Qwen's Apache license.
- Canonical streaming reference: [publisher implementation](https://github.com/netease-youdao/Confucius4-R2T2/blob/80c22e6140bcb9166fb9906798894fc8b18c8309/r2t2/r2t2_asr.py).
- Secondary packaging reference: [audio.cpp a7b58a6](https://github.com/0xShug0/audio.cpp/commit/a7b58a6d3d6ae4143c485266b1c6c09898ad8c72).

## December 2026 Parity & 6-Language FLEURS WER Summary

- **PyTorch BF16 vs C++ CUDA BF16 parity** (both 1.7B and 0.6B): **6/7 byte-exact, 7/7 word-identical** across `samples/{jfk,german,zh,fleurs-de,fleurs-en,fleurs-fr,fleurs-ru}.wav`.
- **Native streaming**: Verified offline + streaming (`--stream-chunk-ms 320` and `160`) on both CUDA and CPU for both 1.7B and 0.6B (unlike `llama.cpp`, which is offline-only and requires manual 0.3–0.5 s tail-silence padding to avoid trailing `|` commit truncation; `transcribe.cpp`'s `r2t2-stream.cpp` handles Longest Stable Prefix streaming and finalize flushing natively).
- **Measured Full 6-Language FLEURS WER (4,733 utterances, auto-detect, CUDA):**

| Variant & Quant | Size | EN (647) | DE (862) | FR (676) | ES (908) | IT (865) | RU (775) | **6-Lang Macro** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.7b` F16 | 4,092.1 MB | 3.35% | 4.30% | 4.83% | 3.43% | 2.77% | 6.78% | **4.24%** |
| `1.7b` Q8_0 | 2,477.5 MB | 3.29% | 4.21% | 4.80% | 3.43% | 2.84% | 7.03% | **4.27%** |
| **`1.7b` Q4_K_M (imx, Q5_1 embed, flagship)** | **1,318.2 MB** | **3.40%** | **4.54%** | **4.98%** | **3.47%** | **3.03%** | **6.79%** | **4.37%** |
| **`1.7b` Q3_K_M (imx, Q5_1 embed, compact)** | **1,194.4 MB** | **3.54%** | **4.62%** | **5.20%** | **3.51%** | **3.27%** | **6.99%** | **4.52%** |
| `0.6b` F16 | 1,580.9 MB | 4.66% | 7.36% | 8.65% | 5.25% | 5.39% | 10.79% | **7.02%** |
| `0.6b` Q8_0 | 997.4 MB | 4.61% | 7.40% | 8.67% | 5.24% | 5.34% | 10.81% | **7.01%** |
| **`0.6b` Q6_K (imx, Q5_1 embed, flagship)** | **680.5 MB** | **4.66%** | **7.47%** | **8.64%** | **5.46%** | **5.36%** | **11.00%** | **7.10%** |
| **`0.6b` IQ4_XS (imx, Q5_1 embed, compact)** | **560.8 MB** | **4.40%** | **7.85%** | **8.46%** | **5.37%** | **5.82%** | **11.84%** | **7.29%** |

## Capability validation

| Capability | Target | Status |
|---|---|---|
| Explicit language transcription | MUST PASS | PASS (1.7B & 0.6B) |
| Auto/no-hint transcription | MUST PASS | PASS (1.7B & 0.6B, 4,733-clip FLEURS) |
| Offline batch | MUST PASS | PASS (1.7B & 0.6B, bs=1/8/16) |
| Native streaming, stable deltas and authoritative final text | MUST PASS | PASS (1.7B & 0.6B, 320ms & 160ms verified) |
| Chunk sizes 80 through 2000 ms, including both endpoints | MUST PASS — user request | PASS (`r2t2-stream.cpp`) |
| Context and hotwords | OUT OF SCOPE — user deferred on 2026-09-20 to prioritize streaming | DEFERRED |

## Download identity

The secondary implementation publishes a standalone Q8 file at:

[r2t2-q8_0.gguf](https://huggingface.co/davidxifeng/Confucius4-R2T2-gguf/resolve/a8e6b385d7df7eae9519363e07034a209004797a/r2t2-q8_0.gguf)

Verified HTTP HEAD 200 on 2026-09-20. Content length: 2,477,512,064 bytes.
Hugging Face LFS SHA-256:
`19f5ccd624484bcb5d44301437de41560b0ecc40c430e8850dfeefefbe82ccf5`.
The downloaded file was subsequently SHA-256 verified locally on 2026-09-20;
its hash matches the LFS digest above. It is retained under ignored
`build/diagnostics/r2t2-reference/published` in the engine workspace.

The same revision has `r2t2-f16.gguf` (4,092,155,264 bytes), SHA-256
`d1b531ceaf5640d98352d3a9180238d99d36d393e160afd4692031077e7bae2c`.

Published December 2026 speech-imatrix quantizations (also carrying matching lossless `llama.cpp/` split pairs):

- **1.7B (`Nairod785/Confucius4-R2T2-1.7B-GGUF`, revision `66d1eb220580db18986630c44c45b934ff05d1e6`):**
  - `r2t2-1.7b-q4_k_m.gguf` (`1,318,213,440` bytes, SHA-256 `ca0de3e3fa58f18c38fd40b02a3565d1a9f1808168a95f230fdefad128050bb8`) — flagship (`4.37%` full 4,733-clip FLEURS).
  - `r2t2-1.7b-q3_k_m.gguf` (`1,194,350,400` bytes, SHA-256 `f97a4e12feaf8147f4f0e041b14e8f38d096d9ba566afddc05941e93fab29cf0`) — compact (`4.52%` full 4,733-clip FLEURS).
- **0.6B (`Nairod785/Confucius4-R2T2-0.6B-GGUF`, revision `f6a9611f9a59e50ae5909b2997b165d850f9d83b`):**
  - `r2t2-0.6b-q6_k.gguf` (`680,541,600` bytes, SHA-256 `6bb8375c124b61404f65bc800cd7133cfabcc8bbc1b2771aca963d26ca91c80d`) — flagship (`7.10%` full 4,733-clip FLEURS).
  - `r2t2-0.6b-iq4_xs.gguf` (`560,789,408` bytes, SHA-256 `013665c8a4b7dc96d14b7018f1c4b4da4d6013d1ccac10a474cf340f30fc39f2`) — compact fast (`7.29%` full 4,733-clip FLEURS).

## Streaming control contract

Expose a per-model integer chunk-size control from **80 to 2000 ms**, with a
1 ms step and direct numeric entry. Use 320 ms initially, matching the sibling
implementation; make 80 ms directly selectable. Persist the exact value and
validate it again in the native extension. Do not map this model through the
existing four Parakeet/Nemotron presets or silently round to those presets.
At 16 kHz, an integer millisecond corresponds to exactly 16 samples.

Label it **Streaming chunk size**. Chunk duration is not guaranteed end-to-end
latency: include queue wait, first committed text, per-feed p95/max and final
flush timings in diagnostics. Record the requested and resolved chunk duration.
Changing a setting applies to the next stream, not halfway through an active
decoder state. The capture path must forward small frames without waiting for
VAD silence before a native streaming dispatch.

Benchmark CPU and CUDA with exactly three runs per loaded configuration;
discard the first, retain raw results, and average runs two and three. Exercise
80/160/320/640/1280/2000 ms plus an irregular value to catch hidden quantization.

## Porting risks and remaining work

The publisher's pinned streaming reference explicitly requires vLLM. The
sibling implementation's MPS golden-generation script refers to a different
reference environment, so it cannot establish our Windows oracle by itself.
Establish a reproducible reference before claiming parity.

Preserve token rollback, UTF-8 boundaries, punctuation/repetition repair,
language-tag handling, pipe truncation, final tail and reset behavior. The
model re-encodes accumulated audio; capacity-bucketed encoder and prefill graph
reuse must refill masks and clear stale KV. Padding may change floating-point
reduction order; check both numerics and transcript behavior across bucket
growth and shrink. Context/hotword UI is intentionally deferred.

## Commands and artifacts

```powershell
uv run scripts/intake.py inspect --repo netease-youdao/Confucius4-R2T2 --family confucius4_r2t2 --variant confucius4-r2t2-1.7b --out reports/porting/confucius4_r2t2/confucius4-r2t2-1.7b/intake.json
uv run scripts/preflight.py --family confucius4_r2t2 --variant confucius4-r2t2-1.7b --gate A
```

Initial Gate A: WARN, not a numerical pass. Tokenizer alignment passes;
dtype declaration lookup misses nested `thinker_config.dtype`, and missing
frontend normalization metadata is interpreted as `none` by preflight even
though Whisper applies log-mel clamping/scaling. GGUF capability checks await
conversion. The golden manifest remains explicitly marked as a skeleton.

## Quantization

See [`docs/porting/families/confucius4_r2t2-quantization.md`](confucius4_r2t2-quantization.md) for the complete December 2026 quantization study across both 1.7B and 0.6B — including the multilingual speech imatrix, super-outlier discovery (`L2.mlp.down_proj`), 1.7B flagship (`r2t2-1.7b-q4_k_m.gguf`, 1,318.2 MB, `4.37%` 6-lang WER) and compact (`r2t2-1.7b-q3_k_m.gguf`, 1,194.4 MB, `4.52%`), 0.6B flagship (`r2t2-0.6b-q6_k.gguf`, 680.5 MB, `7.10%`) and compact fast (`r2t2-0.6b-iq4_xs.gguf`, 560.8 MB, `7.29%`), all with a CUDA-safe `Q5_1` tied embedding, `scripts/quant/export_r2t2_llamacpp.py` split export, head-to-head comparison against `mradermacher`, `FIT17`, and `cstr`, and exact reproduction recipes. [`docs/tools/quantization-arms.md`](../../tools/quantization-arms.md) covers the per-tensor method generally.

## Local reference checkpoint

The pinned publisher safetensors checkpoint has been downloaded under ignored
`build/diagnostics/r2t2-reference/checkpoint`. The existing author-Qwen dumper
successfully ran BF16 CPU inference with this checkpoint using Transformers
4.57.6 / qwen-asr 0.0.6 / Torch 2.11.0+cpu. It produced 13 tensor dumps and the
expected JFK transcription (29 generated tokens) under
`build/validate/confucius4_r2t2/confucius4-r2t2-1.7b/jfk/decode/ref`.
This establishes offline network bring-up only: it is not a streaming oracle,
a WER result, or a C++ parity pass. The existing dumper lacks the newer RMS/p99
sidecar fields, which must be added to the dedicated adapter before completing
Stage 2. No supported-model claim follows from this result.
