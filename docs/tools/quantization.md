# Quantization

`transcribe-quantize` is the C++ binary that produces every lossy
quantized GGUF in this project. It reads an input GGUF (typically an
F32, F16, or BF16 conversion output), walks every tensor, and writes a
new GGUF where each tensor's dtype is chosen by a per-preset, per-bucket
policy.

Source: `tools/transcribe-quantize/`. CLI lives in `main.cpp`, the
classification / preset policy in `policy.cpp`. Built as
`build/bin/transcribe-quantize`.

This is the only place lossy quantization happens in the project.
Python's `convert-<family>.py` never emits Q8_0, Q4_K_M, or any other
block-quantized type. See [`conversion.md`](conversion.md) for the
separation.

`transcribe-quantize` links `libggml` directly and calls
`ggml_quantize_chunk` — the same reference quantizers `llama-quantize`
uses. Everything the model might be quantized to in the future is
reachable without a Python gap.

## CLI

### Preset mode (default)

```bash
build/bin/transcribe-quantize INPUT.gguf OUTPUT.gguf --quant PRESET [--threads N]
```

Presets: `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q6_K`,
`Q5_K_M`, `Q4_K_M`. Names match `llama.cpp`'s `llama-quantize` exactly.

### Per-tensor override & imatrix mode

```bash
build/bin/transcribe-quantize INPUT.gguf OUTPUT.gguf \
  --base-type TYPE [--fallback-type TYPE] \
  [--override PAT=TYPE ...] [--override-file PATH] \
  [--imatrix PATH] [--threads N]
```

- `--base-type TYPE`: base dtype for unmatched tensors (`keep` preserves the source tensor dtype, e.g., leaving 1D norms/biases unchanged).
- `--fallback-type TYPE`: fallback dtype when a matched tensor's `ne0` is not divisible by the target quant block size (default `q8_0`).
- `--override PAT=TYPE` / `--override-file PATH`: first-match-wins glob rules (`*` matches any substring, including mid-string wildcards). Supports all GGML types in `TRANSCRIBE_QUANT_LINEAR_TYPES` (`f32`, `f16`, `bf16`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `iq4_nl`, `iq4_xs`).
- `--imatrix PATH`: loads a `TIMX` v1 binary importance matrix (per-tensor column-wise mean-squared input activations) and passes it directly into `ggml_quantize_chunk`.
- `--threads N`: quantizes tensors across `N` worker threads (after sequential `ggml_quantize_init()`).

See [`docs/tools/quantization-arms.md`](quantization-arms.md) for recipe design and speech imatrix calibration.

Example:

```bash
build/bin/transcribe-quantize \
  models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-F32.gguf \
  models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-Q4_K_M.gguf \
  --quant Q4_K_M
```

## Output naming

`<slug>-<preset>.gguf` with the preset uppercase, matching `llama.cpp`:

```text
parakeet-tdt-0.6b-v3-Q4_K_M.gguf
parakeet-tdt-0.6b-v3-Q5_K_M.gguf
cohere-transcribe-03-2026-Q6_K.gguf
```

## How it works

```text
  input GGUF  ──▶  load into ggml_context (all tensors resident)
                     │
                     ▼
                   for each tensor:
                     classify(name) → Bucket
                     resolve(Bucket, preset) → target ggml_type
                     if src.type == target:   memcpy
                     else:                    dequant → fp32 → ggml_quantize_chunk
                     │
                     ▼
                   copy all KV (tokenizer, hparams, frontend) unchanged
                   override general.file_type with the new preset's tag
                   write output GGUF in one pass
```

Tensor classification lives here, not in the Python converters. The
converters only write source/reference-dtype GGUFs; this tool owns the
per-preset bucket policy for every canonical tensor name.

## Buckets

| Bucket   | What's in it                                                          | Quant behavior                                 |
|----------|-----------------------------------------------------------------------|------------------------------------------------|
| `Linear` | `ggml_mul_mat` operands: encoder FF, attention projections, predictor LSTM gates, joint projections, head | Block-quantized (Q4_K / Q5_K / Q6_K / Q8_0)    |
| `Embed`  | Decoder token embedding (`dec.embed.token.weight`, `dec.token_embd.weight`) | Bumped to Q6_K in `_M` presets where shape-compatible, else `linear_fallback` |
| `ConvPw` | 1×1 pointwise conv kernels in conformer blocks stored `[1, in, out]` (a 2-D `[in, out]` pointwise is `Linear`) | F16 (a 1-element row cannot be block-quantized) |
| `Conv`   | Non-pointwise conv kernels: 2D pre-encode, depthwise                  | F32 or F16 (no quantized im2col in ggml)       |
| `Norm`   | Biases, LayerNorm/BatchNorm/RMSNorm weights, per-head q_norm/k_norm, positional bias/encoding, frontend buffers | F32 (precision-sensitive, tiny) |

Classification rules live in `classify_tensor()` in
`tools/transcribe-quantize/policy.cpp`. They are substring-based on the
canonical tensor name (e.g. `norm_*`, `*.bias`, `*pointwise*.weight`,
`*.q_norm.weight`, `*.ln_pre.weight`).

## Preset table

From `tools/transcribe-quantize/policy.cpp`:

| Preset    | Linear main | Linear fallback | attn output | Embed | FFN down (cohere_v2) | Conv | ConvPw | Norm |
|-----------|-------------|-----------------|-------------|-------|----------------------|------|--------|------|
| `F16`     | F16         | F16             | F16         | —     | —                    | F32  | F16    | F32  |
| `Q4_0`    | Q4_0        | F16             | Q4_0        | —     | —                    | F32  | F16    | F32  |
| `Q4_1`    | Q4_1        | F16             | Q4_1        | —     | —                    | F32  | F16    | F32  |
| `Q5_0`    | Q5_0        | F16             | Q5_0        | —     | —                    | F32  | F16    | F32  |
| `Q5_1`    | Q5_1        | F16             | Q5_1        | —     | —                    | F32  | F16    | F32  |
| `Q8_0`    | Q8_0        | F16             | Q8_0        | —     | —                    | F32  | F16    | F32  |
| `Q6_K`    | Q6_K        | Q8_0            | Q6_K        | —     | —                    | F32  | F16    | F32  |
| `Q5_K_M`  | Q5_K        | Q8_0            | Q8_0        | Q6_K  | Q6_K                 | F32  | F16    | F32  |
| `Q4_K_M`  | Q4_K        | Q8_0            | Q8_0        | Q6_K  | Q5_K                 | F32  | F16    | F32  |

**FFN down (cohere_v2)** applies only to files whose `general.architecture`
is `cohere_v2` (see [Per-family policy overrides](#per-family-policy-overrides));
`—` means linear_main. Every other family's FFN down projection rides
`Linear main`.

**`linear_fallback`** is the type used when a tensor's inner dim doesn't
divide the target quant's block size. Every K preset (`Q6_K`, `Q5_K_M`,
`Q4_K_M`) falls back to `Q8_0`. Legacy block quants (block size 32) set
it to `F16` as a tripwire — it should never fire in practice, since every
sensible `ne0` divides 32.

Q8_0 is the universal K-preset fallback for two reasons:

1. **Size.** Falling back to `F16` makes K presets larger than `Q8_0` on
   families with 384/640/896-wide matrices (Whisper-tiny's `d_model=384`,
   Parakeet's predictor/joint at `ne0=640`, Qwen3-ASR's encoder at
   `ne0=896`). That inverts the size ordering between presets and
   defeats the point of offering a K preset at all.
2. **Quality.** The tensors that trip the fallback are the same
   shape-awkward ones the model author chose — predictor outputs, small
   attention blocks, tied vocab heads. Falling back to a scaled-down
   legacy quant (`Q4_K` → `Q4_1`) would penalize them twice. `Q8_0` is
   effectively lossless vs `F16` and keeps the fallback strictly higher
   quality than `linear_main`.

The cost vs a tighter `Q4_1` / `Q5_1` fallback is a few percent on file
size, paid only on tensors that couldn't be K-quantized anyway. This
deviates from `llama.cpp`'s `llama_tensor_get_type` (`Q4_K` → `Q4_1`,
`Q5_K` → `Q5_1`, `Q6_K` → `Q8_0`), which is tuned for LLMs where
fallback rarely triggers. For our ASR models the fallback path is the
dominant case on several families, so a uniform conservative floor beats
a size-matched legacy scale.

**attn output** gets bumped in `_M` presets (to Q8_0), in the
spirit of `llama.cpp`'s `_M` presets — which also keep a few
precision-sensitive tensors above the base type. The specific tensor
choice differs: `llama.cpp`'s `Q4_K_M` / `Q5_K_M` bump `attn_v`,
`attn_qkv`, and `ffn_down` (to Q6_K, on select layers via
`use_more_bits`) and leave `attn_output` at the base type. Those
categories aren't named separately in transcribe's policy. The bump
matches three tensor suffixes — `attn.linear_out.weight` (Cohere,
Parakeet), `attn.out.weight` (Qwen3-ASR encoder), and `attn.o.weight`
(Qwen3-ASR decoder) — so all three families land in the same rule.

**Embed slot** is `—` (no override) for uniform presets. Those fall
back to `linear_main`. `_M` presets try to use `Q6_K` for decoder token
embeddings; if the embedding inner dim does not divide 256, the embed
tensor routes through the same `linear_fallback` as everything else
(`Q8_0`). Legacy block quants (Q4_0/1, Q5_0/1) deliberately leave both
attn output and Embed at `linear_main` — they are uniform accuracy/size
tradeoffs, not mixed recipes.

## Per-family policy overrides

Decoder token embeddings route into the `Embed` bucket so `_M` presets
can keep them above the base type:

- Cohere: `dec.embed.token.weight`
- Qwen3-ASR and Whisper: `dec.token_embd.weight` (llama.cpp-style name)

Parakeet does not have a tied embedding. `pred.embed.weight` is a
small predictor-only embedding and rides the `Linear` bucket.

Each family override lives as an explicit name check in
`classify_tensor()`, **not** generalized into a `"*embed*" → bump`
rule. Generalizing invites false-positive bumps on Parakeet's predictor
embedding and any future family's small auxiliary embeddings. Revisit
when 3+ families share the same tensor pattern and the same policy.

Cohere Transcribe 2 (`cohere_v2`) has two family-scoped rules:

- **Word-timestamp heads stay F32 in every preset.** The CTC head
  (`ts.ctc.*`) and the word boundary head (`ts.boundary.*`, conv kernels
  included) route into `Norm` by name prefix, before the generic `.conv.`
  rule. The CTC logits exceed the F16 range on the 2B (|x| ~77k) and a
  lower-precision boundary head moves word boundaries.
- **FFN down projection one step up in the `_M` presets.** The SwiGLU
  down projections, `enc.blocks.N.ff{1,2}.down_proj.weight` and
  `dec.blocks.N.ffn.down_proj.weight` (every layer), resolve to the
  preset's `linear_ffn_down` column: `Q5_K` under `Q4_K_M`, `Q6_K` under
  `Q5_K_M` (uniform presets: unchanged). Same idea as `llama.cpp`'s
  `use_more_bits` for `ffn_down`, applied to every layer. Cohere's
  measurements name `down_proj` the most quantization-sensitive weight.
  Unlike the name-only rules, this one is scoped by the input file's
  `general.architecture` **and** the tensor name
  (`resolve_target_type(..., arch)`; `transcribe-quantize` reads the KV),
  so a future family that reuses the `down_proj` spelling is not bumped
  by accident.

TinyASR (`tinyasr`) keeps the language tables (`lang_embed.weight`,
`lang_dec.weight`), the Zapformer relative-position table
(`enc.*.sa.rel_pos.weight`) and the Zapformer per-stack projection weights
(`enc.<s>.proj.weight`), plus gates, learned scales and biases, in F32.
The subsampler kernels, depthwise kernels and predictor convolutions use
the convolution policy. Dense projections (including Zapformer conv
`in_proj`/`out_proj`) and the Zipformer LSTM matrices follow the linear
policy. The host decoder expands its compressed matrices to F32 once at
load time.

Small auxiliary tensors a loader reads through an F32-only `GET_F32`
slot (sinusoidal/positional tables, learned frontend scalars, RoPE-style
inverse-frequency tables) route into the `Norm` bucket so every preset
keeps them F32 — quantizing them would fail the loader's type check for
negligible size savings. Current examples: Whisper `enc.pos_emb.weight` /
`dec.pos_emb.weight`, Cohere `*.pos_enc`, Moonshine-streaming
`enc.embedder.comp.log_k`, and Voxtral-Realtime `dec.time_embed.inv_freq`
(the ada-norm time-embedding inverse-frequency table).

## Loader allowlist

Every family's loader (`src/arch/<family>/weights.cpp`) declares which
ggml types it will accept for each bucket. Post-unification, these are
shared constants:

- `transcribe::weights::kQuantLinearTypes` (`TRANSCRIBE_QUANT_LINEAR_TYPES` in `src/transcribe-weights-util.h`) — F32, F16, BF16, Q4_0/1,
  Q5_0/1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_G128.
- `transcribe::weights::kQuantConvTypes` — F32, F16.

Every family must accept the full allowlist. A family that can't (e.g.
because a specific op is missing on a backend) is a bug, not a policy
difference.

## Native ternary weights (TQ1_G128)

`GGML_TYPE_TQ1_G128` (ggml id 96, downstream patch
`patches/ggml/0102-tq1_g128-ternary.patch`) stores weights trained as
ternary {−1, 0, +1} with one fp16 scale per 128 weights — 1.75 bits/weight,
lossless for checkpoints in that format (first user: parakeet-redux; see
`docs/models/parakeet-redux-0.6b.quantization.md` for the block layout).

- It is not a preset. Converters write it directly from the checkpoint's
  ternary codes; `transcribe-quantize` never produces it from float weights
  and passes existing TQ1_G128 tensors through byte-for-byte under every
  preset, re-typing only the dense tensors.
- Kernels: CPU (generic, AVX2, NEON), CUDA (mat-vec + dequant/cuBLAS),
  Vulkan (mat-vec, tiled mat-mul incl. coopmat2, dequant, get_rows).
- Runtime layout: by default the loader re-lays TQ1_G128 out losslessly at load
  time (`load_common::retype_ternary_for_runtime`): Q4_0 on CPU (repacked GEMM),
  Vulkan and Metal; Q2_0 on CUDA. `TRANSCRIBE_TERNARY_RUNTIME=q4_0|q2_0|native`
  overrides; `native` keeps the 1.75-bpw type in memory.
- CPU primary: eligible weights also go to ggml's CPU_REPACK buffer
  (`load_common::alloc_cpu_repack_weights`, `TRANSCRIBE_NO_CPU_REPACK=1` disables)
  — this speeds up every quant with a repacked kernel on the ISA, not only ternary.
- Rows must be a multiple of 256 weights. Conformer pointwise kernels in this
  type are stored 2-D and always take the direct `mul_mat` path.
- Tests: `tests/ternary_tq1_g128_unit.cpp`, `ggml/tests/test-backend-ops`
  (type registered), `scripts/lib/test_ternary.py` (Python packer).

## Presets roadmap

Today's preset table covers F16, the legacy block quants (Q4_0, Q4_1,
Q5_0, Q5_1), Q8_0, Q6_K, Q5_K_M, and Q4_K_M. Lower-bit K-quants and IQ-quants
(`Q2_K`, `Q3_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, etc.) are supported directly via
`--override-file` + `--imatrix` (see `scripts/quant/recipes/`).

## Running in bulk

Quantized GGUF acceptance is not tensor/numeric comparison. For shipped
presets, first verify each file loads and emits valid `transcribe-cli`
output, then use WER for user-facing quality. `scripts/quant_accuracy.py`
is only an optional diagnostic for inspecting activation drift against an
F32 baseline.

## Beyond presets

For per-block and per-layer mixed-precision recipes with importance-matrix
calibration, use `transcribe-quantize --base-type keep --override-file ... --imatrix ...`.
[`docs/tools/quantization-arms.md`](quantization-arms.md) covers the full workflow,
imatrix calibration, census checks, and tiered validation protocol. For worked
results on Confucius4-R2T2 (1.7B & 0.6B), see
[`docs/porting/families/confucius4_r2t2-quantization.md`](../porting/families/confucius4_r2t2-quantization.md).
