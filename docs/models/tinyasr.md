# TinyASR

Telegram's small streaming recognizers: 38 packs for 75 languages by the
makers' count, cased and punctuated, about 250 MB each in F32. Source:
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) at
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, Apache-2.0. The port is
handy-computer/transcribe.cpp pull request 351; its record is
[../porting/families/tinyasr.md](../porting/families/tinyasr.md).

**Status in this fork (2026-12-31): built with MSVC, tests pass.** `fr-de`,
`en-es-it-pt` and `ja` in F32 give the makers' own text, letter for letter, on
every clip compared (offline and streamed; `ja` is a Zapformer pack, the others
are Zipformer), with every compared tensor within tolerance; `en-ru-uk` passes
its end-to-end test. `Q8_0` (70 MB) and `Q4_K_M` (52 MB) of `fr-de` and
`en-es-it-pt` gave the same text as F32 on three clips. The other packs were not
tried.

Speed on a Core i9-13900H (6 of its cores in use), `fr-de` Q8_0, 10.2 s of
French: 1.4 s on one thread, 0.8 s on two, 0.55 s on four, 0.4 to 0.6 s on
eight; streamed on one thread, 7 times faster than real time. Three packs in
`Q8_0` are attached to the fork's release `0.6.0-fork.1`.

| | |
|---|---|
| Family / variant | `tinyasr` / `tinyasr-<pack>`, for example `tinyasr-en-es-it-pt`, `tinyasr-fr-de`, `tinyasr-en-ru-uk` |
| Backend | CPU only. `AUTO` picks the CPU; `CUDA`, `VULKAN`, `METAL` or a GPU `device` is `TRANSCRIBE_ERR_BACKEND` |
| Languages | one per session, from the pack's list; none given means the pack's first. No detection: `auto` is `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE` |
| Streaming | yes; a new result every 320 ms (`fr-de`, `ar`, `hi-mr-ur`, `id-ms`, `pl-cs-sk`, `tr-az`, `zh`: 640 ms). Text is only ever appended |
| Timestamps | token, word, segment, in steps of 40 ms |
| End of turn | `en-es-it-pt` and `en-ru-uk`, through `transcribe_turn_run` |
| Vocabulary | `transcribe_run_params::vocabulary`, offline and in streams |
| Threads | a stream runs on the calling thread alone, whatever `n_threads` says: ggml's idle threads would spin from one chunk to the next. Offline: `n_threads`, or at most 4 when it is 0 |
| Length | any: over 35 s, offline audio runs in pieces cut at pauses |

## Make a file

```bash
uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
    TelegramMessenger/TinyASR --variant tinyasr-en-es-it-pt --variant tinyasr-fr-de
uv run scripts/quantize-all.py models/tinyasr-fr-de/tinyasr-fr-de-F32.gguf
```

On x86-64 with AVX2, ggml has repacked kernels for Q4_K and Q4_0 but not for
Q8_0, so `Q4_K_M` is the one to try first for speed.

## Turn it on in FreeSpeech

The Rust crate `transcribe-cpp` builds every family by default, this one
included; a build with `minimal-multilingual` needs
`TRANSCRIBE_MODELS="parakeet;granite;qwen3_asr;tinyasr"` instead. Then:

1. put `tinyasr-<pack>-<quant>.gguf` in its models folder, where it finds GGUF
   files by itself and reads their languages;
2. set this model's own backend to CPU. With a GPU accelerator chosen for all
   models and no override, the load is refused with `TRANSCRIBE_ERR_BACKEND`;
3. choose one language of the pack. The app already turns "auto" into a concrete
   language for models that cannot detect one.

FreeSpeech takes the library from the fork's `main`, so all this holds only
once this branch is there and its lock file has moved.

## Turn it on in Noodle

Noodle opens the library at run time, and `transcribe_open`,
`transcribe_run`, `transcribe_stream_*` work unchanged: the public header did
not change, so its struct sizes did not either. Load with
`TRANSCRIBE_BACKEND_CPU` and name one language.

For the end of a sentence, note that this head scores a clip, not a stream:
`transcribe_turn_get_info` reports `frame_samples == 0` and
`transcribe_turn_stream_feed` is `TRANSCRIBE_ERR_NOT_IMPLEMENTED`. Keep the audio
of the current turn (at most 30 s is read) and call `transcribe_turn_run` when
the speech gate has heard 0.24 s of silence, and once more at 0.48 s if the
answer was no; 0.5 is the makers' threshold. Each call transcribes the clip
again, up to 30 s of it, so it costs far more than a streaming step.

The general rule of `include/transcribe.h` is one run or one active stream per
loaded model at a time. A second load of the file for the turn alone keeps to
it, and is the only way to ask from another thread; it also gives the head a
language of its own. Asking the streaming model itself, between two feeds and on
the same thread, goes beyond the rule. This family keeps its stream in the
session, so it should hold, but nothing has tested it.

The turn API names no language: the head listens in the language this load of
the model last transcribed or streamed, and in the pack's first until then. A
second load kept for the turn alone therefore has to be told once, by a
`transcribe_stream_begin` and `transcribe_stream_reset` with the language set.

## Not here

`tinylid` (which language is spoken: `ecapa_tdnn` does that in this library),
`tinypar` (paragraphs), beam search, the makers' second pass that rewrites a
sentence once it has ended, GPU, and their packed INT4 files.
