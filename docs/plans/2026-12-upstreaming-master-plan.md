# Upstreaming Master Plan — transcribe.cpp Fork & ggml (llama.cpp)

| Field | Value |
|---|---|
| Created / Last verified | `2026-12-26` |
| Status | `Active / Evolving Plan` |
| Fork HEAD verified | `NairoDorian/transcribe.cpp` `main` @ `60a7c1af` (`ggml v1.3.0` `1b7fc2e9`) |
| Upstream HEAD verified | `handy-computer/transcribe.cpp` `main` @ `fcdf11ce` (`v0.6.0`, `2026-12-07`; upstream `ggml/UPSTREAM` @ `2ca32666`) |
| `ggml-org/llama.cpp` contributor status | **1 open PR (`#33456`, stale `mtmd` PR — user decided to close it for another time), 0 merged PRs** -> closing `#33456` immediately opens **1 PR slot**; merging PR #1 (`A-1`) permanently lifts the 1-open-PR cap |
| Related local docs | [`docs/fork/README.md`](../fork/README.md), [`docs/fork/changelog.md`](../fork/changelog.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md), [`docs/porting/families/confucius4_r2t2.md`](../porting/families/confucius4_r2t2.md) |

> **Living-plan protocol.** This document is the single source of truth for moving improvements from `NairoDorian/transcribe.cpp` into `handy-computer/transcribe.cpp` and `ggml-org/llama.cpp` (which syncs into `ggml-org/ggml` per `ggml-org/ggml#1312`).
>
> **Hard safety rules for every future agent:**
> 1. **Never** run `git commit`, `git push`, `gh pr create/edit/close/comment/review`, or `gh issue create/comment` without explicit per-action confirmation from the human owner.
> 2. **Never** write AI-generated PR descriptions, issue reports, commit messages, or reviewer replies for `handy-computer/transcribe.cpp` (explicitly prohibited by `CONTRIBUTING.md`).
> 3. **Never** violate `ggml-org/llama.cpp`'s anti-spam rules (especially the **1-open-PR limit** while `#33456` is open, and the ban on unsolicited code reviews or test dumps on other people's PRs).
> 4. Always re-verify live `upstream/main`, target PR state, and duplicate PR searches before starting any item.
> 5. Update status checkboxes (`[ ]` pending, `[~]` in progress, `[x]` merged/done, `[-]` deferred/dropped/fork-only), the **Progress Log**, and the **Decision Log** after every milestone.

---

## 1. Strict Compliance Rules (Side-by-Side Matrix)

| Dimension | `handy-computer/transcribe.cpp` (`CONTRIBUTING.md`) | `ggml-org/llama.cpp` (`CONTRIBUTING.md`, `AGENTS.md`, PR template) |
|---|---|---|
| **Violation risk** | PR rejected / closed | **Account ban** |
| **Open PR limit** | Practical: 1-2 small PRs at a time (`cjpais` has an active open queue) | **Hard limit: 1 open PR total** for contributors with 0 merged PRs (drafts count — do NOT bypass with drafts). Check `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. Currently blocked by **`#33456`** (`DIRTY`, stale since `2026-12-12`). |
| **AI policy** | AI-assisted code/docs allowed if human-driven, manually reviewed, and disclosed in PR. **Forbidden:** AI-written PR descriptions, issue reports, commit messages, discussions, or replies to reviewers. No automated commits/PRs. | AI-assisted code allowed; human is 100% responsible. Commit trailer: `Assisted-by: <assistant>` (NEVER `Co-authored-by:`). PR template `AI usage disclosure` must be filled truthfully (never delete Requirements section). Per `skills/code-review/SKILL.md`, agents must **NEVER** write or help write a PR comment, review comment, or reviewer reply (private review notes only). |
| **Anti-spam & duplicate checks** | Check all open PRs before duplicating work (cf. `#307` closed in favor of `#283`) | Mandatory duplicate search (`gh pr list`, `gh search issues`) **plus** prior review context (`git log -n 20 -- <file>`, `git blame` on touched lines, read recent PR reviews) before coding; fail-closed if duplicate. **No unsolicited code reviews** on others' PRs. **No unsolicited test/bench reports** unless proving a concrete bug introduced by that PR. No rapid-fire multi-PR bursts. No low-value busywork PRs. |
| **Scope discipline** | **1 isolated logical change per PR.** Never bundle 2-4 optimizations or bugs. | **1 logical change per PR.** Features start as an issue first. Split model + server, model + non-CPU backend, Jinja, and perf/memory follow-ups. **No model-specific CLI args** in `common/arg.cpp` or `convert_*.py`. |
| **GGML changes** | **No `ggml` patches** unless extraordinary necessity. Push to `ggml-org/llama.cpp` first (`ggml-org/ggml#1312`). | New `ggml_type` requires HF model conversion, perplexity + KL divergence vs FP16/BF16, and CPU `llama-bench` vs similar-size types. **Security (blocking):** bound all GGUF metadata, string/array lengths, and tensor dims (check overflow BEFORE padding/alignment math). |
| **Env vars & defaults** | Dislikes new env vars for perf wins (`#295`). Measure across multiple families to decide default-on vs off. | Keep minimal; do not add debug env vars unless requested (`#23762`). |
| **Repo scope / deps** | Slim library matching upstream models. Avoid third-party deps, extra headers, and app-specific heuristics (`#293`). | No new CLI tools without prior issue discussion. Never put backend-specific code into `llama_context` (`#25114`). |
| **Code style** | C-like plain C++, 4-space indent, same-line braces, `void * ptr`, ASCII comments, pinned `scripts/ci/clang-format.sh --check`, `tests/lint_teardown.cmake`. | Strictly ASCII code/comments (no em-dash, arrows, multiplication sign, ellipsis), concise ASD-STE100 comments, no mid-sentence line wraps. Read `skills/code-review/SKILL.md` in `llama.cpp` before pushing. |
| **Verification** | CPU support first. `ctest`, `clang-format.sh --check`, `lint_teardown.cmake`, paired `scripts/bench/ab.py` for perf, crisp minimal repro for bug fixes. Model ports require Stages 1-4 package + Gate A/B + `validate.py all --report`. | Local CI (`ci/README.md`). `test-backend-ops` on >= 2 backends + new test cases for modified ops. `llama-bench` and `llama-perplexity` across multiple models/slices (full raw output inside `<details>`, naming hardware & backend, no headline claims). |
| **Licensing & issues** | Open an issue first for new model ports; escalate license or semantic op questions to maintainer before coding. | Search existing issues/PRs first; large changes without prior issue discussion are likely to be rejected. |

---

## 2. Verified Audit of Previous PRs (`#287`-`#298`) & Issues (`#299`-`#301`)

Live upstream state checked `2026-12-25` (`handy-computer/transcribe.cpp` `main` @ `fcdf11ce`, `v0.6.0` released `2026-12-07`).

All 12 PRs `#287`-`#298` were opened by `NairoDorian` on `2026-11-29` against `af4ea6d4` (`v0.5.2`) in one burst.

| # | Type / State | Title | Diff / Base | `cjpais` Core Verdict (`2026-12-03`) | Failure / Stall Mode | Recommended Disposition |
|---|---|---|---|---|---|---|
| `#287` | PR **OPEN** | `perf(parakeet): GPU-resident TDT/RNN-T decoder on discrete GPUs, batched RNN-T joint, and streaming sync cleanup` | `+1617/-61`, 5 files, `dirty` | *(no comment yet)* | 3 changes bundled in one +1,617-line PR; stale base `af4ea6d4` | Decompose into 3 small PRs (**Track B-3.2**); close or refactor `#287` |
| `#288` | PR **CLOSED** | `perf(gpu): GraphArena reuse, causal-LM decode pipelining, flash Q/K/V view pass-through, and conformer flash probe` | 4 changes bundled | *"I can't just pull in four separate changes in one PR. It's definitely not how we typically do changes here"* | Bundled 4 independent GPU perf changes | Re-submit one tiny PR at a time with paired `ab.py` data (**Track B-3.3**) |
| `#289` | PR **OPEN** | `perf(cpu): pad Moonshine K/V caches per head and use direct depthwise conv on CPU` | `+302/-149`, 17 files, `unstable` | *"I would take the moonshine change, but right now I'm not really interested in the direct depth-wise change, so please either submit a new PR or refactor this existing one so it's just the moonshine change"* | 2 changes bundled (13 files are direct DW conv, 4 are Moonshine) | **Wave 1 #1 quick win:** strip 13 DW-conv files, keep 4 Moonshine files, rebase on `fcdf11ce` (**Track B-1.1**) |
| `#290` | PR **CLOSED** | `fix(encdec,medasr): re-upload cross-attention mask per step and fix MedASR n_threads + Vulkan FP16 overflow` | 3 bugs bundled | *"The only thing that is easily obvious and reproducible is MetASR, which we can certainly do, but it should be submitted independently. The other ones need further documentation and reproduction details"* | 3 bugs bundled; cross-attn mask lacked repro | **Wave 1 #2 & #3:** split MedASR into 2 tiny standalone PRs (**B-1.2a**, **B-1.2b**); hold cross-attn mask until minimal CTest repro exists (**B-2.2**) |
| `#291` | PR **OPEN** | `feat(qwen3_asr): Confucius4-R2T2 GGUF support and continuous streaming with KV/encoder prefix reuse` | `+9379/-345`, 60 files, `dirty` | *(no comment yet)* | Vendors `cJSON` for foreign `audiocpp` GGUF; missing Stages 1-4 contract; bundles 4 features; stale base; unconfirmed license | **Track C:** get license/design sign-off on `#299` first, drop `cJSON`, finish Stages 1-4, split into 3 PRs, close stale `#291` once started |
| `#292` | PR **CLOSED** | `feat(ggml,parakeet): add TQ1_G128 ternary quant type and Moondream Parakeet-Redux port` | `ggml` patch `0102` + port | *"I'm not accepting any PR that is making changes to GGML currently."* | Modifies vendored `ggml/` | Retire `0102` once `llama.cpp` `PTQ1_0` backend PRs land, then PR pure Parakeet-Redux (**Track A / B-4.2**) |
| `#293` | PR **CLOSED** | `feat(api,asr): add session/run language allowlist across Parakeet, Qwen3-ASR, Granite, Whisper, and SenseVoice` | API + alphabet files | *"outside the scope of this repo... adding the file for the language alphabet seems like a heuristic and not something that can be battle-tested and shipped"* | App-level policy / heuristic outside engine scope | **KEEP FORK-ONLY** |
| `#294` | PR **CLOSED** | `perf(backend,ggml): reclaim caller's idle CUDA pools and graph caches on allocation retry` | `ggml` patch `0101` | *"GGML patches are not being accepted, unless they're for extremely good reason and out of necessity... should be submitted to ggml or llama.cpp directly"* | Modifies vendored `ggml/` | Submit to `ggml-org/llama.cpp` after Gate #0 (**Track A-2**) |
| `#295` | PR **CLOSED** | `perf(parakeet): add opt-in CPU_REPACK weight layout (TRANSCRIBE_CPU_REPACK=1)` | Env-var-gated perf | *"should consider it broadly across all model families and probably not under an experimental feature or environment variable... needs measurement data"* | Opt-in env var; narrow single-family eval | Measure across all families and propose default-on/auto without env var (**Track B-3.5**) |
| `#296` | PR **CLOSED** | `perf(threads,ggml): reuse paused per-session CPU threadpools and yield barriers only when oversubscribed` | Threadpool + `ggml` `0104` | *"As stated before, no GGML patches"* | Bundles session pool reuse + `ggml` patch `0104` | **Split cleanly:** pure non-`ggml` paused session threadpool reuse (**P-21**, ~190 lines, zero `ggml` patches); do NOT submit `0104` as-is (`llama.cpp#29258`), only evaluate MSVC `YieldProcessor()` separately (**Track A-1**) |
| `#297` | PR **CLOSED** | `perf(ggml): enable CUDA flash-attn mask scan on padded decode windows and multi-row small-K MMVQ` | `ggml` patch `0103` | *"No GGML patches, they can be submitted upstream"* | Modifies vendored `ggml/` | Shared-mask part already merged (`llama.cpp#34597`); re-eval 2 remaining pieces per **Track A-3** |
| `#298` | PR **OPEN** | `build(windows,rust): embed UTF-8 manifest on MSVC executables and add persistent native cache in build.rs` | `+892/-7`, 10 files, `unstable` | *(no comment yet)* | Bundles tiny Windows UTF-8 manifest with `+772`-line `build.rs` cache | Split: submit tiny UTF-8 manifest first (**Track B-2.1**); discuss cache in an issue before PRing |
| `#299` | Issue **OPEN** | `Add support for Confucius4-R2T2 (Qwen3-ASR audio-LLM with native continuous streaming)` | Issue | *(no comment yet)* | Needs maintainer license + design sign-off | **Track C Phase C-0:** concise human comment citing `MODEL_LICENSE` clauses |
| `#300` | Issue **CLOSED** | `Add support for Moondream Parakeet-Redux 0.6B (ternary TQ1_G128 Parakeet TDT)` | Issue | *"I don't plan to support this ternary type until upstream GGML supports it"* | Blocked on upstream `ggml` ternary type | Unblocked once `llama.cpp` `PTQ1_0` backends merge & sync (**Track A / B-4.2**) |
| `#301` | PR **CLOSED** *(ref)* | `Support Kroko ASR XL English Offline` (by `patricksamuelevans`) | Third-party ref | Author closed `2026-12-21`: *"the weights license makes sharing GGUF conversions awkward"* | License friction + low priority | Context for why NetEase `MODEL_LICENSE` MUST be confirmed upfront in `#299` |

**Upstream queue note (`2026-12-25`):** `handy-computer/transcribe.cpp` currently has 43 open PRs. Maintainer bandwidth is tight — keep submissions tiny, self-contained, and spaced out.

### Open Upstream PR Overlap Guard (All 43 Open PRs Audited `2026-12-25`)

Do **not** open a PR that duplicates or collides with an active upstream PR (cf. `#307`, closed by `cjpais` with *"not sure why this was opened, could have collaborated on #283"*):

| Upstream PR | Owner / Updated | Title | Exact Verified Scope & Collision With Our Candidates |
|---|---|---|---|
| `#233` | `AliOsm` (`2026-10-26`) | `flash: keep conformer encoder attention on the GPU on CUDA and ROCm` | **DIRECT OVERLAP** with `#288`'s Conformer flash-attn probe (touches `canary`, `cohere`, `parakeet`, `sortformer`, `transcribe-flash-policy.*`) — do NOT duplicate! |
| `#230` | `cjpais` (`2026-10-25`) | `conformer: direct depthwise conv everywhere` | **DIRECT OVERLAP** with `#289`'s rejected DW-conv half |
| `#324` | `abdelkareemkobo` (`2026-12-08`) | `cohere: enable direct depthwise conv by default on CPU (11.2x faster DW conv)` | **DIRECT OVERLAP** with DW conv on `cohere` |
| `#332` | `keshavr7` (Dec 2026) | `Skip im2col for the 1x1 pre-encode convolutions` | Touches `src/conformer/conformer.{h,cpp}` (`build_pre_encode` 1x1 `conv3`/`conv6`) — no overlap with active candidates (`8e413fef` is already on `upstream/main`). |
| `#342` | `Ved-Padmawar` (Dec 2026) | `conformer: fix empty Parakeet Unified streaming output on CUDA` | Touches `src/conformer/conformer.cpp:914` (`is_chunked` clamp in `rel_pos_mhsa`) — no overlap with active candidates (`edaacaff` is already on `upstream/main`). |
| `#283` | `ZenAesthete` (`2026-12-14`) | `parakeet: write pointwise conv kernels 2-D in the converter` | Complements merged `#282` (`9284cbb8`); do NOT duplicate for Parakeet-Redux (`B-4.2`) |
| `#162` | `cjpais` (`2026-09-20`) | `reduce memory usage across models` | **DIRECT OVERLAP** with `ScratchReleaseGuard`, `cleanup_gpu()`, and steady-state KV-cache lifetime tweaks (`f69a7d2c`) — hold all cross-model memory PRs until `#162` lands or closes! |
| `#271` | `CheckPickerUpper` (`2026-11-26`) | `mel: pass the configured thread count through to feature extraction` | Touches ONLY `src/transcribe-mel.h`, `src/arch/gigaam/mel.h`, and caller `n_threads` pass-through. **Verified safe:** does NOT touch `transcribe-mel.cpp`, `transcribe-kaldi-fbank.*`, or SIMD/FFT internals — so **P-07**, **P-15**, and **P-17** have zero overlap; rebase **P-08** (`gigaam/mel.h`) and **P-16** (`transcribe-mel.h`) around `#271`. |
| `#276` | `cjpais` (`2026-11-26`) | `moonshine_streaming: keep committed text a prefix of the transcript` | Keep `#289` (`B-1.1`) strictly in K/V padding (`decoder.cpp`), never touching streaming prefix logic |
| `#239` | `mufradhossain` (`2026-10-30`) | `qwen3_asr: scale decode budget for dense-script languages` | Check before modifying `qwen3_asr` decode budget |
| `#216` | `cjpais` (`2026-10-16`) | `Ship LICENSE and NOTICE with every HF repo` | Aligns directly with Confucius4-R2T2 `MODEL_LICENSE` publication (`C-5`) |
| `#313`, `#327` | `shaba`, `jwijffels` (Dec 2026) | `gigaam` v4 streaming & `-Wformat-truncation` (`encoder.cpp`/`model.cpp`) | Neither touches `src/arch/gigaam/decoder.{h,cpp}` (**P-13** has zero overlap!) |
| `#330`, `#336` | `r-near`, `Virtuoso461` (Dec 2026) | `cohere_v2` Metal greedy decode + CUDA fused projections/mel overlap | **Verified safe:** NEITHER touches `src/arch/cohere_v2/align.{h,cpp}` (**P-09** has zero overlap with `#330`/`#336`, only a 1-line `n_threads` pass in `model.cpp`); wait on `#336` before adding `step_arena` to `cohere_v2` (**P-20**). |
| `#337` | `tim-mcdonnell` (Dec 2026) | `parakeet: apply vocabulary terms in the streaming RNN_T decoder` | Touches `decode_rnnt_greedy_streaming` (`decoder.{h,cpp}`, `model.cpp`, `parakeet.h`) — rebase **P-22d** and **P-23a** cleanly if `#337` merges first. |
| `#328` | `jwijffels` (Dec 2026) | `-Wformat on MingW - Update transcribe-log.h` | Check before warning cleanup PRs (`B-2.2`) |

### Six distilled lessons from `cjpais`
1. **One isolated change per PR.** Bundled PRs get closed or stalled regardless of quality.
2. **Zero `ggml` patches in `transcribe.cpp`.** Everything inside `ggml/` belongs in `ggml-org/llama.cpp`.
3. **Human-written PR prose only.** No AI-generated descriptions, comments, or commit messages.
4. **Data-driven defaults, not env vars.** Measure broadly across model families before proposing perf changes.
5. **Stay slim and faithful to upstream models.** App-level heuristics belong in FreeSpeech or the fork, not in `libtranscribe`.
6. **Attach crisp minimal repros** for every bug fix (`--threads 1` vs `8`, failing Vulkan clip, or failing CTest).

---

## 3. Track A — `ggml-org/llama.cpp` Plan (`ggml` Upstream — Patch-by-Patch & Kernel Audit)

> **GATE #0 — CLEAR FIRST (`llama.cpp#33456`):**
> - User decision (`2026-12-25`): **Close stale PR `#33456`** (`mtmd : Unlimited-SVG single 2048 view, chunked SAM global attention`, `DIRTY`, 0 reviews since `2026-12-12`) to defer it for another time and free `NairoDorian`'s **1 active PR slot** on `ggml-org/llama.cpp` (`0` merged PRs -> hard cap of 1 open PR total, drafts count).
> - **Remember:** All `ggml` PRs go to **`ggml-org/llama.cpp`**, NEVER directly to `ggml-org/ggml` (per `ggml-org/ggml#1312`).
> - **Grandmaster Slot Strategy (Win Merge #1 Fast to Lift the Cap!):**
>   1. **Zero-slot parallel prep (as soon as `#33456` is closed):** Open **2 concise upstream issues** (issues do NOT consume the 1-PR slot):
>      - **Issue A-2:** Design check for `ggml_backend_cuda_trim_pools` + `ggml_backend_cuda_clear_graph` (`0101`).
>      - **Issue A-4:** Live bug report for `ggml-metal` `kernel_flash_attn_ext_pad` OOB GPU read on permuted K/V views (`fa_aux.metal:174-175`).
>   2. **PR #1 in the single PR slot -> `A-1` (MSVC `ggml_thread_cpu_relax()`):** Literally ~6 lines in 1 file (`ggml/src/ggml-cpu/ggml-cpu.c`), 0 API controversy, 0 Linux/macOS impact, 100% locally verifiable on Windows MSVC (`cl.exe /Fa` assembly + Windows contention `llama-bench` + `test-backend-ops`). **Merging `A-1` permanently lifts the 1-open-PR new-contributor cap!**
>   3. **PR #2 (after `A-1` merges & Issue A-2 aligns on API):** `A-2` (`0101` CUDA pool trim / graph evict) with standalone `ggml` reproducer.
>
> Re-check command before any action: `gh pr list --repo ggml-org/llama.cpp --author @me --state all`

### Item A-1 (**PR #1 — Unlocks 1-PR Cap!**): MSVC `ggml_thread_cpu_relax()` (`ggml-cpu.c:539`) — `[ ]` Ready Once `#33456` Closes
- **Verified LIVE on `ggml-org/llama.cpp` `master` (`2026-12-25`):**
  - `ggml/src/ggml-cpu/ggml-cpu.c:478` ALREADY uses the correct MSVC guard `#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))` -> `_mm_pause()`, and `ggml/src/ggml-vulkan/ggml-vulkan-types.h:89` ALREADY uses `#if defined(_MSC_VER)` -> `YieldProcessor()`.
  - Yet 60 lines later, **`ggml/src/ggml-cpu/ggml-cpu.c:539`** checks only `#elif defined(__x86_64__)`, which MSVC never defines (`_M_AMD64` / `_M_IX86` / `_M_ARM64` / `_M_ARM64EC`). Consequently, `ggml_thread_cpu_relax()` compiles to an **empty no-op `{;}` on every Windows MSVC build**, turning both `ggml_barrier` (`:616`) and `ggml_graph_compute_poll_for_work` (`:3419`) into unthrottled spin loops!
  - **Duplicate check (`2026-12-25`):** **0 open PRs, 0 open issues** (`#17784` added `ggml_thread_cpu_relax` in Dec 2025 and simply omitted MSVC macros).
- **Exact clean scope (~4 lines in 1 file: `ggml/src/ggml-cpu/ggml-cpu.c`, 0 new `#include`s):**
  - Verified live on `llama.cpp` `master`: `ggml-cpu.c:105-110` ALREADY has `#if defined(_WIN32)` -> `#include <windows.h>`!
  - Adding `#elif defined(_MSC_VER)` -> `YieldProcessor();` at line 543 requires **zero new headers**, matches `ggml-vulkan-types.h:89`, and fixes **MSVC x64, x86, ARM64, and ARM64EC** in one branch.
  - **Do NOT bundle `0104` (barrier yield) here!** `llama.cpp#29258` (`CLOSED 2026-09-22` by `joweeba`) proved per-pool `n_threads > n_cpus` misses multi-pool oversubscription and regressed uncontended M4 Pro `pp128` by `-2.2%..-3.1%`. Keep `0104` fork-only unless redesigned later with a process-wide active-thread counter.
- **Verification required before opening PR #1:**
  - Inspect MSVC `cl.exe /Fa` assembly confirming `pause` is emitted in `ggml_barrier` and `ggml_graph_compute_poll_for_work` (vs tight spin before).
  - Run `test-backend-ops` on `CPU` + `CUDA0` and interleaved Windows MSVC `llama-bench` (both uncontended and multi-process contended; full raw output in `<details>`).
  - Strictly ASCII comments; `Assisted-by:` trailer if AI-assisted; human-filled PR template.

### Item A-2 (**Issue Now -> PR #2 After A-1 Merges**): `0101` CUDA Pool Trim & Graph Evict — `[ ]` Best Feature PR for `llama.cpp`
- **Verified LIVE on `ggml-org/llama.cpp` `master` (`2026-12-25`):**
  - `ggml_cuda_lock_counter` exists at `ggml-cuda.cu:1030`, and **zero** `trim_pools` or `clear_graph` APIs exist.
  - What `patches/ggml/0101-export-cuda-pool-trim-and-graph-evict.patch` adds:
    - `ggml_backend_cuda_trim_pools(ggml_backend_t)`: waits on `ggml_cuda_lock` / `ggml_cuda_lock_counter == 0` (preventing CUDA error 900 during concurrent graph capture on another thread), calls `pool->clear()` across all device/stream pools (unmapping unused VMM tail above `used_mapped` with ROCm/HIP `mappings` reverse-order bookkeeping), and clears `cuda_graphs`.
    - `ggml_backend_cuda_clear_graph(ggml_backend_t, const ggml_cgraph *)`: drops one cached compiled graph entry by `graph->nodes[0]`.
    - Exports both via `ggml_backend_cuda_reg_get_proc_address`.
- **Primary-source maintainer constraints & live neighbor issues/PRs:**
  - `llama.cpp#25114` (`CLOSED 2026-06-29`): `am17an` rejected backend-specific calls in `llama_context` -> keep **100% inside `ggml`**.
  - `llama.cpp#33363` (`OPEN`, `2026-12-13`): `am17an` requires indisputable standalone reproduction for CUDA-graph invalidation.
  - `llama.cpp#22193` (`OPEN`, `2026-07-13`): legacy-pool OOM partial eviction (complementary, not duplicate of mid-process idle VMM trim).
  - `llama.cpp#31974` (`OPEN`, `2026-12-17`): `server: CUDA VMM-pool OOM during prompt processing aborts the process` (`brianosaurus` working on returning `GGML_STATUS_ALLOC_FAILED` in MMQ — complementary to explicit idle-pool trimming).
- **CRITICAL AUDIT CATCH IN OUR OWN `0101` PATCH (Fix Before Upstream PR!):**
  - In `patches/ggml/0101`, `ggml_backend_cuda_clear_graph` calls `cuda_ctx->cuda_graphs.erase(graph_key)` **WITHOUT acquiring `ggml_cuda_lock` / waiting for `ggml_cuda_lock_counter == 0` and without syncing** — even though `ggml_backend_cuda_trim_pools` right above it takes that exact guard to prevent CUDA error 900 during concurrent capture!
  - Furthermore, `ggml-cuda.cu:914-931` on `llama.cpp` `master` ALREADY sweeps and evicts graphs unused for >= 10 s automatically, and `trim_pools` already clears `cuda_graphs`.
- **Action plan:**
  - [ ] **Step 1 (0 PR slots):** Open a concise `llama.cpp` issue leading with **`ggml_backend_cuda_trim_pools`** (the genuine missing VMM high-water tail unmap + `ggml_cuda_lock` guard), asking whether maintainers prefer a CUDA proc-address API or a generic `ggml_backend_trim` hook, and whether `ggml_backend_cuda_clear_graph` is even desired separately (and if yes, add the `ggml_cuda_lock` + sync guard to `clear_graph` too!).
  - [ ] **Step 2 (after `A-1` merges & issue feedback):** Build a **standalone `ggml` reproducer** (no `transcribe.cpp`!) showing two CUDA contexts hitting VMM high-water VRAM OOM without trim vs succeeding cleanly with trim, plus a `USE_CUDA_GRAPH` recapture & concurrent-capture test (`ggml_cuda_lock_counter`). Run `test-backend-ops` on `CPU` + `CUDA0` and verify HIP `#ifdef` hygiene.

### Item A-3 (`0103` Remainder — Split & Re-Evaluated Live `2026-12-25`)
- **Already merged upstream:** `llama.cpp#34597` (`MERGED 2026-12-16`, in `ggml v1.3.0`) already implemented shared-mask (`mask->ne[3] == 1`) indexing via `uint3 ne33` + `fastmodulo`.
- **A-3a (`fattn-common.cuh:923` + `fattn.cu`: `ne31_max` row clamp + decode-window `scan_mask`):** `[ ]` **Still missing on `master`; split into 2 checks!**
  - **Part 1 (pure safety/correctness):** Passing `ne31_max = (int) Q->ne[1]` into `flash_attn_mask_to_KV_max` so `mask->ne[1] >= Q->ne[1]` (rather than requiring `mask->ne[1] >= ntiles_x * ncols1`) never reads past `mask`'s rows when `Q->ne[1]` is not a multiple of `ncols1`.
  - **Part 2 (decode `scan_mask` opt — HIGH REGRESSION RISK):** Adding `(Q->ne[1] <= ncols1 && n_kv_cols >= 2*FATTN_KQ_STRIDE)` triggers an extra `flash_attn_mask_to_KV_max` kernel launch on **every single-token decode step** of normal unpadded LLMs. **Gate:** benchmark `llama-bench` (`tg128`, `pp512`, multiple ctx sizes) on normal unpadded LLMs + padded-KV workload. **Drop Part 2 if unpadded `tg128` regresses** unless gated cleanly on a mask property.
- **A-3b (`mmvq.cu`: small-K multi-row):** `[-]` **SUPERSEDED BY OPEN `llama.cpp#34747` (`2026-12-15`)!**
  - Verified live `2026-12-25`: `KhaoticMind` opened **`llama.cpp#34747`** (`CUDA: use one warp per row in small-K MMVQ`, `+266/-34` in `mmvq.cu` + `test-backend-ops`, `+11%..+133%` on small-K `K <= 2048` projections, `+4.6–5.9%` `tg128`).
  - Also `JohannesGaessler` previously rejected ad-hoc `nrows_x >= 2048` branches (`#30858`, preferring `mmvq_parameter_table_id` as in merged `#31268`).
  - **Action:** Do **NOT** open a duplicate MMVQ PR and do **NOT** post unsolicited comments on `#34747`. Track `#34747` passively; once it merges and syncs into `ggml`, drop the `mmvq.cu` hunk from `0103`!

### Item A-4 (**NEW — Live Bug Issue, 0 PR Slots!**): `ggml-metal` `kernel_flash_attn_ext_pad` OOB Read on Permuted K/V Views — `[ ]`
- **Verified LIVE on `ggml-org/llama.cpp` `master` (`ggml/src/ggml-metal/kernels/fa_aux.metal:174-175`, `2026-12-25`):**
  ```metal
  const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
  const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;
  ```
- **Root cause:** When `has_rows == false`, `ne11 % 32 != 0` (`has_kvpad == true`), and `K`/`V` are permuted non-contiguous views `[head_dim, T, n_heads]` from `[head_dim, n_heads, T]` (so `nb12 = row_bytes < nb11 = n_heads * row_bytes`), `kernel_flash_attn_ext_pad` copies `nb_k = args.nb11` bytes from `k_src = k + nb11*(ic0+i1) + nb12*i2`. At the last row (`ic0 + i1 == ne11 - 1`) and head `i2 > 0`, this **reads `(n_heads - 1) * row_bytes` past the end of the Metal buffer** (and `ggml_metal_op_flash_attn_ext_extra_pad` at `ggml-metal-ops.cpp:3542` also over-allocates scratch by `n_heads`x).
- **Duplicate check (`2026-12-25`):** **0 open PRs, 0 open issues.**
- **Action:** File a crisp, minimal **bug issue** on `ggml-org/llama.cpp` with the exact file/lines, stride math, and a minimal `test-backend-ops` test shape. **Do NOT open a Metal PR from Windows without running `test-backend-ops -b Metal` on Apple Silicon hardware** (only turn into a PR if tested on a Mac). Once fixed upstream, `transcribe.cpp` can also drop the `ggml_cont` workaround in `qwen3_asr/encoder.cpp` and `granite_nar/decoder.cpp` (**P-18**)!

### Item A-5 (`0102` `TQ1_G128`, 77 KB) — `[ ]` Retire & Migrate to Upstream `GGML_TYPE_PTQ1_0 = 143`
- **Primary-source verification (`ggml/src/ggml-common.h:293-316`, `ggml/src/ggml-quants.c:2498-2744`):**
  - Upstream `llama.cpp#29672` (`MERGED 2026-12-14`, in `ggml v1.3.0`) added `GGML_TYPE_PTQ1_0 = 143` (`28 B/128`, `1.75 bpw`) — **bit-for-bit identical** per 128-element group to `TQ1_G128`.
  - **Also verified live (`2026-12-25`):** `ggml/src/ggml-cpu/arch/x86/quants.c:752` on `llama.cpp` `master` **already ships AVX2 `ggml_vec_dot_q2_0_q8_0`** (plus `#26348` VNNI merged `2026-11-15`) — so do **NOT** submit the `Q2_0` AVX2 hunk from `0102` either!
- **Passively track these active `llama.cpp` PRs (NO unsolicited reviews or test dumps!):**
  - [ ] `llama.cpp#29676` — `cuda: add PTQ1_0 support` (`bri-prism`, updated `2026-12-23`)
  - [ ] `llama.cpp#34758` — `vulkan: add PTQ1_0 support` (`Anjielon`, updated `2026-12-15`)
  - [ ] `llama.cpp#35395` — `ggml-cpu : add x86 AVX2/AVX-512 PTQ1_0 vec_dot` (`flufy3d`, updated `2026-12-21`)
  - [ ] `llama.cpp#35410` — `ggml-cpu : add NEON vec_dot for PTQ1_0 x Q8_0` (`sunraj-patel`, updated `2026-12-21`)
  - [ ] `llama.cpp#34286` — `cuda : fuse broadcast unary-mul for silu, sigmoid, and softplus` (auto-fuses Conformer GLU `gate * sigmoid(value)` on CUDA once synced!)
- **Migration once `PTQ1_0` backends merge into `ggml`:**
  - [ ] Add lossless `TQ1_G128` -> `PTQ1_0` / direct HF-to-`PTQ1_0` conversion in `transcribe-fork`.
  - [ ] Delete `patches/ggml/0102-tq1_g128-ternary.patch` and verify Parakeet-Redux parity on CPU + CUDA + Vulkan.
  - [ ] Proceed to **Track B-4.2** (upstream Parakeet-Redux PR with zero `ggml` patches, clearing Issue `#300`).

### Item A-6 (`0104` Barrier Yield & `0105` Vulkan UMA `eHostCached`) — `[-]` Hold / Keep Fork-Only
- **`0104`:** Do NOT submit (`llama.cpp#29258` closed by `joweeba` for multi-pool blindness + `-2.2%..-3.1%` M4 `pp128` regression).
- **`0105`:** Duplicate of open `llama.cpp#23762` (`0cc4m` pushed back on global UMA `eHostCached` pending multi-iGPU read + compute benchmarks). Do NOT submit or post unsolicited comments on `#23762`.

### Provenance Note on Upstream `transcribe.cpp`'s Own `ggml` Patches (`0002`–`0006`)
- `patches/ggml/0002`–`0006` (`0002` backend reg filter, `0003` Metal mapped-buffer NULL check, `0004` x86 OS XCR0 XSAVE check, `0005` Vulkan keep physical devices, `0006` device UUID) are **`handy-computer/transcribe.cpp`'s own patches** (authored by `cjpais` / `joweeba`), not our fork's code. Although `0003` (`ggml-metal.cpp:821`) and `0004` (`cpu-feats.cpp:264`) are still un-upstreamed on `llama.cpp` `master`, **do NOT submit someone else's patches to `llama.cpp` without explicit coordination with `cjpais`**.

---

## 4. Track B — `handy-computer/transcribe.cpp` Upstreaming Plan

> **Pacing rule:** Submit **1-2 small, isolated PRs at a time**, written by hand in plain prose by the human owner. Do not open another batch until maintainers review the active pair.

### Wave 1 — `cjpais`-Pre-Approved Quick Wins (Start Immediately)

- [ ] **B-1.1 — Refactor Open PR `#289`: Moonshine K/V Cache Padding ONLY**
  - **Why first:** `cjpais` explicitly wrote on `2026-12-03`: *"I would take the moonshine change... please either submit a new PR or refactor this existing one so it's just the moonshine change"*.
  - **Scope (4 files only):** `src/arch/moonshine/decoder.cpp`, `src/arch/moonshine/model.cpp`, `src/arch/moonshine/moonshine.h`, `src/arch/moonshine_streaming/decoder.cpp`.
  - **Remove (13 DW-conv files):** `canary/encoder.cpp`, `funasr_nano/*`, `granite/*`, `sensevoice/*`, `conformer/conformer.cpp`, `sanm/*`.
  - **CRITICAL REBASE TRAP (EXACT SHA VERIFIED):** Do **NOT** copy Moonshine files from fork `HEAD` (which mixes in fork-only `GraphArena` + `cross_mask`) AND do **NOT** cherry-pick `#289`'s tip `d0db252d` (which is the **REJECTED** 13-file DW-conv commit!). PR `#289`'s branch already has Moonshine cleanly isolated in the parent commit **`752f1ee6`** (`752f1ee6e50c93f3b6ddfbf3c8defcde4ca96148`, exact 4 files, `+175/-111`). Refactoring `#289` is literally:
    ```bash
    git rebase --onto upstream/main 752f1ee6~1 752f1ee6
    ```
    Upstream only touched Moonshine via `#316` (`60f6f859`, `metadata_only`) between `af4ea6d4` and `fcdf11ce`, so this rebase is nearly conflict-free. Do NOT touch `moonshine_streaming/model.cpp` (keeps clear of open `#276`).
  - **Verify & reply:** Run `scripts/ci/clang-format.sh --check`, `lint_teardown.cmake`, `ctest`, CPU + CUDA byte-exact transcript parity, and paired `scripts/bench/ab.py` measurements (`docs/fork/README.md` cites 2.3x CPU / 1.6x CUDA Moonshine decode, 12-20% streaming decode). Reply briefly in plain human prose on `#289` noting it is now Moonshine-only as requested.

- [ ] **B-1.2a — New Tiny PR (from Closed `#290`): MedASR Single-Run `n_threads` Fix (Verified 1-Line Fix!)**
  - **Why:** `cjpais` explicitly wrote on `#290`: *"The only thing that is easily obvious and reproducible is MetASR, which we can certainly do, but it should be submitted independently."*
  - **Verified exact upstream bug (`upstream/main:src/arch/medasr/model.cpp:834`):** `run_batch()` already calls `transcribe::configure_sched_n_threads(gc->sched, gc->n_threads);` with the comment *"matching single-shot through the scheduler"*, yet single-shot `run()` omitted that exact 1-line call!
  - **Scope (literally 1 line in `src/arch/medasr/model.cpp`):** Add `transcribe::configure_sched_n_threads(gc->sched, gc->n_threads);` before `ggml_backend_sched_graph_compute` in `run()`. Do **NOT** mix in `cleanup_gpu()` (collides with `#162`) or `encoder.cpp`.
  - **Repro (before/after):** `transcribe-cli` MedASR encode timing with `--threads 1` vs `--threads 2` vs `--threads 8` (identical before fix; scales after fix) + identical transcript.

- [ ] **B-1.2b — Separate Tiny PR (after B-1.2a merges, or paired separately): MedASR Vulkan `NV_coopmat2` FP16 Overflow**
  - **Scope (`src/arch/medasr/encoder.cpp` + tiny `backend_name` pass in `model.cpp`):** Force `GGML_PREC_F32` when `is_vulkan` and apply exact power-of-two `1/256` / `256` rescaling around `dense1_w` so `NV_coopmat2`'s internal F32->F16 conversion cannot saturate at 65504.
  - **Repro (before/after):** Exact MedASR clip on RTX 4070 Vulkan producing empty/NaN output before fix vs matching CPU transcript after fix. Verify CPU/CUDA unchanged.

### Wave 2 — Clean Standalone Fixes & Build Hygiene

- [ ] **B-2.1 — Split Open PR `#298`: Windows MSVC UTF-8 Manifest ONLY First**
  - **Verified exact commit already isolated on `#298`'s branch:** PR `#298` has 2 clean commits: **`c4ea6b38`** (`build(windows): embed UTF-8 active code page manifest in executables`, 8 tiny files, `+85/-0`) and `fb57b8b7` (`build(rust): persistent out-of-tree native build cache`, `+806/-7`). Refactoring `#298` to UTF-8 manifest ONLY is literally `git rebase --onto upstream/main c4ea6b38~1 c4ea6b38` + a Windows non-ASCII path repro!
  - Defer `fb57b8b7` (`bindings/rust/sys/build.rs` cache); open a brief issue first to ask if `cjpais` wants that cache complexity upstreamed before rewriting it.

- [ ] **B-2.2 — Individual Audit Bugfixes (1 Bug = 1 PR, Each With Minimal Repro Test)**
  - `[-]` ~~Conformer `rel_shift` diagonal view (`edaacaff`)~~ & ~~`conv2`/`conv5` double `pad_causal` (`8e413fef`)~~ — **VERIFIED ALREADY FIXED ON `upstream/main` (0 diff!)**; removed from queue.
  - [ ] **Batched enc-dec cross-attention mask re-upload** (from closed `#290`): **Verified nuance:** `upstream/main:src/arch/whisper/model.cpp:2392` **ALREADY re-uploads `step_db.cross_mask_in` on every step** in single-shot decode (explaining why `cjpais` could not reproduce it in `#290`!). Only the **batched** enc-dec loops (`canary`, `cohere`, `moonshine`, `moonshine_streaming`) upload `sb.cross_mask_in` once outside the step loop (and they do call `ggml_set_input`). **Do NOT submit** unless a minimal standalone CTest proves `ggml_gallocr` actually clobbers `sb.cross_mask_in` on `upstream/main`.
  - [ ] **Compiler warning cleanups (subset of `3deea72e` actually live on `upstream/main`):** Only `src/arch/canary_qwen/model.cpp` (unused `t_prefill_us`), `src/arch/voxtral_realtime/decoder.cpp` (1 unused local), and `tests/api_smoke.c` (MSVC C4312 `uintptr_t` casts) exist on `upstream/main` (`transcribe-rnnoise.cpp` and `gigaam/decoder.cpp` in `3deea72e` were fork-only). Check open `#327` and `#328` first.

- [ ] **B-2.3 — Optional Non-`src/` Tooling & Build Hygiene PRs (Ask First or Submit After Wave 1/2)**
  - [ ] **`scripts/bench/ab.py`** (286 lines): interleaved paired A/B benchmark script (`upstream/main` currently only has `compare.py`, `memory.py`, `run.py` — no interleaved A/B harness). Very useful alongside our Wave 3 perf PRs!
  - [ ] **`CMakePresets.json` (`android-arm64`) + `cmake/toolchains/host-msvc.cmake`** (Android arm64 runtime-dispatched CPU + Vulkan build preset) — ask in a brief issue first if upstream wants Android presets.
  - [ ] **`src/third_party/miniz` (`3.1.2` bump, `+15/-15`)** — tiny clean vendored dep update (check no open PR duplicates it first).

### Wave 3 — Atomic Performance PR Catalog (29 Verified Pure-C++ PRs across `P-02`–`P-25`: Zero `ggml` Patches, Zero New Env Vars)

Audited across **all 153 changed files** (`upstream/main..HEAD` in `src/` & `include/`) and **all 95 non-merge commits**, and cross-checked directly against `upstream/main`'s vendored `ggml` (`2ca32666`). Every multi-idea fork commit (`1f6df3c4`, `3065929e`, `33b4f56e`, `dc9ca65b`, `#287`, `#288`, `#296`) is decomposed below into **29 verified atomic, independently mergeable PRs** (`10` Tier 1 + `10` Tier 2 + `9` Tier 3) ranked by **Impact ÷ Review Friction (LOC)**.

**Mandatory rules for EVERY performance PR in Wave 3:**
1. **1 single optimization per PR** — never bundle two rows below, even when they touch the same file.
2. **Zero `ggml` patches** — all 29 PRs below run cleanly on pristine upstream `ggml`.
3. **Zero new env vars** (`cjpais`'s `#295` rule) — strip fork kill-switches (`TRANSCRIBE_RNNT_BATCH_W`, `TRANSCRIBE_STEP_PIPELINE`, `TRANSCRIBE_PARAKEET_DEVICE_*`, `TRANSCRIBE_NO_CPU_REPACK`, `TRANSCRIBE_PERF_DEBUG`) before submitting.
4. **Paired benchmarks only** — run interleaved `uv run scripts/bench/ab.py` on clean `upstream/main` vs PR branch (never back-to-back runs), plus byte-exact transcript parity on CPU first (and CUDA/Vulkan/Metal where applicable), `scripts/ci/clang-format.sh --check`, `cmake -DSRC_DIR=src -P tests/lint_teardown.cmake`, and `ctest`.
5. **Pacing** — keep at most **1-2 PRs open** at a time; start with Tier 1's 1-file quick wins to build review trust before opening Tier 2/3.

#### Tier 1 — Ultra-Small, Bit-Exact Quick Wins (1-3 Files, ~5-45 Lines Each)

Every item in Tier 1 is trivial to review in under 3 minutes, provably/measurably bit-exact, and completely free of `ggml` patches, env vars, and open-PR collisions:

| ID | Status | Atomic PR Scope | Exact Files | Est. Diff | Measured Gain | Source Commit(s) | Exact Extraction / Safety Notes |
|---|---|---|---|---|---|---|---|
| **P-01** | `[-]` | ~~Conformer GLU contiguous `ggml_sigmoid`~~ **(OBSOLETE — DROPPED!)** | `src/conformer/conformer.cpp` | `—` | **DO NOT SUBMIT!** Verified `upstream/main`'s `ggml` (`2ca32666`, after `llama.cpp#29781`) ALREADY supports strided CUDA `GGML_UNARY_OP_SIGMOID`! Running `ggml_sigmoid` on full `2*d_model` now does **2x wasted work** and would block `llama.cpp#34286`'s CUDA `sigmoid*mul` fusion. *(Also revert this old `c20c4bfa` workaround in our fork later!)* | `c20c4bfa` | Verified live on `upstream/main:ggml/src/ggml-cuda/ggml-cuda.cu:6420-6438`. |
| **P-02** | `[ ]` | **Parakeet streaming: skip mel when no chunk is emittable** | `src/arch/parakeet/model.cpp` (1 file) | `+34/-3` | **11.19x faster streaming mel** (`773.7 -> 69.1 ms`, `-704 ms` on 29.3s clip; `-7.1%` total), **0 changed arithmetic** | `16f579bc` | `upstream/main:src/transcribe-mel.h:174` **already ships `n_frames_for()`**! Cherry-pick ONLY the `parakeet/model.cpp` hunk (ignore `16f579bc`'s 12 other files). |
| **P-03** | `[ ]` | **Parakeet streaming: 1 `ggml_backend_synchronize` for cache rotation** | `src/arch/parakeet/model.cpp` (1 file) | `+15/-6` | **72 syncs/step -> 1 sync/step** (`3601 -> 1329 cudaStreamSynchronize` on `dots`), byte-identical | `4f6e328d` (+ `8a1978c8`) | Verified exact `ggml_backend_tensor_copy` loop at `upstream/main:src/arch/parakeet/model.cpp:2981-2988` and `ggml_backend_tensor_copy_async` exists in `upstream/main:ggml`. Fold in `8a1978c8`'s error-path sync (`if (i > 0) ggml_backend_synchronize(rot_be);`). |
| **P-04** | `[ ]` | **Parakeet `token_confidence`: prune inactive logits (`d < -30.0f`)** | `src/arch/parakeet/decoder.cpp`, `tests/` (2 files) | `+26/-16` (+ test) | **2.5x-5.2x faster confidence** (`15.9 -> 3.9 ms` `dots`, `4.7 -> 0.9 ms` Redux), `< 1e-6` exact match | `dc9ca65b` | Extract ONLY `token_confidence` + unit test from `parakeet_language_mask_unit.cpp` (into a small `parakeet_confidence_unit` or existing test). |
| **P-05** | `[ ]` | **Granite Shaw block attention cleanup** (also speeds up Granite 5 CTC!) | `src/granite_conformer/shaw_attn.cpp` (1 file) | `+30/-30` | **~5-9% faster CUDA encoder** (Granite 4.0/4.1 + Granite 5 CTC), byte-identical encoder dumps | `3065929e` | Single-file drop-in: direct K/V reads, skip contiguous pad copy, fold scale+mask into `ggml_soft_max_ext`. |
| **P-06** | `[ ]` | **Granite decode timer correctness fix** *(prereq for Granite decode benches)* | `src/arch/granite/model.cpp` (1 file) | `+6/-2` | Fixes `t_decode_us` omitting the entire token loop (`upstream/main:1263` stops after prefill: reported 155 ms vs real 431 ms) | `3065929e` | Pure 6-line fix; omit `TRANSCRIBE_PERF_DEBUG`. |
| **P-07** | `[ ]` | **Kaldi-Fbank: sum each mel band over nonzero span only** | `src/transcribe-kaldi-fbank.{h,cpp}` (2 files) | `+35/-1` | **2.0x faster Kaldi-Fbank** (SenseVoice, FunASR-Nano), byte-identical features | `1f6df3c4` | Verified ZERO overlap with `#271`. |
| **P-08** | `[ ]` | **GigaAM mel: sum each mel band over nonzero span only** | `src/arch/gigaam/mel.{h,cpp}` (2 files) | `+39/-8` | Faster no-BLAS GigaAM filterbank matmul, byte-identical features | `16f579bc` + `28a3f985` | Re-check `#271` first (touches `gigaam/mel.h` `+3/-2`); rebase cleanly if `#271` merges. |
| **P-09** | `[ ]` | **`cohere_v2`: parallelize CTC `log_softmax` alignment** | `src/arch/cohere_v2/{align.h,align.cpp,model.cpp}` (3 files) | `+40/-6` | Parallel host CTC alignment via `n_threads`, byte-identical | `309734eb` | **Drop `0105` Vulkan patch!** Verified ZERO overlap with `#330` and `#336` (neither touches `align.*`). |
| **P-10** | `[ ]` | **`qwen3_asr` (+ `granite` batched): skip redundant KV buffer clear before fresh prefill** | `src/arch/qwen3_asr/model.cpp` (1 file; or + `granite/model.cpp:1769`) | `+10/-6` | Eliminates **235 MB GPU memset** (`~0.9 ms` + sync) per repeated call in a session (`upstream/main:895` & `:1776`), byte-identical | `1ea28494` | **Verified 100% safe on `upstream/main`:** BOTH `kv_init` (`causal_lm.cpp:100`) and `kv_init_batched` (`causal_lm.cpp:187`) already zero `cache.buffer` once at allocation, and `-inf` masking guarantees stale finite rows have exact 0 softmax weight. |
| **P-11** | `[ ]` | **Default `GGML_CUDA_GRAPHS=ON` in CMake** *(prereq for `GraphArena`)* | `CMakeLists.txt`, `bindings/rust/sys/build.rs` (2 files) | `+7/-0` | **~15% faster CUDA autoregressive decode** across launch-bound decoders, byte-identical | `77895e09` | Verified `upstream/main:ggml/CMakeLists.txt:118` defaults `OFF`. Non-FORCE option so `-DGGML_CUDA_GRAPHS=OFF` and `GGML_CUDA_DISABLE_GRAPHS=1` still work. |

#### Tier 2 — Small, Single-Concept, High-Impact PRs (~60-350 Lines, 2-8 Files)

| ID | Status | Atomic PR Scope | Exact Files | Est. Diff | Measured Gain | Prereqs / Source | Exact Extraction / Safety Notes |
|---|---|---|---|---|---|---|---|
| **P-12** | `[ ]` | **Granite & Granite-NAR: dequantize `proj.query` once to F32 at load** | `src/transcribe-load-common.{h,cpp}`, `src/arch/{granite,granite_nar}/{projector.cpp,weights.h,model.cpp,*.h}` | `+95/-15` | Eliminates **the last CPU node on CUDA** for all K-quant Granite 4.0/4.1 (`Q4_K_M`/`Q5_K_M`/`Q6_K`), byte-identical | Independent (`3065929e` + `a13f2f45`) | Shared `load_common::make_f32_copy` / `F32Copy`; zero env vars. |
| **P-13** | `[ ]` | **GigaAM host decoder: transposed predictor/joint weights (`matvec_t_add` for no-BLAS)** | `src/arch/gigaam/decoder.{h,cpp}` (2 files) | `+135/-45` | **RE-BENCHMARK FIRST!** `upstream/main` ALREADY added `joint_argmax_span` + 8-acc `dot4_f32`; verify whether transposed `Wt` still beats `upstream/main`'s `dot4_f32` on no-BLAS Windows MSVC! | Independent (`1f6df3c4` + `3deea72e`) | Zero overlap with `#313` (v4 streaming) and `#327` (`encoder.cpp`/`model.cpp`). **Drop if `upstream/main`'s `dot4_f32` already matches it!** |
| **P-14** | `[ ]` | **Parakeet host CTC head: transposed weight layout (4 frames/pass)** | `src/arch/parakeet/decoder.{h,cpp}` (2 files) | `+65/-20` | **2.9x faster CTC projection**, byte-identical log-probs | Independent (`1f6df3c4` + `8a1978c8`) | Fold in `8a1978c8` `HostCtc::weight` cleanup; independent of TDT/RNN-T decoder PRs. |
| **P-15** | `[ ]` | **Frontend Part 1: SIMD power spectrum & filterbank dot** | `src/transcribe-spectrum-simd.h`, `src/transcribe-mel.cpp`, `src/transcribe-kaldi-fbank.cpp`, `tests/mel_unit.cpp` | `+310/-25` | AVX2+FMA / NEON / scalar power spectrum & mel filterbank dot across all models | After **P-07** (`da61d160` + `33b4f56e`) | Zero overlap with `#271` (does NOT touch `transcribe-mel.h`). |
| **P-16** | `[ ]` | **Frontend Part 2: precomputed half-size `RealFftPow2` + fused pow2 mel & threaded `KaldiFbank`** | `src/transcribe-fft-pow2.h`, `src/transcribe-mel.{h,cpp}`, `src/transcribe-kaldi-fbank.{h,cpp}`, `tests/mel_unit.cpp` | `+350/-200` | **1.57x-3.40x faster pow2 mel & Kaldi-Fbank** (Parakeet, Nemotron, FunASR-Nano, SenseVoice), byte-identical | After **P-15** (`33b4f56e` + `cdcd9c5e`) | Check `#271` before touching `transcribe-mel.h`. Can split `KaldiFbank` (~120 LOC) and `MelFrontend` fused pass (~230 LOC) into 2 separate PRs if reviewer prefers <250 LOC. |
| **P-17** | `[ ]` | **Frontend Part 3: radix-5 DFT (`dft5_real_f32`/`dft25_real_f32`) for `n_fft=400`** | `src/transcribe-mel.cpp`, `tests/mel_unit.cpp` (2 files) | `+120/-10` | **1.58x-2.63x faster `n_fft=400` mel** (Whisper, Qwen3-ASR, R2T2), byte-identical | Independent (`33b4f56e`) | 100% standalone pure math in `transcribe-mel.cpp`; zero overlap with `#271`, P-15, or P-16! |
| **P-18** | `[ ]` | **Flash attention: pass permuted `Q_att` as strided views (Metal-safe decoder sites ONLY)** | `src/transcribe-flash-policy.h`, `src/causal_lm/causal_lm.cpp`, `src/arch/{granite,canary,cohere,whisper,moonshine,moonshine_streaming}/decoder.cpp` | `+60/-25` | **1110 -> 30 CUDA D2D memcpys** (Granite 4.1 2B), 1 fewer copy/layer/step, byte-identical | Independent (`84c33bb5` MINUS K/V reverts!) | **MATHEMATICALLY PROVEN METAL GUARD:** `ggml-metal` `fa_aux.metal:174-175` (**Track A-4**) only pads `K`/`V`/`mask` (never `Q`), so decoder `Q_att` views are immune while permuted `K`/`V` in `qwen3_asr/encoder.cpp` and `granite_nar/decoder.cpp` trigger OOB reads! Keep `ggml_cont` on `K`/`V` until Track A-4 is fixed upstream. |
| **P-19** | `[ ]` | **`GraphArena` Part 1: helper + Granite & Qwen3-ASR step CUDA graph reuse** | `src/transcribe-backend.{h,cpp}`, `src/arch/{granite,qwen3_asr}/` | `+72/-15` | `cudaGraphInstantiate` `33 -> 3` (**-8.7 ms/call** Granite), `20 -> 2` (**-5.7 ms/call** Qwen3-ASR), byte-identical | After **P-11** (`824625c0`) | Pure host metadata arena (`GraphArena`); zero `ggml` changes; tiny 72-line PR. |
| **P-20** | `[ ]` | **`GraphArena` Part 2: extend to Canary, Cohere, Whisper, Moonshine** *(+ `cohere_v2` after `#336`)* | `src/arch/{canary,cohere,whisper,moonshine}/` | `+58/-12` | `cudaGraphInstantiate` `9-11 -> 1` (**-3.4 to -9.8 ms / 11 calls**), byte-identical | After **P-19** (`f154133e` + `ee534587`) | Include `compute_ctx_in_arena` guard from `ee534587` for Whisper; hold `cohere_v2` `step_arena` until `#336` resolves. |
| **P-21** | `[ ]` | **Paused persistent per-session CPU threadpools** *(pure non-`ggml` half of closed `#296`!)* | `src/transcribe-backend.{h,cpp}`, `src/transcribe-batch-util.{h,cpp}`, `src/transcribe-asr.cpp` | `+190/-15` | Cuts CPU spin on GPU fallback & idle Multi-STT sessions (**7.9s -> 1.5s** CPU time on 4 CUDA runs; Granite 5 CTC **2-6x faster** under load), bit-exact | Independent (`28a3f985` + `97820460` + `0c2a6b9a`) | **ZERO `ggml` patches!** Uses ONLY upstream `ggml_threadpool_new/free/pause` + `paused=true` via proc address. Completely divorced from rejected `0104`. |

#### Tier 3 — Larger Decomposed Architecture Upgrades (Strict Sub-PR DAG)

| ID | Status | Atomic PR Scope | Exact Files | Est. Diff | Measured Gain | Prereqs / Source | Exact Extraction / Safety Notes |
|---|---|---|---|---|---|---|---|
| **P-22a** | `[ ]` | **Parakeet CPU decoder 1/4: hoist `pred_proj` into `PredGraph` + 1-node `JointGraph`** | `src/arch/parakeet/decoder.{h,cpp}` | `+140/-90` | Computed once per emission; collapses 6 ggml nodes (6 barriers) to 1 `mul_mat` + host activation/bias, **100% F32-exact** | Independent (`dc9ca65b`) | Zero env vars. |
| **P-22b** | `[ ]` | **Parakeet CPU decoder 2/4: fuse 2-layer LSTM predictor (`g_Wxh` + `ggml_custom_4d`)** | `src/arch/parakeet/decoder.{h,cpp}` | `+180/-95` | Eliminates **22 of 26 8-thread barriers** per 2-layer LSTM step, **100% F32-exact** | Independent (`dc9ca65b`) | Zero env vars. |
| **P-22c** | `[ ]` | **Parakeet CPU decoder 3/4: frame-batched offline RNN-T joint (`JointGraphBatch`, `W=16`)** | `src/arch/parakeet/decoder.cpp` | `+200/-15` | **-42% CPU / -49% CUDA host decode** on Nemotron 3.5 (`278.8 -> 162.2 ms` CPU, `246.5 -> 126.1 ms` CUDA), 0 argmax flips across 3,450 tokens | After **P-22a** (`e90b0e75` + `dc9ca65b`) | **Strip `TRANSCRIBE_RNNT_BATCH_W` env var!** Default `W=16` for RNN-T, `W=1` (serial) for TDT. |
| **P-22d** | `[ ]` | **Parakeet CPU decoder 4/4: persistent streaming decoder graph + batched streaming RNN-T + blank-state cache** | `src/arch/parakeet/{decoder.h,decoder.cpp,model.cpp,parakeet.h}` | `+180/-45` | **1.34x-1.69x faster streaming RNN-T CPU decode** (`132.5 -> 86.4 ms` `jfk`), 0 argmax flips | After **P-22a**, **P-22c** (`4f150095` + `dc9ca65b`) | Re-check `#337` (streaming vocab) first so rebase is clean; zero env vars. |
| **P-23a** | `[ ]` | **Parakeet GPU decoder 1/2 (from `#287`): discrete-GPU TDT/RNN-T device decoder** | `src/arch/parakeet/{decoder.h,decoder.cpp,model.cpp,parakeet.h}` | `+950/-45` | **2.7x (v3), 4.7x (ultra), 5.2x (nemotron) CUDA decode; 1.6-2.2x Vulkan dGPU decode**; byte-identical | After **P-03**, **P-22d** (`1f6df3c4` + `e5d0af8d` + `8a1978c8`) | **MUST fold in** `e5d0af8d` (auto-host on `IGPU`) + `8a1978c8` (`DeviceDecodeSyncGuard`, `safe_*`, Vulkan event leak fix, Metal sync fallback). **STRIP `TRANSCRIBE_PARAKEET_DEVICE_*` env vars** & opt-in native weights (keep bit-exact F32 default only!). Close stale `#287` once opened. |
| **P-23b** | `[ ]` | **Parakeet GPU decoder 2/2: overlapped async `token_confidence` behind next device joint** | `src/arch/parakeet/decoder.cpp` (1 file) | `+107/-32` | **Another 28-44% faster decode** (`Ultra dots 125.5 -> 69.7 ms`, `Nemotron 166.1 -> 104.8 ms`, `Vulkan Ultra 130 -> 92 ms`), byte-identical | After **P-23a** (`e895bdce`) | Clean 1-file follow-up right after P-23a merges. |
| **P-24a** | `[ ]` | **`causal_lm::StepPipeline` 1/2 (from `#288`): core ring + 1 pilot family (`qwen3_asr` or `granite`)** | `src/causal_lm/causal_lm.{h,cpp}`, `src/arch/qwen3_asr/` (or `granite/`), `tests/lint_teardown.cmake` | `+280/-45` | Inter-token GPU bubble **~0.8 ms -> ~13 us** on Windows CUDA, byte-identical tokens | After **P-06**, **P-19** (`3065929e` + `a13f2f45` + `27656195`) | **MUST fold in** `a13f2f45` (mask clamp + session-kept ring) AND `27656195` (`events[(i-1) % kRing]` Vulkan WAR barrier + `ggml_backend_event_free` lint)! **Strip `TRANSCRIBE_STEP_PIPELINE` env var.** Benchmark on unthrottled desktop GPU (52W laptop was power-capped). |
| **P-24b** | `[ ]` | **`causal_lm::StepPipeline` 2/2: wire second family (`granite` / `qwen3_asr`)** | `src/arch/granite/` (or `qwen3_asr/`) | `+90/-25` | Extends pipelined GPU steps to second causal-LM family | After **P-24a** (`3065929e` + `a13f2f45`) | Tiny 90-line follow-up. |
| **P-25** | `[ ]` | **`CPU_REPACK` multi-family default evaluation (follow-up to closed `#295`)** | `src/transcribe-load-common.{h,cpp}` + eligible family loaders | `+160/-15` | **~1.7x faster CPU encoder** (Parakeet `1.88 -> 1.13 s`) | Independent (`c20c4bfa` + `8a1978c8`) | **Blocked on data first:** measure load time, RAM, CPU latency, and FLEURS WER delta across Whisper, Parakeet, Moonshine, Qwen3-ASR, Granite, Cohere. Propose default-on/auto with **zero env vars** — never re-submit `TRANSCRIBE_CPU_REPACK=1`. |

#### Performance Dependency DAG (What Can Run in Parallel vs Strictly Sequential)

```text
INDEPENDENT (any order, zero prerequisites, 1 PR at a time):
  Tier 1: P-02, P-03, P-04, P-05, P-06, P-07, P-08*, P-09, P-10, P-11
  Tier 2: P-12, P-13**, P-14, P-17, P-18 (Metal-verified), P-21
  Tier 3: P-22a, P-22b, P-25 (after multi-family matrix)
  (*P-08: rebase around #271 if #271 lands first; **P-13: re-bench vs upstream dot4_f32 first)

SHORT SEQUENTIAL CHAINS:
  Frontend SIMD/FFT:   P-07 -> P-15 -> P-16  (P-17 is completely independent!)
  CUDA Graphs + Pipe:  P-11 -> P-19 -> P-20
                                 \-> (plus P-06) -> P-24a -> P-24b
  Parakeet CPU -> GPU: P-22a -> P-22c -> P-22d -\
                       P-03 ---------------------> P-23a -> P-23b
                       (P-02, P-04, P-14, P-22b are all completely independent!)
```

### Wave 4 — Model Ports

- [ ] **B-4.1 — Confucius4-R2T2** (full sequence in **Section 5: Track C**).
- [ ] **B-4.2 — Moondream Parakeet-Redux 0.6B (`PTQ1_0`)** — gated on Track A (`PTQ1_0` backend PRs merged in `llama.cpp` + upstream `transcribe.cpp` syncing `ggml` past `2ca32666`).
  - **Head start verified on `upstream/main`:** `upstream/main` **already ships `moondream/parakeet-ultra`** (`catalog/parakeet-ultra.json`, `tests/golden/parakeet/parakeet-ultra.manifest.json`, HF safetensors path in `scripts/convert-parakeet.py` and `scripts/dump_reference_parakeet_hf.py`) **and** already merged `#282` (`9284cbb8`: load 2-D pointwise conv kernels)! Track open `#283` (`ZenAesthete`: write 2-D pointwise convs in converter) to avoid duplicating it. With `PTQ1_0` upstream, Parakeet-Redux becomes a tiny delta on top of `parakeet-ultra` with zero `ggml` patches, clearing Issue `#300`.

### Explicitly Fork-Only (Do NOT PR Upstream)

- `[-]` **Language allowlist & alphabet mask files (`#293`)** — explicitly declined as app-level policy/heuristics.
- `[-]` **Embedded Earshot 2.0.0 VAD / `VadGate` / RNNoise `Denoiser` / default-on `enable_vad`** — FreeSpeech audio-frontend features, not upstream model runtime scope.
- `[-]` **`r2t2-package.cpp` + `cJSON` foreign `audiocpp` GGUF loader** — keep in fork only for legacy `audiocpp` GGUFs; upstream uses `scripts/convert-qwen3_asr.py`.
- `[-]` **Direct depthwise conv on CPU (`#289` rejected half, `3db20e2f`, `f0dda1c4`, `1cb4a7ca`)** — `cjpais` explicitly declined it; `#230` & `#324` are already open.
- `[-]` **Conformer flash-attention probe (`1f6df3c4` / `#288`)** — **DIRECT OVERLAP** with open `#233` (`AliOsm`).
- `[-]` **`ScratchReleaseGuard` / steady-state KV warm-cache tweaks (`f69a7d2c`, `b174a427`)** — **DIRECT OVERLAP** with `cjpais`'s own open `#162` (`reduce memory usage across models`); wait for `#162` first.
- `[-]` **`TRANSCRIBE_GRAPH_OPTIMIZER=1` (`src/transcribe-graph-opt.h`)** — measured no consistent wall-time win (`docs/cuda-graph-experiments.md`).
- `[-]` **`TRANSCRIBE_QKV_PACK=1` & `TRANSCRIBE_ENCODER_FLASH=1` (`145c96a6` / `8e50b61f`)** — caused 14/100 transcript drift for only ~5% decode gain; upstream dislikes opt-in env-var perf switches.
- `[-]` **`TRANSCRIBE_SPEC_PRIOR_TEXT` (`77895e09`)** — app-level cross-model speculative prior, FreeSpeech-specific.
- `[-]` **`TRANSCRIBE_MODEL_SET` / `TRANSCRIBE_ARCH_DL`** — build/packaging complexity; keep fork-only unless upstream asks for it in an issue.
- `[-]` **`0105` Vulkan UMA `eHostCached`** — held until `llama.cpp#23762` resolves with multi-iGPU data.

---

## 5. Track C — Detailed Roadmap to Land Confucius4-R2T2 Upstream (Issue `#299` / PR `#291`)

### Why PR `#291` (`+9,379/-345`, 60 files, base `af4ea6d4`) is stalled
1. **Vendors `cJSON` (~3,500 lines) + `r2t2-package.cpp`** solely to parse `audio.cpp`'s foreign `general.architecture=audiocpp` GGUF format — directly violates `CONTRIBUTING.md`'s no-third-party-deps policy.
2. **Missing mandatory Stages 1-4 porting contract:**
   - `tests/golden/confucius4_r2t2/confucius4-r2t2-1.7b.manifest.json` is still a 12-line `_skeleton: true` stub.
   - No `tests/tolerances/confucius4_r2t2.json`.
   - Dumper lacks RMS/p99 sidecar fields (`docs/porting/families/confucius4_r2t2.md:174`).
   - No `reports/porting/confucius4_r2t2/<variant>/_porting-log.md`.
   - Preflight Gate A still WARNs (`thinker_config.dtype` lookup + frontend normalization metadata).
   - `scripts/validate.py` and `scripts/preflight.py` do not wire `confucius4_r2t2` yet.
   - `docs/porting/families/confucius4_r2t2.md` still contains contradictory September 2026 "remaining work" prose alongside December 2026 pass claims.
3. **Bundles 4 concerns into 60 files:** foreign loader + offline model + streaming C ABI + incremental perf + all 4 language bindings.
4. **Stale base with conflicts:** based on `v0.5.2` (`af4ea6d4`), `mergeable_state=dirty`, missing Dec 14-16 fixes (`dcf35d6a` prefix rollback / warmup / finalize truncation; `d89b743a` 0.6B + 6-language 4,733-clip FLEURS WER).
5. **Unconfirmed license:** `MODEL_LICENSE` was never escalated to the maintainer per `CONTRIBUTING.md`.
6. **AI-written PR description** on `#291`.

### Key technical simplifications verified from primary sources
- **Upstream already has the streaming C ABI!** `handy-computer/transcribe.cpp` `main` (`fcdf11ce`) ships `transcribe_stream_{begin,feed,finalize,reset,get_text,revision,last_status,get_state}` in `include/transcribe.h` and the extension umbrella in `include/transcribe/extensions.h`.
- **Both HF checkpoints are 100% compatible with `scripts/convert-qwen3_asr.py` (`Qwen3ASRForConditionalGeneration`, `model_type: "qwen3_asr"`):**
  - 1.7B: `netease-youdao/Confucius4-R2T2` (HF API live SHA `d07b4a593610c16074cfc941fba052a7a12eeda3` `2026-11-06` vs `intake.json`'s `185ce639118ad1362d049ca0d8ed04b6ec5cd6c9` `2026-09-17` — **verified README-only diff**, weights/config/tokenizer identical).
  - 0.6B: `netease-youdao/Confucius4-R2T2-0.6B` (HF API live SHA `2b9b0422c8b76f855f3bc4c4ee3960288d720221`; already sets top-level `"dtype": "bfloat16"`, while 1.7B sets `"dtype": "bfloat16"` inside `thinker_config` only).
  - **Verified identical fields:** `vocab_size = 151936`, `max_added_id = 151704 < 151936` (62 added tokens), `tie_word_embeddings = True`, `audio_token_id = 151676`, `audio_start_token_id = 151669`, `audio_end_token_id = 151670`, `mrope_section = [24, 20, 20]` (interleaved), `WhisperFeatureExtractor` (`n_mels=128`, `hop=160`, `n_fft=400`, `chunk=30s`).
  - **Exact converter diff needed:** Only generalizing the hardcoded 2-entry metadata dictionary at [`scripts/convert-qwen3_asr.py:535-555`](../../scripts/convert-qwen3_asr.py) (`display_name`, `author`, `organization`, `license`, `license_name`, `license_link`) to a 4-entry variant table! This **completely eliminates `cJSON`, `r2t2-package.cpp`, `r2t2-tensor-map.inc`, and all `audio.cpp` packaging bloat**.
- **Exact C++ decoupling verified (`rg`):**
  - `src/arch/qwen3_asr/r2t2-text.{h,cpp}` has **ZERO** includes of `r2t2-package.h`, `cJSON`, or `ggml`.
  - `src/arch/qwen3_asr/r2t2-stream.cpp` only imports `is_r2t2_variant()` and the `[80, 2000]` cadence bounds from `r2t2-package.h` (moving ~5 lines into `r2t2-stream.h` or `qwen3_asr.h` decouples it 100% from `cJSON`).
  - `src/arch/qwen3_asr/model.cpp` only calls `is_r2t2_package()` at 3 load-time lines (`148`, `284`, `330`) — all 3 disappear with canonical GGUFs!
- **Apache-2.0 provenance flag (`r2t2-text.cpp` & `r2t2-stream.cpp`):**
  - `r2t2-text.cpp` carries `SPDX-License-Identifier: Apache-2.0` (adapted from `audio.cpp a7b58a6`, copyright 2026 ShugoAI LLC) and `r2t2-stream.cpp` notes it was ported from `audio.cpp`'s `session.cpp`. Apache-2.0 is MIT-compatible but requires keeping `licenses/audio-cpp-Apache-2.0.txt` + `THIRD-PARTY-LICENSES.md` — ask `cjpais` explicitly on `#299` whether that attribution is fine or whether he prefers a clean-room MIT implementation.
- **Verified NetEase `MODEL_LICENSE` clauses (`https://raw.githubusercontent.com/netease-youdao/Confucius4-R2T2/refs/heads/master/MODEL_LICENSE`):**
  - **Allows quantization & redistribution:** `1.5(iii)` defines quantized checkpoints as Derivative Works; `1.6` & `2.1` grant a worldwide, non-exclusive, royalty-free license to quantize, distribute, and publish Derivative Works.
  - **Scale gate (`2.2`):** separate written license required only if > 100M MAU or > RMB 1B annual revenue.
  - **Obligations:** pass terms downstream (`3.4(a)`), retain copyright + `MODEL_LICENSE` copy (`3.4(b)`), no improving competing commercial AI models (`3.4(c)`), mandatory non-endorsement disclaimer on distribution pages (`4.1(a)`), prohibited high-risk uses (`4.2`), indemnification (`4.3`), revocable on breach (`5.1`).
  - **Assessment:** Substantially friendlier to GGUF conversion/sharing than Kroko (`#301`), but **still requires explicit `cjpais` approval on Issue `#299`** before doing the rebase.

### Execution Phases (C-0 through C-5)

- [ ] **Phase C-0 — Maintainer Sign-Off on Issue `#299` (Do First, Zero Code Effort)**
  - Human writes a short, plain comment on `handy-computer/transcribe.cpp#299` summarizing the 4 yes/no questions:
    1. Is NetEase Youdao `MODEL_LICENSE` acceptable upstream (noting clauses `1.5(iii)`, `1.6`, `2.1`, `2.2` 100M MAU / RMB 1B cap, `3.4(b)` copy retention, `3.4(c)` non-commercial model-improvement limit, `4.1(a)` non-endorsement disclaimer)?
    2. Is implementing both 1.7B and 0.6B as `qwen3_asr` variants converted via `scripts/convert-qwen3_asr.py` (dropping `cJSON` and `audiocpp` GGUF parsing completely) the preferred design?
    3. Is splitting PR `#291` into 3 sequential PRs (PR C-1 Offline -> PR C-2 Native Streaming -> PR C-3 Incremental Streaming Perf) the right breakdown, and should language bindings accompany C-2 (as in merged `#315`) or follow separately?
    4. Is Apache-2.0 attribution for `r2t2-text.cpp` / `r2t2-stream.cpp` (adapted from `audio.cpp a7b58a6`) acceptable, or do you prefer a clean-room MIT implementation of the text-cleanup / LSP state machine?
  - Wait for `cjpais`'s answer before starting C-1. Once approved and PR C-1 is ready, close stale `#291` cleanly with a human note pointing to the split PRs.

- [ ] **Phase C-1 — Complete Official Porting Stages 1-4 (Clean Branch off `upstream/main`)**
  - [ ] **Stage 1 (`intake`):** Re-run/update `reports/porting/confucius4_r2t2/confucius4-r2t2-{1.7b,0.6b}/intake.json` (confirm `d07b4a59` vs `185ce639` on 1.7B). Fix or document acceptance of Gate A warnings (`thinker_config.dtype` lookup and Whisper log-mel frontend normalization metadata). Clear `uv run scripts/preflight.py --family confucius4_r2t2 --variant <v> --gate A`.
  - [ ] **Stage 2 (`oracle`):** Extend `scripts/dump_reference_qwen3_asr_author.py` (or add a thin R2T2 adapter) with RMS/p99 sidecars. Dump BF16 PyTorch CPU reference tensors + transcripts for 1.7B & 0.6B. Replace the `_skeleton: true` manifest with real `tests/golden/confucius4_r2t2/confucius4-r2t2-{1.7b,0.6b}.manifest.json`. Measure Oracle WER and author `tests/tolerances/confucius4_r2t2.json` with a justified `_comment`.
  - [ ] **Stage 3 (`convert`):** Extend `scripts/convert-qwen3_asr.py` to convert `netease-youdao/Confucius4-R2T2` and `netease-youdao/Confucius4-R2T2-0.6B` into canonical `general.architecture = "qwen3_asr"` BF16 GGUFs (tagged with variant metadata so runtime detects R2T2 cleanly). Clear `--gate B`.
  - [ ] **Stage 4 (`cpp` & validation):** Wire `scripts/validate.py` and `scripts/bench/run.py`. Pass `uv run scripts/validate.py all --family confucius4_r2t2 --variant <v> --report` on CPU first (and CUDA where tested), pass `ctest` + real-model smokes, write `_porting-log.md`, and rewrite `docs/porting/families/confucius4_r2t2.md` cleanly (remove contradictory Sept 2026 prose).

- [ ] **Phase C-2 — PR C-1: Offline Confucius4-R2T2 (1.7B & 0.6B)**
  - **Contains:** Canonical `convert-qwen3_asr.py` support, Stage 1-4 artifacts (`intake.json`, `_porting-log.md`, golden manifests, `tolerances/confucius4_r2t2.json`, family doc), clean `src/arch/qwen3_asr/r2t2-text.{h,cpp}` (with Apache attribution if derived from `audio.cpp` — verify license header!), minimal offline R2T2 variant support in `src/arch/qwen3_asr/`, synthetic + real-model smokes, `validate.py`/`bench/run.py` wiring.
  - **Excludes:** `cJSON`, `r2t2-package.cpp`, streaming C ABI, language bindings, draft-tail verify, capacity-bucketed caching.
  - **Human-written PR description evidence:** Gate A stdout, Gate B stdout, `validate.py all --report` summary, `ctest` output, real-model smoke command/output, source commit SHA + converter command + output GGUF filename + SHA256.

- [ ] **Phase C-3 — PR C-2: Native Continuous Streaming (80-2000 ms)**
  - **Contains:** `include/transcribe/r2t2.h` (`TRANSCRIBE_EXT_KIND_R2T2_STREAM = 0x32543252u`, `[80, 2000]` ms, default 320 ms), `include/transcribe/extensions.h` include, `src/arch/qwen3_asr/r2t2-stream.{h,cpp}` decoupled from `r2t2-package.h` and including all Dec 14-16 fixes (`dcf35d6a` prefix rollback / warmup / finalize truncation, `d89b743a` 0.6B support), CLI `--stream-chunk-ms`, binding regeneration matching merged **`#315`** (`Diarize streaming API`, `2026-12-06`, 52 files — or follow-up PR per `#299` answer), and streaming conformance tests (80/160/320/640/1280/2000 ms + irregular cadence + rollback/UTF-8/finalize/reset/abort).
  - **Reference validation:** Verify streaming parity against NetEase's `r2t2/r2t2_asr.py` (document clearly if vLLM/WSL bridge was used for the oracle run).

- [ ] **Phase C-4 — PR C-3: Incremental Streaming Optimizations (Optional Follow-Up)**
  - Mel/encoder-prefix/KV-cache continuation across ticks with paired `scripts/bench/ab.py` measurements and exact transcript parity.
  - Note: keep draft-tail verify separate (or opt-in/explicitly justified) because multi-column verify graphs are not bit-identical to plain steps.

- [ ] **Phase C-5 — Publication Prep (Maintainer-Driven)**
  - Candidate GGUFs (1.7B BF16/F16/Q4_K_M/Q3_K_M, 0.6B BF16/F16/Q6_K/IQ4_XS) + 4,733-clip 6-language FLEURS WER table (`docs/porting/families/confucius4_r2t2-quantization.md`) + `scripts/hf_cards/*.yaml` carrying `MODEL_LICENSE` and mandatory `4.1(a)` non-endorsement disclaimer.
  - *(Note: do NOT reference `Nairod785/*` legacy `audiocpp` GGUFs as canonical upstream artifacts; canonical uploads live under `handy-computer/*`.)*

---

## 5.5 Secondary Upstreams Landscape (Audited for Completeness — Keep Secondary to `transcribe.cpp` & `llama.cpp`)

All remaining upstream repositories touched or referenced by `transcribe-fork` were audited on `2026-12-25`:

| Upstream Repo | Live Status (`2026-12-25`) | Relevant Findings in `transcribe-fork` | Recommended Action |
|---|---|---|---|
| `ggml-org/ggml` | Syncs from `llama.cpp` (`#1312`) | All `ggml` code changes (`A-1`..`A-4`) | **NEVER PR `ggml-org/ggml` directly** — always submit to **`ggml-org/llama.cpp`** (Track A). |
| `0xShug0/audio.cpp` | Active (`2026-12-25`, 21 open issues) | We ported R2T2 streaming (`r2t2-stream.cpp`, `r2t2-text.cpp`) and fixed real bugs (`dcf35d6a` prefix rollback / warmup / finalize truncation; `27656195` strict RFC 3629 UTF-8 + iterative zero-alloc `fix_pattern_repeats` + `kv_prefix_ids` check) and fused Earshot 2.0.0 SIMD (`5515d09c`). | **Optional / low-priority:** only file a brief bug issue or PR if you want to share the R2T2 streaming fixes back upstream after `transcribe.cpp` & `llama.cpp` are rolling. |
| `pykeio/earshot` | Active (`2026-12-24`, Rust, Apache-2.0) | Our Earshot 2.0.0 SIMD/batch engine is a C++ port (0 Q15 LSB diff vs their Rust reference). | **No PR needed** (different language; our C++ implementation already matches Rust bit-for-bit). |
| `netease-youdao/Confucius4-R2T2` | Active (`2026-12-17`, HF repo) | 1.7B `config.json` sets `"dtype": "bfloat16"` only inside `thinker_config`, whereas 0.6B also sets top-level `"dtype": "bfloat16"`. | **No PR needed** (trivial 1-line fallback in `scripts/preflight.py` / converter; optionally mention on HF Discussions if useful). |

---

## 6. Master Execution Sequence & Next-Agent Preflight

### Parallel Track Ordering

```text
STEP 0 (immediate — human actions, zero blockers):
  [Track A Unlock]  Close stale llama.cpp#33456 -> immediately frees your 1 llama.cpp PR slot!
  [Track A Issues]  (0 PR slots!) Open concise issues on ggml-org/llama.cpp:
                    1. Issue A-2: ggml_backend_cuda_trim_pools + ggml_backend_cuda_clear_graph design check
                    2. Issue A-4: ggml-metal fa_aux.metal:174-175 OOB read bug report on permuted K/V views
  [Track B Wave 1]  B-1.1 (#289 Moonshine-only)  +  B-1.2a (MedASR 1-line n_threads)
  [Track C Gate]    C-0 (human comment on Issue #299 — license + split check)

STEP 1 (as soon as #33456 closes & Wave 1 merges — max 1 PR on llama.cpp, 1-2 on transcribe.cpp):
  [Track A PR #1]   A-1 (MSVC ggml_thread_cpu_relax(), ~6 lines in ggml-cpu.c!)
                    -> Fastest path to Merge #1 on llama.cpp, permanently lifting the 1-PR cap!
  [Track B Wave 1]  B-1.2b (MedASR Vulkan NV_coopmat2 FP16 overflow)
  [Track B Wave 2]  B-2.1 (#298 split: Windows UTF-8 manifest only)
  [Track B Perf T1] Highest ROI/LOC first (all 1-3 files, <40 LOC, bit-exact, 0 env vars):
                    P-02 (Parakeet streaming mel skip, +34/-3, 11.2x mel)
                    -> P-03 (Parakeet 1-sync cache rotation, +15/-6)
                    -> P-05 (Granite Shaw attn, +30/-30) + P-06 (Granite decode timer, +6/-2)
                    -> P-04 (Parakeet confidence prune, +26/-16) + P-07 (Kaldi-Fbank spans, +35/-1)
                    -> P-09 (cohere_v2 CTC align) + P-10 (qwen3_asr KV clear) + P-11 (CUDA_GRAPHS=ON)
  [Track C Port]    C-1 -> C-2 (after cjpais says yes on #299)

STEP 2 (after A-1 merges on llama.cpp & Issue A-2 gets maintainer sign-off):
  [Track A PR #2+]  1. A-2 (0101 CUDA pool trim / graph clear + standalone ggml OOM/graph repro)
                    2. A-3a (fattn ne31_max clamp; decode scan_mask ONLY if unpadded tg128 == 0% regression)
                    *(A-3b mmvq.cu superseded by open #34747; A-5 Q2_0 AVX2 already merged; track PTQ1_0 passively)*

WHEN PTQ1_0 BACKEND PRs (#29676, #34758, #35395, #35410) MERGE & SYNC INTO ggml:
  [Track A -> B]    Retire patch 0102 -> migrate Parakeet-Redux to PTQ1_0
                    -> B-4.2 (upstream Parakeet-Redux PR, zero ggml patches!)

LATER (1 PR at a time, after Tier 1 builds review velocity):
  [Track B Perf T2] P-12 (Granite proj.query F32) -> P-14 (Parakeet CTC 2.9x) -> P-13 (re-bench GigaAM vs dot4_f32!)
                    -> P-17 (radix-5 n_fft=400) -> P-15 -> P-16 (SIMD + RealFftPow2)
                    -> P-18 (Metal-safe Q_att FA views) -> P-19 -> P-20 (GraphArena) -> P-21 (paused CPU pools)
  [Track B Perf T3] P-22a -> P-22b -> P-22c -> P-22d (Parakeet CPU) -> P-23a -> P-23b (Parakeet GPU, closes #287)
                    -> P-24a -> P-24b (StepPipeline) -> P-25 (CPU_REPACK after multi-family WER/perf table)
  [Track C Stream]  C-3 (streaming ABI) -> C-4 (incremental perf) -> C-5 (HF publish)
```

### Mandatory Next-Agent Preflight Checklist
- [ ] Run `git fetch upstream` and check if `upstream/main` has moved past `fcdf11ce` (and check whether `ggml` inside upstream was bumped past `2ca32666`).
- [ ] Re-check live state of `handy-computer/transcribe.cpp` PRs `#287`, `#289`, `#291`, `#298`, Issue `#299`, and overlapping PRs (`#162`, `#233`, `#271`, `#324`, `#327`, `#328`, `#330`, `#332`, `#336`, `#337`, `#342`).
- [ ] Before touching **anything** for `ggml-org/llama.cpp`, run `gh pr list --repo ggml-org/llama.cpp --author @me --state all` (confirm `#33456` is closed) and check status of `#29676`, `#34758`, `#35395`, `#35410`, `#34747`, `#34286`, `#31974`, `#23762`, `#22193`, `#33363`.
- [ ] Confirm which single item the human wants prepared, run all required tests/benchmarks/formatters locally, and **prepare the diff + factual test numbers so the human writes the PR description and runs `gh pr create` / `git push`**.
- [ ] Never edit `ggml/` directly in `transcribe-fork` (use `patches/ggml/` + `scripts/sync-ggml.sh --check`).
- [ ] Update checkboxes, Progress Log, and Decision Log below before ending the session.

---

## 7. Evolving Logs

### Progress Log

| Date | Item | Update |
|---|---|---|
| `2026-12-25` | Initial plan (Pass 1) | Double- and triple-checked all PRs `#287`-`#298`, Issues `#299`-`#301`, `upstream/main` (`fcdf11ce`), `transcribe.cpp` `CONTRIBUTING.md`, `llama.cpp` `CONTRIBUTING.md`/`AGENTS.md`/PR template, `NairoDorian`'s open `llama.cpp#33456`, `PTQ1_0` vs `TQ1_G128` byte layout in `ggml v1.3.0`, maintainer verdicts on `#29258`/`#25114`/`#33363`/`#22193`/`#30858`/`#23762`, and NetEase `MODEL_LICENSE`. Wrote initial living plan; zero PRs/issues modified. |
| `2026-12-25` | Deep verification (Pass 2) | Audited all 42 open `handy-computer/transcribe.cpp` PRs (caught direct overlaps `#233`, `#230`, `#283`, `#162`, `#271`, `#276`, `#239`), verified `llama.cpp#33456` is `DIRTY` / stale since `2026-12-12`, confirmed `llama.cpp#31268` merged `2026-11-20` via `mmvq_parameter_table_id`, read `llama.cpp/skills/code-review/SKILL.md`, verified exact 1-line upstream MedASR `n_threads` bug (`model.cpp:834`), flagged `#289` rebase trap (rebase from `d0db252d`, not fork `HEAD`), confirmed `upstream/main` already ships `parakeet-ultra` + `#282` (`ggml/UPSTREAM` @ `2ca32666`), verified R2T2 1.7B `d07b4a59` vs `185ce639` is README-only, verified 100% `convert-qwen3_asr.py` compatibility (lines `535-555` only), verified `r2t2-text`/`r2t2-stream` `cJSON` decoupling + Apache-2.0 provenance question for `#299`, and recorded `#315` binding pattern. |
| `2026-12-25` | Atomic Performance PR Decomposition (Pass 3) | Audited all 153 changed files and 95 non-merge commits in `upstream/main..HEAD` (`src/` & `include/`) plus all 43 open upstream PRs (including `#332` and `#342`). Decomposed every performance upgrade into atomic, minimal-diff, zero-`ggml`-patch, zero-env-var PRs (`P-01`..`P-25`) with exact file lists, LOC estimates, source SHAs, required safety-fix folds, and dependency DAG. |
| `2026-12-25` | All-Upstreams Live Verification & `llama.cpp` Slot Strategy (Pass 4) | Incorporated user decision to close stale `llama.cpp#33456`. Verified EVERY `llama.cpp` candidate and Tier 1/2 `transcribe.cpp` item directly against live `ggml-org/llama.cpp` `master` and `upstream/main:ggml` (`2ca32666`). **Critical catches:** (1) **Dropped `P-01`** (Conformer GLU sigmoid) — `upstream/main`'s `ggml` already ships `#29781` strided CUDA `sigmoid`, so `c20c4bfa`'s workaround now wastes 2x work and would block `#34286` fusion! (2) **Dropped `A-3b`** (`mmvq.cu`) — superseded by open `llama.cpp#34747` (`2026-12-15`, 1-warp-per-row small-K MMVQ); (3) **Confirmed `Q2_0` AVX2 already merged on `llama.cpp` `master`** (`quants.c:752`); (4) **Discovered live upstream `ggml-metal` OOB read bug (`A-4`)** at `fa_aux.metal:174-175` (0 open PRs/issues) explaining `P-18`'s Metal guard mathematically; (5) **Promoted `A-1` (MSVC `ggml_thread_cpu_relax()`, ~6 lines)** to **PR #1** on `llama.cpp` right after closing `#33456` (matches `ggml-cpu.c:478` & `ggml-vulkan-types.h:89`) to win Merge #1 and permanently lift the 1-PR cap; (6) **Flagged `P-13` (GigaAM decoder)** to re-benchmark vs `upstream/main`'s existing `joint_argmax_span` + `dot4_f32`; (7) Added provenance note on `transcribe.cpp`'s own `0002`–`0006` patches, optional non-`src/` PRs (`B-2.3`: `ab.py`, `android-arm64`, `miniz 3.1.2`), and **Section 5.5** covering all secondary upstreams (`ggml-org/ggml`, `0xShug0/audio.cpp`, `pykeio/earshot`, `netease-youdao/Confucius4-R2T2`). |
| `2026-12-25` | Adversarial 3-Pass Code Audit (Passes 5–7) | Checked EVERY remaining Track A & Track B item line-by-line against `upstream/main` and `llama.cpp` `master`. **6 surgical catches:** (1) **Fixed `#289` (`B-1.1`) exact SHA:** `d0db252d` was the REJECTED 13-file DW-conv commit — Moonshine-only is cleanly isolated in parent **`752f1ee6`** (`+175/-111`, exact 4 files); (2) **Found `#298` (`B-2.1`) exact SHA:** UTF-8 manifest is already isolated in **`c4ea6b38`** (`+85/-0`, 8 files); (3) **Removed 2 already-upstreamed `B-2.2` bugs:** `edaacaff` (`rel_shift`) and `8e413fef` (`conv2`/`conv5` `pad_causal`) have 0 diff against `upstream/main`, and `whisper/model.cpp:2392` already re-uploads `cross_mask_in` on `upstream/main`; filtered `3deea72e` warnings to upstream-live files only; (4) **Caught locking bug in our own `0101` patch (`A-2`):** `ggml_backend_cuda_clear_graph` called `cuda_graphs.erase()` without `ggml_cuda_lock`, while `llama.cpp` `master` (`ggml-cuda.cu:914-931`) already auto-evicts unused graphs after 10 s -> lead Issue `A-2` with `trim_pools` first; (5) **Verified `A-1` (`ggml-cpu.c:110`):** `<windows.h>` is already included under `#if defined(_WIN32)` -> literal +4-line, 0-new-include fix for MSVC x64/x86/ARM64/ARM64EC; (6) **Verified `P-03` & `P-10` safety on `upstream/main`:** `ggml_backend_tensor_copy_async` exists in `upstream/main:ggml` (fold `if (i > 0) ggml_backend_synchronize(rot_be);`), and both `kv_init` (`:100`) & `kv_init_batched` (`:187`) already zero `cache.buffer` once at init. |
| `2026-12-26` | Fork Audit Bug Fixes Landed (Pass 8) | Applied and verified 11 triple-checked fork fixes + regression tests in `NairoDorian/transcribe.cpp`: `0101` `ggml_backend_cuda_clear_graph` `ggml_cuda_lock` + `cudaDeviceSynchronize()`, `conformer.cpp` GLU strided `ggml_sigmoid(ctx, value)` cleanup (all 4 `ggml v1.3.0` backends verified), `cohere_v2/align.cpp` `run_on_threads`, deadlock-free Earshot v1/v2 `std::atomic<bool> aborted` barrier guard, `compute_filterbank_dot` scalar bound + exact zero-bin `compute_magnitude_spectrum_f32`, Parakeet `token_confidence` NaN/Inf guard, `KaldiFbankFrontend::compute` `n_threads` propagation (`cc->n_threads` single-shot, `1` in batch), non-pow2 `pad_mode == "none"`, `RealFftPow2::ready()` guards, and C ABI `catch (...)` in `denoise`/`vad_gate`. Verified via `clang-format@23.1.8`, `lint_teardown.cmake`, `0101` reverse patch check, CPU Release `ctest` (82/83, 1 skip), and Rust `cargo test --workspace -- --test-threads=1` (0 failures). |

### Decision Log

| Date | Decision | Rationale |
|---|---|---|
| `2026-12-25` | Close stale `llama.cpp#33456` and lead Track A with `A-1` (MSVC `ggml_thread_cpu_relax()`) as PR #1 while opening Issues `A-2` & `A-4` in parallel | User chose to close `#33456` to focus on `transcribe.cpp`/`ggml`. `A-1` is ~6 lines in 1 file matching `ggml-cpu.c:478` & `ggml-vulkan-types.h:89`, 0 open PRs, 100% locally testable on Windows MSVC — fastest clean path to Merge #1, which permanently lifts `llama.cpp`'s 1-open-PR cap for `A-2` (`0101`). |
| `2026-12-25` | Drop `P-01` (Conformer GLU sigmoid) and `A-3b` (`0103` `mmvq.cu`); file Issue `A-4` (not PR) for `ggml-metal` `fa_aux.metal:174-175` OOB read | Live checks proved: `upstream/main`'s `ggml` already has `#29781` strided CUDA `sigmoid` (making `P-01` 2x redundant work & blocking `#34286`); `llama.cpp#34747` (`2026-12-15`) already covers small-K MMVQ; `fa_aux.metal:174-175` is a real live OOB read bug on `master` but cannot be locally Metal-tested on Windows, so issue-first is strictly rule-compliant. |
| `2026-12-25` | Require fresh benchmark of `P-13` (GigaAM transposed decoder) vs `upstream/main` before PRing; do not submit `0002`–`0006` without `cjpais` | `upstream/main` already added `joint_argmax_span` + 8-acc `dot4_f32` to `gigaam/decoder.cpp`. `0002`–`0006` are upstream `transcribe.cpp` patches authored by `cjpais`/`joweeba`. |
| `2026-12-25` | Retire `TQ1_G128` (`0102`) in favor of `GGML_TYPE_PTQ1_0 = 143` once backend PRs merge | Verified bit-for-bit identical 128-element trit packing & decode formula (`28 B/128`, `1.75 bpw`). Eliminates our largest `ggml` patch; `upstream/main` already ships `parakeet-ultra` + `#282`, making Parakeet-Redux a minimal delta clearing `#300`. |
| `2026-12-25` | Do NOT submit `0104` (per-pool `n_threads > n_cpus` barrier yield) to `llama.cpp` | `llama.cpp#29258` (`CLOSED 2026-09-22`) documented multi-pool blindness and `-2.2%` to `-3.1%` uncontended `pp128` regression. Separate MSVC `YieldProcessor()` bugfix (`0001`). |
| `2026-12-25` | Do NOT submit `0103`'s `if (nrows_x >= 2048)` MMVQ branch as-is | `JohannesGaessler` on `llama.cpp#30858` required using `mmvq_parameter_table_id` instead — confirmed by merged `llama.cpp#31268` (`2026-11-20`). |
| `2026-12-25` | Hold `0105` (Vulkan UMA `eHostCached`) fork-only | `llama.cpp#23762` already open; `0cc4m` pushed back on global UMA `eHostCached` pending broader iGPU evidence. |
| `2026-12-25` | Drop `cJSON` and `r2t2-package.cpp` for upstream Confucius4-R2T2; ask Apache-2.0 question on `#299` | Both NetEase HF checkpoints match `scripts/convert-qwen3_asr.py` 100% (only lines `535-555` metadata dict needs generalizing). `r2t2-text` has zero `cJSON` deps; `r2t2-stream` only needs 5 lines moved out of `r2t2-package.h`. Clarify Apache-2.0 attribution (`audio.cpp a7b58a6`) vs clean-room MIT in `#299`. |
| `2026-12-25` | Gate Confucius4-R2T2 rebase on `#299` maintainer license confirmation | `MODEL_LICENSE` permits quantization & redistribution (under 100M MAU / RMB 1B cap with `4.1(a)` disclaimer), but `CONTRIBUTING.md` requires escalating non-Apache licenses upfront (cf. Kroko `#301`). |
| `2026-12-25` | Drop Conformer flash-attn probe from `#288` split; enforce 42-PR overlap guard | Open `#233` (`AliOsm`) already covers Conformer flash attention on CUDA/ROCm; `#230`/`#324` cover DW conv; `#283` covers Parakeet 2-D pointwise conv conversion; `#162` covers cross-model memory; `#271` covers mel `n_threads`. |
| `2026-12-25` | Rebase `#289` from `752f1ee6` (NOT `d0db252d` or fork `HEAD`) and `#298` from `c4ea6b38` | Verified `d0db252d` is `#289`'s rejected 13-file DW-conv commit while parent `752f1ee6` is cleanly the 4 Moonshine files (`+175/-111`). Similarly, `c4ea6b38` is cleanly `#298`'s Windows UTF-8 manifest commit (`+85/-0`). |
| `2026-12-25` | Lead `llama.cpp` Issue `A-2` with `ggml_backend_cuda_trim_pools` only; fix `ggml_cuda_lock` on `clear_graph` if maintainers want it | Audit caught that our fork's `0101` `clear_graph` erased `cuda_graphs` without taking `ggml_cuda_lock` / waiting for `ggml_cuda_lock_counter == 0`, while `llama.cpp` `master` (`ggml-cuda.cu:914-931`) already auto-evicts unused graphs after 10 s. |
| `2026-12-25` | Remove `edaacaff` (`rel_shift`), `8e413fef` (`pad_causal`), and single-shot Whisper `cross_mask` from `B-2.2` | All three are verified already present on `upstream/main` (`fcdf11ce`). Only batched enc-dec `sb.cross_mask_in` differs (and stays held until a standalone CTest repro proves clobbering). |
| `2026-12-25` | Keep MedASR `B-1.2a` to the exact 1-line `configure_sched_n_threads` call | Verified `upstream/main:src/arch/medasr/model.cpp:834` calls it in `run_batch()` but forgot it in `run()`. Keeping it 1 line guarantees zero overlap with `#162` and instant mergeability. |
| `2026-12-25` | Keep `#293` allowlist, Earshot/RNNoise frontend, and direct DW conv fork-only | Explicitly declined or outside upstream scope (`#293`, `#289`); `#230`/`#324` already cover DW conv. |
| `2026-12-25` | Decompose all fork perf upgrades into 29 verified minimal atomic PRs (`P-02`..`P-25`, incl. `P-22a`–`d`, `P-23a`–`b`, `P-24a`–`b`) with zero `ggml` patches and zero new env vars | Every large PR (`#287`, `#288`, `#296`) stalled or was rejected for bundling or `ggml` patches. Splitting yields 10 ultra-small 1-3 file Tier 1 PRs (`+6/-2` to `+40/-6` LOC, bit-exact), 10 clean Tier 2 PRs (including Parakeet 2.9x CTC, radix-5 `n_fft=400`, Metal-safe `Q_att` FA views, `GraphArena`, and pure non-`ggml` paused CPU threadpools from `#296`), and 9 DAG-ordered Tier 3 PRs. |
| `2026-12-25` | Exclude `qwen3_asr/encoder.cpp` and `granite_nar/decoder.cpp` from Flash Attention view pass-through (**P-18**) | Commits `27656195` & `ee534587` proved Metal `kernel_flash_attn_ext_pad` performs OOB GPU reads on strided K/V there and had to restore `ggml_cont`. Never cherry-pick `84c33bb5` verbatim. |
| `2026-12-25` | Keep `transcribe-graph-opt.h`, `TRANSCRIBE_QKV_PACK`, `TRANSCRIBE_ENCODER_FLASH`, `TRANSCRIBE_SPEC_PRIOR_TEXT`, and `#162`-overlapping memory/KV tweaks out of upstream PRs | Graph optimizer had no consistent wall-time win; packed QKV / encoder flash drifted 14/100 clips for ~5% gain; spec-prior is app-specific; `#162` (`cjpais`) already owns cross-model memory reduction. |
