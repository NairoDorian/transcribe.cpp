# transcribe library.
#
# Sources are listed explicitly. Per-family code lives under arch/<fam>/;
# shared scaffolding (loader, mel frontend, tokenizer, load-common,
# backend classification, flash-policy, ...) lives alongside the
# dispatcher at the top level of src/.
#
# Backend libraries (Metal, Vulkan, ...) are compiled into ggml by the
# top-level CMake via GGML_METAL / GGML_VULKAN. This target discovers
# them at runtime via the ggml device registry; no per-backend compile
# defs are needed on libtranscribe itself.
#
# TRANSCRIBE_SHARED_EMBED: build libtranscribe as SHARED while ggml stays
# STATIC, so ggml's .o (incl. CUDA/Vulkan backends) are embedded into the
# single libtranscribe.so/.dll at link time. Otherwise follow BUILD_SHARED_LIBS.
if(TRANSCRIBE_SHARED_EMBED OR TRANSCRIBE_ARCH_DL)
    set(_transcribe_lib_type SHARED)
else()
    set(_transcribe_lib_type "")
endif()

# -----------------------------------------------------------------------------
# BLAS probe (used by decoder and mel frontend)
# -----------------------------------------------------------------------------
set(_has_blas FALSE)
set(_transcribe_extra_libs "")
set(_transcribe_blas_include_dirs "")
# BLAS for the host decoder (cblas_sgemv in decoder.cpp). On Apple we
# link Accelerate directly; elsewhere system BLAS is opt-in via
# TRANSCRIBE_USE_SYSTEM_BLAS (default OFF; the fallback is within ~3%,
# gigaam excepted, measured upstream 2026-11-25).
if(APPLE)
    set(_has_blas TRUE)
    list(APPEND _transcribe_extra_libs "-framework Accelerate")
elseif(TRANSCRIBE_USE_SYSTEM_BLAS)
    # BLA_VENDOR can be set by the user to prefer a specific BLAS
    # (e.g. -DBLA_VENDOR=OpenBLAS). find_package probes the system.
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        # find_package(BLAS) may find a Fortran-only BLAS that lacks the cblas
        # C wrappers (e.g. Netlib `blas` on Arch/Fedora, where they live in a
        # separate libcblas). The header can be present while the library is
        # not, and a shared libtranscribe still links (undefined symbols are
        # allowed), then dies at runtime with "undefined symbol: cblas_sgemm".
        # So check that the symbols actually link, not just that cblas.h exists.
        # OpenBLAS on Arch (blas-openblas) and Fedora (openblas-devel) puts
        # cblas.h under include/openblas/, off the default search path.
        include(CheckSymbolExists)
        include(CMakePushCheckState)
        find_path(TRANSCRIBE_CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
        if(TRANSCRIBE_CBLAS_INCLUDE_DIR)
            set(HAVE_CBLAS_H TRUE)
        else()
            set(HAVE_CBLAS_H FALSE)
        endif()
        set(_transcribe_cblas_libs "")
        if(HAVE_CBLAS_H)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_INCLUDES ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
            set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
            check_symbol_exists(cblas_sgemm "cblas.h" TRANSCRIBE_BLAS_HAS_CBLAS_SGEMM)
            check_symbol_exists(cblas_sgemv "cblas.h" TRANSCRIBE_BLAS_HAS_CBLAS_SGEMV)
            cmake_pop_check_state()
            if(TRANSCRIBE_BLAS_HAS_CBLAS_SGEMM AND TRANSCRIBE_BLAS_HAS_CBLAS_SGEMV)
                set(_transcribe_cblas_libs ${BLAS_LIBRARIES})
            else()
                # Fortran-only BLAS: try the separate reference CBLAS library.
                find_library(TRANSCRIBE_CBLAS_LIBRARY NAMES cblas)
                if(TRANSCRIBE_CBLAS_LIBRARY)
                    cmake_push_check_state(RESET)
                    set(CMAKE_REQUIRED_INCLUDES ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
                    set(CMAKE_REQUIRED_LIBRARIES ${TRANSCRIBE_CBLAS_LIBRARY} ${BLAS_LIBRARIES})
                    check_symbol_exists(cblas_sgemm "cblas.h" TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMM)
                    check_symbol_exists(cblas_sgemv "cblas.h" TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMV)
                    cmake_pop_check_state()
                    if(TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMM AND TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMV)
                        set(_transcribe_cblas_libs ${TRANSCRIBE_CBLAS_LIBRARY} ${BLAS_LIBRARIES})
                    endif()
                endif()
            endif()
        endif()
        if(_transcribe_cblas_libs)
            set(_has_blas TRUE)
            list(APPEND _transcribe_extra_libs ${_transcribe_cblas_libs})
            set(_transcribe_blas_include_dirs ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
            message(STATUS "transcribe: CBLAS found (${_transcribe_cblas_libs}) — decoder will use cblas_sgemm/cblas_sgemv")
        elseif(NOT HAVE_CBLAS_H)
            message(STATUS "transcribe: BLAS found but cblas.h missing — decoder uses scalar fallback (install OpenBLAS)")
        else()
            message(WARNING "transcribe: BLAS found (${BLAS_LIBRARIES}) but it does not provide cblas_sgemm/cblas_sgemv — decoder uses scalar fallback (install OpenBLAS or the reference CBLAS library)")
        endif()
    else()
        message(STATUS "transcribe: no BLAS found — decoder uses scalar fallback")
    endif()
else()
    message(STATUS "transcribe: TRANSCRIBE_USE_SYSTEM_BLAS=OFF — decoder uses scalar fallback (default)")
endif()

# -----------------------------------------------------------------------------
# Model composite resolution
# -----------------------------------------------------------------------------
set(_all_families
    parakeet
    cohere
    cohere_v2
    canary
    qwen3_asr
    moss
    sortformer
    nemotron3_diar
    voxtral
    voxtral_realtime
    canary_qwen
    whisper
    moonshine
    moonshine_streaming
    sensevoice
    funasr_nano
    gigaam
    granite
    granite5_ctc
    granite_nar
    medasr
    ecapa_tdnn
    silero_vad
    smart_turn
    sava
    tinyasr
)

if(TRANSCRIBE_MODEL_SET STREQUAL "minimal-multilingual")
    # granite5_ctc is deliberately absent: Granite Speech 5.0 is English-only,
    # and the whole point of this set is a compact MULTILINGUAL composite. The
    # granite family that belongs here is granite (Granite Speech 2B), which is
    # multilingual. Request granite5_ctc through `full` or `custom` instead.
    set(_enabled_families parakeet granite qwen3_asr)
elseif(TRANSCRIBE_MODEL_SET STREQUAL "none")
    set(_enabled_families "")
elseif(TRANSCRIBE_MODEL_SET STREQUAL "custom")
    string(REPLACE "," ";" _raw_families "${TRANSCRIBE_MODELS}")
    set(_enabled_families "")
    foreach(_fam IN LISTS _raw_families)
        string(STRIP "${_fam}" _fam_clean)
        if(_fam_clean)
            list(APPEND _enabled_families "${_fam_clean}")
        endif()
    endforeach()
elseif(TRANSCRIBE_MODEL_SET STREQUAL "full" OR NOT TRANSCRIBE_MODEL_SET)
    set(_enabled_families ${_all_families})
else()
    message(FATAL_ERROR "Unknown TRANSCRIBE_MODEL_SET: '${TRANSCRIBE_MODEL_SET}'. Must be full, minimal-multilingual, none, or custom.")
endif()

# A family list is read only by the custom set; anywhere else it would be
# silently ignored. A misspelt family would compile nothing and define a
# TRANSCRIBE_ENABLE_ARCH_* nobody reads, so it is an error.
if(TRANSCRIBE_MODELS AND NOT TRANSCRIBE_MODEL_SET STREQUAL "custom")
    message(WARNING "TRANSCRIBE_MODELS='${TRANSCRIBE_MODELS}' is ignored: it applies only with "
                    "TRANSCRIBE_MODEL_SET=custom (building '${TRANSCRIBE_MODEL_SET}').")
endif()
foreach(_fam IN LISTS _enabled_families)
    if(NOT _fam IN_LIST _all_families)
        message(FATAL_ERROR "TRANSCRIBE_MODELS: unknown family '${_fam}'. Known: ${_all_families}")
    endif()
endforeach()

message(STATUS "transcribe model composite: ${TRANSCRIBE_MODEL_SET} [${_enabled_families}]")

set(TRANSCRIBE_SRCS
    transcribe.cpp
    transcribe-asr.cpp
    transcribe-diarize.cpp
    transcribe-langid.cpp
    transcribe-vad.cpp
    transcribe-turn.cpp
    transcribe-loader.cpp
    transcribe-arch.cpp
    transcribe-meta.cpp
    transcribe-kaldi-fbank.cpp
    transcribe-mel.cpp
    transcribe-model.cpp
    transcribe-tokenizer.cpp
    transcribe-prompting.cpp
    transcribe-phrase-boost.cpp
    transcribe-unicode.cpp
    transcribe-unicode-data.cpp
    transcribe-debug.cpp
    transcribe-env.cpp
    transcribe-flash-policy.cpp
    transcribe-backend.cpp
    transcribe-load-common.cpp
    transcribe-mmap.cpp
    transcribe-weights-util.cpp
    transcribe-bin-loader.cpp
    transcribe-batch-util.cpp
    transcribe-stubs.cpp
    transcribe-activity.cpp
    transcribe-chunking.cpp
    transcribe-earshot.cpp
    transcribe-earshot-engine.cpp
    transcribe-earshot2-engine.cpp
    transcribe-vad-gate.cpp
    transcribe-rnnoise.cpp
    transcribe-denoise.cpp
)

# Per-family source definitions
#
# Each list must name EVERY shared helper the family's files link against —
# conformer/, sanm/, granite_conformer/, causal_lm/ — and not just the ones
# under arch/<family>/. Under TRANSCRIBE_ARCH_DL the list becomes the complete
# source set of a standalone transcribe-arch-<family> module (see the plugin
# block at the bottom of this file), so nothing else supplies those symbols.
# The static build hides the omission: there every enabled family's list is
# concatenated into TRANSCRIBE_SRCS and REMOVE_DUPLICATES leaves one copy of
# each helper, which resolves the references of every family that happens to
# be enabled alongside it.
set(_srcs_parakeet
    arch/parakeet/model.cpp
    arch/parakeet/longform.cpp
    arch/parakeet/multitalker.cpp
    arch/parakeet/capabilities.cpp
    arch/parakeet/weights.cpp
    arch/parakeet/encoder.cpp
    arch/parakeet/decoder.cpp
    conformer/conformer.cpp
)

set(_srcs_cohere
    arch/cohere/model.cpp
    arch/cohere/capabilities.cpp
    arch/cohere/weights.cpp
    arch/cohere/encoder.cpp
    arch/cohere/decoder.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_cohere_v2
    arch/cohere_v2/model.cpp
    arch/cohere_v2/capabilities.cpp
    arch/cohere_v2/weights.cpp
    arch/cohere_v2/encoder.cpp
    arch/cohere_v2/decoder.cpp
    arch/cohere_v2/longform.cpp
    arch/cohere_v2/text.cpp
    arch/cohere_v2/align.cpp
    conformer/conformer.cpp
)

set(_srcs_canary
    arch/canary/model.cpp
    arch/canary/capabilities.cpp
    arch/canary/weights.cpp
    arch/canary/encoder.cpp
    arch/canary/decoder.cpp
    conformer/conformer.cpp
)

set(_srcs_qwen3_asr
    arch/qwen3_asr/model.cpp
    arch/qwen3_asr/capabilities.cpp
    arch/qwen3_asr/weights.cpp
    arch/qwen3_asr/encoder.cpp
    arch/qwen3_asr/decoder.cpp
    arch/qwen3_asr/mel_pack.cpp
    causal_lm/causal_lm.cpp
    # Confucius4-R2T2 is a repackaging of this same encoder/decoder graph, so it
    # ships inside this family rather than as its own plugin: the extra work is
    # package adaptation and text post-processing, not a new network. The
    # adapter rewrites the sibling's `audiocpp.*` metadata and tensor names into
    # the `stt.qwen3_asr.*` / `stt.frontend.*` keys this family's weights loader
    # already reads, so nothing here reaches the runtime until a loader path
    # calls it.
    arch/qwen3_asr/r2t2-package.cpp
    arch/qwen3_asr/r2t2-stream.cpp
    arch/qwen3_asr/r2t2-text.cpp
    # cJSON parses the JSON sidecars the sibling's GGUF embeds (config.json,
    # tokenizer.json). Same vendoring posture as whisper's miniz above: one C
    # file pulled into the family that needs it, not a new dependency.
    third_party/cJSON/cJSON.c
)

set(_srcs_moss
    arch/moss/model.cpp
    arch/moss/capabilities.cpp
    arch/moss/diarize.cpp
    arch/moss/weights.cpp
    arch/moss/encoder.cpp
    arch/moss/decoder.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_sortformer
    arch/sortformer/model.cpp
    arch/sortformer/stream.cpp
    arch/sortformer/weights.cpp
    conformer/conformer.cpp
)

set(_srcs_nemotron3_diar
    arch/nemotron3_diar/model.cpp
    arch/nemotron3_diar/stream.cpp
    arch/nemotron3_diar/weights.cpp
)

set(_srcs_ecapa_tdnn
    arch/ecapa_tdnn/graph.cpp
    arch/ecapa_tdnn/model.cpp
    arch/ecapa_tdnn/weights.cpp
)

set(_srcs_silero_vad
    arch/silero_vad/decoder.cpp
    arch/silero_vad/encoder.cpp
    arch/silero_vad/model.cpp
    arch/silero_vad/weights.cpp
)

set(_srcs_smart_turn
    arch/smart_turn/model.cpp
    arch/whisper/weights.cpp
    arch/whisper/encoder.cpp
    conformer/conformer.cpp
)

set(_srcs_sava
    arch/sava/graph.cpp
    arch/sava/model.cpp
    arch/sava/weights.cpp
)

set(_srcs_voxtral
    arch/voxtral/model.cpp
    arch/voxtral/capabilities.cpp
    arch/voxtral/weights.cpp
    arch/voxtral/encoder.cpp
    arch/voxtral/decoder.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_voxtral_realtime
    arch/voxtral_realtime/model.cpp
    arch/voxtral_realtime/capabilities.cpp
    arch/voxtral_realtime/weights.cpp
    arch/voxtral_realtime/encoder.cpp
    arch/voxtral_realtime/decoder.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_canary_qwen
    arch/canary_qwen/model.cpp
    arch/canary_qwen/capabilities.cpp
    arch/canary_qwen/weights.cpp
    arch/canary_qwen/encoder.cpp
    arch/canary_qwen/decoder.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_whisper
    arch/whisper/model.cpp
    arch/whisper/capabilities.cpp
    arch/whisper/weights.cpp
    arch/whisper/encoder.cpp
    arch/whisper/decoder.cpp
    arch/whisper/bin_load.cpp
    arch/whisper/public.cpp
    conformer/conformer.cpp
    third_party/miniz/miniz.c
)

set(_srcs_moonshine
    arch/moonshine/model.cpp
    arch/moonshine/capabilities.cpp
    arch/moonshine/weights.cpp
    arch/moonshine/encoder.cpp
    arch/moonshine/decoder.cpp
    conformer/conformer.cpp
)

set(_srcs_moonshine_streaming
    arch/moonshine_streaming/model.cpp
    arch/moonshine_streaming/capabilities.cpp
    arch/moonshine_streaming/weights.cpp
    arch/moonshine_streaming/encoder.cpp
    arch/moonshine_streaming/decoder.cpp
    conformer/conformer.cpp
)

set(_srcs_sensevoice
    arch/sensevoice/model.cpp
    arch/sensevoice/capabilities.cpp
    arch/sensevoice/weights.cpp
    arch/sensevoice/encoder.cpp
    sanm/sanm.cpp
    conformer/conformer.cpp
)

set(_srcs_funasr_nano
    arch/funasr_nano/model.cpp
    arch/funasr_nano/capabilities.cpp
    arch/funasr_nano/weights.cpp
    arch/funasr_nano/encoder.cpp
    arch/funasr_nano/decoder.cpp
    arch/funasr_nano/adaptor.cpp
    sanm/sanm.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

set(_srcs_gigaam
    arch/gigaam/model.cpp
    arch/gigaam/capabilities.cpp
    arch/gigaam/weights.cpp
    arch/gigaam/encoder.cpp
    arch/gigaam/decoder.cpp
    arch/gigaam/mel.cpp
    conformer/conformer.cpp
)

set(_srcs_granite
    arch/granite/model.cpp
    arch/granite/diarize.cpp
    arch/granite/capabilities.cpp
    arch/granite/weights.cpp
    arch/granite/encoder.cpp
    arch/granite/projector.cpp
    arch/granite/decoder.cpp
    granite_conformer/shaw_attn.cpp
    conformer/conformer.cpp
    causal_lm/causal_lm.cpp
)

# Granite Speech 5.0 CTC. Shares granite_conformer's Shaw attention with
# the other two granite families and pulls batchnorm / macaron / depthwise
# helpers out of conformer/, so both are named here even though only
# encoder.cpp references them.
set(_srcs_granite5_ctc
    arch/granite5_ctc/model.cpp
    arch/granite5_ctc/capabilities.cpp
    arch/granite5_ctc/weights.cpp
    arch/granite5_ctc/encoder.cpp
    arch/granite5_ctc/decoder.cpp
    granite_conformer/shaw_attn.cpp
    conformer/conformer.cpp
)

set(_srcs_tinyasr
    arch/tinyasr/model.cpp
    arch/tinyasr/stream.cpp
    arch/tinyasr/capabilities.cpp
    arch/tinyasr/weights.cpp
    arch/tinyasr/frontend.cpp
    arch/tinyasr/encoder.cpp
    arch/tinyasr/decoder.cpp
    arch/tinyasr/zap_meta.cpp
    arch/tinyasr/zap_weights.cpp
    arch/tinyasr/zap_encoder.cpp
    arch/tinyasr/zap_decoder.cpp
    conformer/conformer.cpp
)

set(_srcs_granite_nar
    arch/granite_nar/model.cpp
    arch/granite_nar/capabilities.cpp
    arch/granite_nar/weights.cpp
    arch/granite_nar/encoder.cpp
    arch/granite_nar/projector.cpp
    arch/granite_nar/decoder.cpp
    granite_conformer/shaw_attn.cpp
    conformer/conformer.cpp
)

set(_srcs_medasr
    arch/medasr/model.cpp
    arch/medasr/capabilities.cpp
    arch/medasr/weights.cpp
    arch/medasr/encoder.cpp
    conformer/conformer.cpp
)

# parakeet and sortformer call into each other, so under TRANSCRIBE_ARCH_DL
# neither can be a module on its own — each one's plugin is built from this
# union instead (see the plugin block at the bottom of this file).
#
#   parakeet -> sortformer: parakeet's multitalker models embed a Sortformer
#     diarizer. multitalker.cpp calls sf::resolve_stream_params,
#     run_diar_streaming_core and probs_to_speaker_segments, and model.cpp
#     calls init_embedded_diarizer / fuse_embedded_diar_bn — all defined in
#     arch/sortformer/. The calls sit behind TRANSCRIBE_ENABLE_ARCH_SORTFORMER,
#     which the static build can honour because one binary holds both families.
#   sortformer -> parakeet: sortformer's encoder reuses parakeet's Conformer
#     frontend — ParakeetWeights / ParakeetHParams / ParakeetBlock (types) and
#     build_encoder_graph, defined in arch/parakeet/encoder.cpp. These calls
#     are unconditional.
#
# Compiling the sibling's sources also emits its `arch` object (defined
# unconditionally in each family's model.cpp). Nothing references it: a
# plugin's entry point (transcribe-plugin-entry.cpp) names exactly one
# namespace, the one this plugin is being built for.
set(_srcs_parakeet_sortformer
    ${_srcs_parakeet}
    ${_srcs_sortformer}
)
list(REMOVE_DUPLICATES _srcs_parakeet_sortformer)

if(NOT TRANSCRIBE_ARCH_DL)
    foreach(_fam IN LISTS _enabled_families)
        list(APPEND TRANSCRIBE_SRCS ${_srcs_${_fam}})
    endforeach()
    list(REMOVE_DUPLICATES TRANSCRIBE_SRCS)
endif()

# The families whose symbols are actually IN libtranscribe — which is what a
# test linking `transcribe` may reference. tests/CMakeLists.txt gates every
# family-specific test on this (`if("granite" IN_LIST ...)`), so an inert value
# here does not fail the tests: it builds them anyway and the link fails
# instead, in whichever configure happens to exclude that family.
#
# Under TRANSCRIBE_ARCH_DL the answer is the empty list even though families
# are enabled: the core holds no architecture compiled in, so a test that
# referenced family symbols would not link against it. Family-specific tests
# are a static-build affair.
#
# Exported to the parent scope because tests/ is added as a sibling subdirectory
# at the top level, after src/, and this file's scope ends with it.
if(TRANSCRIBE_ARCH_DL)
    set(TRANSCRIBE_ACTIVE_MODELS "")
else()
    set(TRANSCRIBE_ACTIVE_MODELS "${_enabled_families}")
endif()
set(TRANSCRIBE_ACTIVE_MODELS "${TRANSCRIBE_ACTIVE_MODELS}" PARENT_SCOPE)

# The families a model file can be LOADED for, through the public API: the
# compiled-in ones, or under TRANSCRIBE_ARCH_DL the plugins built beside the
# core. Tests that only load fixtures (no family symbols) gate on this one.
set(TRANSCRIBE_LOADABLE_MODELS "${_enabled_families}" PARENT_SCOPE)

add_library(transcribe ${_transcribe_lib_type} ${TRANSCRIBE_SRCS})

if(NOT TRANSCRIBE_ARCH_DL)
    foreach(_fam IN LISTS _enabled_families)
        string(TOUPPER "${_fam}" _fam_upper)
        target_compile_definitions(transcribe PUBLIC TRANSCRIBE_ENABLE_ARCH_${_fam_upper}=1)
    endforeach()
endif()

target_include_directories(transcribe
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    PRIVATE
        # Internal headers (transcribe-loader.h, transcribe-arch.h) live
        # alongside the .cpp files. PRIVATE so they never escape into the
        # public include path.
        ${CMAKE_CURRENT_SOURCE_DIR}
        # Generated build-provenance header (transcribe-build-info.h), produced
        # by the top-level CMakeLists.txt. PRIVATE: it is an internal detail of
        # the build-id string in transcribe.cpp, not part of the public API.
        ${PROJECT_BINARY_DIR}/generated
)

# The C++ standard is set globally (CMAKE_CXX_STANDARD in the top-level file), so
# this is a no-op for the current build — but it is the difference between a
# requirement the build *happens* to satisfy and one the target *declares*: the
# library's own sources use C++23 (std::expected, std::span). PRIVATE, because
# the public headers are C (transcribe-plugin.h's C++ is plain C++98), so a
# project embedding this one keeps its own standard for its own targets. The
# in-tree C++ tests, examples and plugins get C++23 from the global setting.
target_compile_features(transcribe PRIVATE cxx_std_23)

if(TRANSCRIBE_ENABLE_EARSHOT)
    target_compile_definitions(transcribe PUBLIC TRANSCRIBE_ENABLE_EARSHOT=1)
endif()

target_compile_definitions(transcribe
    PRIVATE
        TRANSCRIBE_BUILD
        # Git commit stamped at configure time; surfaced by
        # transcribe_version_commit(). Falls back to "unknown" in the source
        # (see transcribe.cpp) when the build tree has no git metadata.
        TRANSCRIBE_COMMIT="${TRANSCRIBE_BUILD_COMMIT}"
)

if(TRANSCRIBE_GGML_BACKEND_DL)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_GGML_BACKEND_DL)
    if(CMAKE_DL_LIBS)
        target_link_libraries(transcribe PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

# Lets the loader call the Metal capability query behind the AUTO-selection
# gate (see metal_backend_lacks_simdgroup_mm in transcribe-load-common.cpp).
if(GGML_METAL)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_HAS_METAL=1)
endif()

if(TRANSCRIBE_ENABLE_VALIDATION_HOOKS)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_ENABLE_VALIDATION_HOOKS)
endif()

# Static posture: tell transcribe.h to drop the Windows __declspec(dllimport/
# export) decoration. PUBLIC so it reaches both this archive's own TUs and any
# CMake consumer linking `transcribe` (C++ tests/examples) — without it a static
# MSVC consumer that includes transcribe.h links against __imp_* thunks the
# archive never provides (LNK2019). Bindgen/Python FFIs carry no __declspec and
# are unaffected. No-op off Windows/MSVC (the header guard is _WIN32-only).
#
# TRANSCRIBE_SHARED_EMBED builds a SHARED lib, so it must NOT define
# TRANSCRIBE_STATIC (the .dll needs dllexport to generate the .lib import lib).
if(NOT TRANSCRIBE_BUILD_SHARED AND NOT TRANSCRIBE_SHARED_EMBED AND NOT TRANSCRIBE_ARCH_DL)
    target_compile_definitions(transcribe PUBLIC TRANSCRIBE_STATIC)
endif()

# ggml is the runtime substrate. Linked PRIVATE because the public header
# stays ggml-free (callers never include <ggml.h>).
target_link_libraries(transcribe
    PRIVATE
        ggml
)

# TRANSCRIBE_SHARED_EMBED: ggml is STATIC, so its .o (incl. SYCL/CUDA backends)
# link into libtranscribe.so/.dll. Backend targets (ggml-sycl, ggml-cuda, ...)
# set their runtime deps (-fsycl, CUDA::cudart, IntelSYCL::SYCL_CXX, Level Zero,
# DNNL, MKL) as PRIVATE on themselves. `target_link_libraries(ggml PUBLIC
# <backend>)` propagates the backend's .o to ggml's consumers, but PRIVATE
# link deps/options do NOT cross that boundary — so the merged libtranscribe
# link is missing them.
#
# Fix: link the backend targets DIRECTLY to transcribe. This brings each
# backend's own PRIVATE link line (-fsycl, cudart, ...) onto transcribe's link
# step, exactly as a static consumer would need (see transcribe-link.json's
# static `libraries` list: transcribe + ggml + backends + ggml-base).
if(TRANSCRIBE_SHARED_EMBED)
    # transcribe_backend_kinds is defined in cmake/transcribe-backend-kinds.cmake
    # (included later by transcribe-install.cmake at the top level). Include it
    # here so we can resolve backend target names during the src/ configure pass.
    include("${PROJECT_SOURCE_DIR}/cmake/transcribe-backend-kinds.cmake")
    transcribe_backend_kinds(_embed_kinds _embed_backend_targets)
    foreach(_be ${_embed_backend_targets})
        if(TARGET ${_be})
            target_link_libraries(transcribe PRIVATE ${_be})
        endif()
    endforeach()
endif()

if(_has_blas)
    target_include_directories(transcribe PRIVATE ${_transcribe_blas_include_dirs})
    target_link_libraries(transcribe PRIVATE ${_transcribe_extra_libs})
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_HAS_BLAS=1)
endif()

if(PROJECT_VERSION_MAJOR EQUAL 0)
    # Pre-1.0 policy permits ABI changes only on minor releases. Encode that
    # boundary in the shared-library identity so an old raw-C binary fails to
    # load a new incompatible minor instead of silently binding to it.
    set(TRANSCRIBE_SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")
else()
    set(TRANSCRIBE_SOVERSION "${PROJECT_VERSION_MAJOR}")
endif()

set_target_properties(transcribe PROPERTIES
    OUTPUT_NAME transcribe
    POSITION_INDEPENDENT_CODE ON
    # Versions the shared lib (for 0.2.0: libtranscribe.0.2.0.dylib plus the
    # libtranscribe.0.2.dylib compatibility link). Ignored for the static archive. Before 1.0 SOVERSION tracks
    # major.minor because the public ABI policy allows breaks on minor bumps;
    # from 1.0 onward it tracks the major conventionally.
    VERSION   ${PROJECT_VERSION}
    SOVERSION ${TRANSCRIBE_SOVERSION}
)

# miniz (vendored, src/third_party/miniz) provides the deflate compressor for
# Whisper's temperature-fallback compression_ratio metric (HF
# generation_whisper.py:_retrieve_compression_ratio uses
# len(token_bytes) / len(deflate(token_bytes)) to detect decoder token-id
# loops). Replaces system zlib so there is no find_package(ZLIB) / vcpkg
# dependency and nothing extra to stage into the install link manifest.
#
# Trim flags reach both miniz.c and its only consumer (arch/whisper/model.cpp),
# so they are PRIVATE on the target, not per-source:
#   NO_INFLATE_APIS  compress-only (this also makes miniz.h auto-define
#                    MINIZ_NO_ARCHIVE_APIS, so ZIP is off too — defining the
#                    latter here as well would clash with that and warn).
#   NO_STDIO         no file I/O    NO_TIME      no wall-clock
#   NO_ZLIB_COMPATIBLE_NAMES  don't export global compress/crc32/Z_OK/... that
#                             could collide with a real zlib downstream; call
#                             sites use the mz_-prefixed native API instead.
target_compile_definitions(transcribe PRIVATE
    MINIZ_NO_INFLATE_APIS
    MINIZ_NO_STDIO
    MINIZ_NO_TIME
    MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)

# miniz is third-party C; its style trips our -Wshadow/-Wpedantic/-Wextra set.
# Silence warnings for this one translation unit only (-w / MSVC /w wins over
# the project flags transcribe_apply_warnings appends to the whole target).
if(MSVC)
    set_source_files_properties(third_party/miniz/miniz.c PROPERTIES COMPILE_OPTIONS "/W0")
else()
    set_source_files_properties(third_party/miniz/miniz.c PROPERTIES COMPILE_OPTIONS "-w")
endif()

# The RNNoise port keeps nnnoiseless's arithmetic (Rust never fuses a * b + c)
# and its SIMD widths agree bit for bit because nothing is fused. GCC and Clang
# may contract a multiply-add into an FMA wherever the target has one (every
# AArch64 CPU, x86 builds with -mfma / -march=native), which would change its
# output by the rounding of the fused step; keep contraction off for this one
# file. MSVC does not contract under its default /fp:precise.
if(NOT MSVC)
    set_source_files_properties(
        transcribe-rnnoise.cpp
        transcribe-earshot-engine.cpp
        transcribe-earshot2-engine.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
    )
endif()

if(WIN32)
    # Windows toolchains hide M_PI and friends behind _USE_MATH_DEFINES
    # (used by the mel frontends and Whisper's bin loader). MSVC and MinGW
    # both honor it — MinGW's strict-C++17 mode hides M_PI the same way.
    target_compile_definitions(transcribe PRIVATE _USE_MATH_DEFINES)
endif()

# ──────────────────────────────────────────────────────────────────────────
# Embed a Windows VS_VERSION_INFO resource so the build version is viewable
# via file Properties > Details (right-click transcribe.dll) WITHOUT loading
# the DLL. Only the SHARED library gets it: a static archive has no
# file-level Properties view, and the resource would be dead weight there.
# Numeric FILEVERSION derives directly from the integer
# TRANSCRIBE_VERSION_MAJOR/MINOR/PATCH parsed in the top-level CMakeLists.txt
# (no describe-parse fallback needed); the string fields carry the full
# provenance (version | commit | branch | date) for tools that read strings.
# ──────────────────────────────────────────────────────────────────────────
if(WIN32 AND MSVC AND (TRANSCRIBE_BUILD_SHARED OR TRANSCRIBE_SHARED_EMBED))
    set(TRANSCRIBE_RC_FILEVERSION
        "${TRANSCRIBE_VERSION_MAJOR},${TRANSCRIBE_VERSION_MINOR},${TRANSCRIBE_VERSION_PATCH},0")
    set(TRANSCRIBE_RC_FILE "${PROJECT_BINARY_DIR}/generated/transcribe-version.rc")
    configure_file(
        "${PROJECT_SOURCE_DIR}/cmake/transcribe-version.rc.in"
        "${TRANSCRIBE_RC_FILE}"
        @ONLY)
    target_sources(transcribe PRIVATE "${TRANSCRIBE_RC_FILE}")
endif()

transcribe_apply_warnings(transcribe)

# nemotron3_diar/stream.cpp reproduces torch's CPU float arithmetic bit-for-bit
# (Sleef logf, ATen sum order) for the speaker-cache top-k; the compiler must not
# fuse its separate multiplies/adds into FMAs. Clang also honors the in-source
# `#pragma clang fp contract(off)`; GCC needs the flag.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(arch/nemotron3_diar/stream.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# -----------------------------------------------------------------------------
# Dynamic Architecture Plugins (TRANSCRIBE_ARCH_DL)
# -----------------------------------------------------------------------------
if(TRANSCRIBE_ARCH_DL)
    # Architecture plugins link against internal transcribe::* symbols in
    # libtranscribe, so export all symbols on Windows (WINDOWS_EXPORT_ALL_SYMBOLS)
    # and lift the default hidden visibility on Unix/macOS for this target.
    set_target_properties(transcribe PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        C_VISIBILITY_PRESET default
        CXX_VISIBILITY_PRESET default
        VISIBILITY_INLINES_HIDDEN OFF
    )

    add_custom_target(transcribe-plugins COMMENT "Build all enabled architecture plugins")

    # The install rules live at the TOP level (cmake/transcribe-install.cmake,
    # included after add_subdirectory(src)), so the target list has to be
    # promoted out of this directory scope — add_subdirectory() gives this file
    # its own scope and nothing set here is visible there otherwise.
    set(_arch_plugin_targets "")
    # The installed file names (`transcribe-arch-<arch>`), in the same order as
    # the targets above. They are what the install rules must key on — see the
    # prune in cmake/transcribe-install.cmake — and they are NOT the target
    # names whenever a family's directory is not spelled like its architecture.
    set(_arch_plugin_names "")

    foreach(_fam IN LISTS _enabled_families)
        set(_fam_srcs ${_srcs_${_fam}})
        # The mutually-dependent pair shares one source set: a parakeet plugin
        # without sortformer's diarizer and a sortformer plugin without
        # parakeet's encoder would each fail to link.
        if(_fam STREQUAL "parakeet" OR _fam STREQUAL "sortformer")
            set(_fam_srcs ${_srcs_parakeet_sortformer})
        endif()

        # A plugin module's FILE NAME is its lookup key: the loader derives
        # `transcribe-arch-<name>.dll` from the GGUF's `general.architecture`
        # string (transcribe-arch.cpp, find_arch) and finds nothing when the
        # module is named after the source directory instead. Four families
        # are spelled differently on disk than in the GGUF — granite /
        # granite5_ctc / granite_nar / cohere are directories whose
        # architectures are granite_speech / granite_speech5_ctc /
        # granite_speech_nar / cohere_asr — so naming the module after the
        # directory leaves those families unloadable in every DL build (the
        # model fails at open with "unsupported architecture").
        #
        # Read the name out of the family's own model.cpp rather than repeating
        # it here: that string is the exact value the loader compares against,
        # so deriving the file name from it makes the two impossible to
        # desync. The formatting is clang-format's (see the Arch initializer in
        # any src/arch/<family>/model.cpp).
        set(_fam_model_cpp "${CMAKE_CURRENT_SOURCE_DIR}/arch/${_fam}/model.cpp")
        file(STRINGS "${_fam_model_cpp}" _arch_name_lines
            REGEX "^[ \t]*/\\*[ \t]*\\.name[ \t]*=[ \t]*\\*/[ \t]*\"[A-Za-z0-9_]+\"")
        list(LENGTH _arch_name_lines _arch_name_count)
        if(_arch_name_count EQUAL 0)
            message(FATAL_ERROR
                "transcribe: no architecture name found in ${_fam_model_cpp}. The "
                "dynamic plugin's file name must equal the string its Arch is registered "
                "under (the loader compares it against general.architecture), so it is "
                "read from that file's Arch initializer; expected a line of the form "
                "'    /* .name = */ \"family_name\",'.")
        endif()
        list(GET _arch_name_lines 0 _arch_name_line)
        string(REGEX MATCH "\"([A-Za-z0-9_]+)\"" _arch_name_ignored "${_arch_name_line}")
        set(_plugin_name "${CMAKE_MATCH_1}")

        add_library(transcribe-arch-${_fam} SHARED
            ${_fam_srcs}
            transcribe-plugin-entry.cpp
        )
        add_dependencies(transcribe-plugins transcribe-arch-${_fam})
        string(TOUPPER "${_fam}" _fam_upper)
        target_compile_definitions(transcribe-arch-${_fam} PRIVATE
            TRANSCRIBE_BUILD=1
            TRANSCRIBE_ARCH_PLUGIN=1
            # The architecture this module provides, as the loader will ask for
            # it. The entry point stringifies this into plugin->arch_name and
            # the loader stores it as the loaded module's name, which its
            # already-loaded lookup (find_arch step 2) compares against the
            # GGUF's architecture — so it has to be the arch name, not the
            # directory. The namespace below stays the directory's: it names the
            # `transcribe::<ns>::arch` symbol the entry point exports.
            TRANSCRIBE_PLUGIN_ARCH_NAME=${_plugin_name}
            TRANSCRIBE_PLUGIN_ARCH_NS=${_fam}
            TRANSCRIBE_ENABLE_ARCH_${_fam_upper}=1
        )
        if(_fam STREQUAL "parakeet" OR _fam STREQUAL "sortformer")
            target_compile_definitions(transcribe-arch-${_fam} PRIVATE TRANSCRIBE_ENABLE_ARCH_SORTFORMER=1)
        endif()
        target_include_directories(transcribe-arch-${_fam}
            PUBLIC
                $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${PROJECT_BINARY_DIR}/generated
        )
        target_link_libraries(transcribe-arch-${_fam} PRIVATE transcribe ggml)
        if(_has_blas)
            target_compile_definitions(transcribe-arch-${_fam} PRIVATE TRANSCRIBE_HAS_BLAS=1)
            target_include_directories(transcribe-arch-${_fam} PRIVATE ${_transcribe_blas_include_dirs})
            target_link_libraries(transcribe-arch-${_fam} PRIVATE ${_transcribe_extra_libs})
        endif()
        if(_fam STREQUAL "whisper")
            target_compile_definitions(transcribe-arch-${_fam} PRIVATE
                MINIZ_NO_INFLATE_APIS
                MINIZ_NO_STDIO
                MINIZ_NO_TIME
                MINIZ_NO_ZLIB_COMPATIBLE_NAMES
            )
        endif()
        if(WIN32)
            target_compile_definitions(transcribe-arch-${_fam} PRIVATE _USE_MATH_DEFINES)
        endif()
        set_target_properties(transcribe-arch-${_fam} PROPERTIES
            OUTPUT_NAME "transcribe-arch-${_plugin_name}"
            PREFIX ""
            POSITION_INDEPENDENT_CODE ON
        )
        transcribe_apply_warnings(transcribe-arch-${_fam})
        list(APPEND _arch_plugin_targets transcribe-arch-${_fam})
        list(APPEND _arch_plugin_names "transcribe-arch-${_plugin_name}")
    endforeach()

    set(TRANSCRIBE_ARCH_PLUGIN_TARGETS "${_arch_plugin_targets}" PARENT_SCOPE)
    # File stems, for the install rules that glob the prefix (the prune) and for
    # the link manifest's arch_plugins list. Kept separate from the target list
    # above because the two differ wherever a family directory is not spelled
    # like its architecture.
    set(TRANSCRIBE_ARCH_PLUGIN_NAMES "${_arch_plugin_names}" PARENT_SCOPE)
endif()
