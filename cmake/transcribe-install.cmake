# Install rules for consuming the C library OUTSIDE Python packaging —
# the foundation the Rust -sys crate's build.rs (and any plain C/C++
# consumer) builds on. Included from the top-level CMakeLists.txt when
# TRANSCRIBE_INSTALL is ON (default for top-level non-SKBUILD builds; the
# Python wheel has its own component-filtered install in
# python-wheel-install.cmake).
#
# What `cmake --install` produces:
#   include/   transcribe.h, transcribe.abihash, transcribe/*.h
#              (plus ggml's public headers via ggml's own install rules)
#   lib/       libtranscribe (static or shared per TRANSCRIBE_BUILD_SHARED)
#              + ggml/ggml-base/backend libs (ggml's own install rules)
#              + transcribe-link.json (the link manifest, see below)
#   bin/       transcribe-arch-<family> plugins on Windows (RUNTIME), beside
#              transcribe.dll; on Unix they land in lib/ beside libtranscribe
#              (TRANSCRIBE_ARCH_DL builds only — see the architecture-plugin
#              block below)
#
# transcribe-link.json is the machine-readable link interface for non-CMake
# consumers: which archives to link in which order, plus the system
# libraries/frameworks/flags they drag in. It is generated from the
# configured build (backend set, OpenMP/BLAS posture), not hardcoded by the
# consumer — the whisper-rs drift class this avoids. The link-smoke CI lane
# (scripts/ci/link_smoke.py) compiles a toy C consumer from NOTHING but this
# manifest, in both postures, so a wrong manifest is a red check, not a
# downstream surprise.
#
# Windows note: the static-posture system-library translation below is
# provisional (MSVC has no -framework/-lstdc++); it gets exercised and completed
# when the Rust branch does its MSVC shakeout. The smoke lanes cover linux +
# macos. (miniz is vendored into libtranscribe, so there is no external
# compression library to translate here anymore.)

include(GNUInstallDirs)
include("${CMAKE_CURRENT_LIST_DIR}/transcribe-backend-kinds.cmake")

# --- headers + the ABI digest ------------------------------------------------
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/transcribe.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/transcribe.abihash"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/transcribe"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")

# --- translated probability policy attribution -------------------------------
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/silero_vad/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.silero_vad)

# --- fork components compiled into libtranscribe -------------------------------
# Earshot's weights, RNNoise's model (BSD-3-Clause: the notice must travel with
# binaries), cJSON and the audio.cpp ports ship inside every build; their texts
# go next to Silero's. See THIRD-PARTY-LICENSES.md.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/licenses/earshot-MIT.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.earshot)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/licenses/rnnoise-nnnoiseless-BSD-3-Clause.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.rnnoise)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/cJSON/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.cjson)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/licenses/audio-cpp-Apache-2.0.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.audio-cpp)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/licenses/tinyasr-Apache-2.0.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/transcribe
    RENAME LICENSE.tinyasr)

# --- libtranscribe ------------------------------------------------------------
# ggml's own install rules cover ggml / ggml-base. They ALSO declare an install
# for each backend module, but ggml_add_backend_library() uses `LIBRARY
# DESTINATION` only — and a MODULE library's .dll is the RUNTIME artifact on
# Windows, so that rule installs nothing there: the loadable ggml-*.dll backend
# modules never reach bin/, leaving a shared/dynamic-backends install with zero
# compute backends next to libtranscribe. We re-install their RUNTIME artifact
# below (mirrors what python-wheel-install.cmake already does for the wheel).
# In shared mode, give every library a self-referential rpath so the
# installed lib dir is self-contained: under RUNPATH semantics the LOADING
# object's rpath resolves its deps, so libtranscribe needs $ORIGIN to find
# its sibling libggml*, not just the consumer binary.
transcribe_backend_kinds(_kinds _backend_targets)
if(TRANSCRIBE_BUILD_SHARED OR TRANSCRIBE_SHARED_EMBED)
    set(_rpath_targets transcribe)
    if(TRANSCRIBE_BUILD_SHARED)
        list(APPEND _rpath_targets ggml ggml-base ${_backend_targets})
    endif()
    foreach(_tgt ${_rpath_targets})
        if(TARGET ${_tgt})
            if(APPLE)
                set_property(TARGET ${_tgt} PROPERTY INSTALL_RPATH "@loader_path")
            else()
                set_property(TARGET ${_tgt} PROPERTY INSTALL_RPATH "$ORIGIN")
            endif()
        endif()
    endforeach()
endif()
# In shared/embed builds we install LIBRARY (.so/.dylib), RUNTIME (Windows
# .dll), and ARCHIVE. On Linux ARCHIVE is the .a static archive (~1GB for
# CUDA) which prebuilt consumers never need, so we skip it. On Windows ARCHIVE
# is the .lib import library (tiny, ~5KB-5MB) which IS needed for linking, so
# it must be installed. CMake classifies a Windows .dll's companion .lib as
# ARCHIVE, not LIBRARY -- hence the platform split.
#
# In static builds the .a IS the primary artifact, so ARCHIVE is always
# installed there.
if(TRANSCRIBE_BUILD_SHARED OR TRANSCRIBE_SHARED_EMBED)
    if(WIN32)
        install(TARGETS transcribe
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    else()
        install(TARGETS transcribe
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
else()
    install(TARGETS transcribe
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# Install the ggml backend MODULE libraries beside libtranscribe on Windows.
# In CMake's install() model a MODULE library is a LIBRARY artifact on EVERY
# platform — Windows included; its .dll is NOT a RUNTIME artifact — so the
# destination must be LIBRARY. A RUNTIME-only destination hard-errors at configure
# with "install TARGETS given no LIBRARY DESTINATION for module target ...", which
# broke every Windows dynamic-backends configure. With LIBRARY DESTINATION the
# loadable ggml-cpu-*/ggml-vulkan DLLs land in GGML_BACKEND_DIR — the directory
# holding libtranscribe (bin on Windows; set in the top-level CMakeLists) — so
# they sit next to transcribe.dll where the package-local loader scans.
# `_backend_targets` (from transcribe_backend_kinds above) is the full module set,
# incl. every CPU ISA variant. RUNTIME is kept too as a harmless belt-and-braces.
# No-op on Unix, where ggml's own LIBRARY rule already installs the .so.
if(WIN32 AND TRANSCRIBE_GGML_BACKEND_DL AND _backend_targets)
    install(TARGETS ${_backend_targets}
            LIBRARY DESTINATION ${GGML_BACKEND_DIR}
            RUNTIME DESTINATION ${GGML_BACKEND_DIR})
endif()

# --- architecture plugins (TRANSCRIBE_ARCH_DL) --------------------------------
# The architecture plugins ARE the model support in a DL build: libtranscribe
# ships with no architectures compiled in and resolves every one of them by
# loading `transcribe-arch-<arch>` at model-open time. Without an install
# rule here the core installs alone, and every model fails to open with "no
# architecture for ..." — the plugin dirs the runtime probes (next to
# libtranscribe, <app_dir>/arch, TRANSCRIBE_ARCH_DIR) stay empty forever, so the
# `cmake --install`-then-consume path (the Rust -sys crate's staging, the wheel,
# any non-CMake consumer) silently produces a runtime that can load nothing.
#
# `<arch>` is the architecture's registered name — the string the loader
# compares against the model's `general.architecture` — which is the family
# directory's name for fifteen families and not for four of them (granite ->
# granite_speech, granite_nar -> granite_speech_nar, cohere -> cohere_asr,
# granite5_ctc -> granite_speech5_ctc).
# src/CMakeLists.txt reads it out of each family's model.cpp and hands the
# resulting file names over in TRANSCRIBE_ARCH_PLUGIN_NAMES.
#
# Destination mirrors libtranscribe exactly, because "next to libtranscribe" is
# the first directory the loader probes and the one both Handy's DLL staging and
# the link manifest point at: RUNTIME (the .dll) -> BINDIR on Windows, which is
# where GGML_BACKEND_DIR puts transcribe.dll; LIBRARY (.so/.dylib) -> LIBDIR
# everywhere else, where libtranscribe.so lives. CMake classifies a Windows
# .dll's companion import library as ARCHIVE, so that goes to LIBDIR beside
# transcribe's own import lib (see the TRANSCRIBE_BUILD_SHARED block above).
if(TRANSCRIBE_ARCH_DL AND TRANSCRIBE_ARCH_PLUGIN_TARGETS)
    # Each plugin links libtranscribe, so on Unix it needs the same
    # self-referential rpath its dependency has (the loop above only covers
    # transcribe/ggml/backends).
    if(APPLE)
        set_property(TARGET ${TRANSCRIBE_ARCH_PLUGIN_TARGETS}
            PROPERTY INSTALL_RPATH "@loader_path")
    elseif(UNIX)
        set_property(TARGET ${TRANSCRIBE_ARCH_PLUGIN_TARGETS}
            PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()

    if(WIN32)
        install(TARGETS ${TRANSCRIBE_ARCH_PLUGIN_TARGETS}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
        set(_arch_plugin_dir_json "\"${CMAKE_INSTALL_BINDIR}\"")
    else()
        install(TARGETS ${TRANSCRIBE_ARCH_PLUGIN_TARGETS}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
        set(_arch_plugin_dir_json "\"${CMAKE_INSTALL_LIBDIR}\"")
    endif()
    message(STATUS
        "transcribe install: ${TRANSCRIBE_ARCH_PLUGIN_NAMES} "
        "(architecture plugins)")
else()
    set(_arch_plugin_dir_json null)
endif()

# Prune the plugins this configure does not install.
#
# install(TARGETS) above adds THIS configure's modules but removes nothing, so
# reconfiguring one build directory from `full` to `minimal-multilingual`
# leaves the other fifteen target files in the prefix: no install rule names
# them any more, and no other step sweeps them. Keeping them is not harmless
# weight. The runtime resolves a plugin by family NAME at model-open time, so a
# prefix holding leftovers serves a module compiled from a different source
# revision than the core it links against — precisely the mismatch dlopen
# cannot detect. A custom set with no families is the same bug with an empty
# keep list, so this runs for every DL configure rather than only the ones that
# install something.
#
# Both destinations are swept, because a plugin's files span them: Windows puts
# the .dll in BINDIR and its import library (CMake calls it ARCHIVE) in LIBDIR,
# Unix the versioned .so/.dylib in LIBDIR. The globs are anchored on the plugin
# name prefix, so no other library in those directories can be a candidate.
#
# The keep list is the INSTALLED FILE NAMES (TRANSCRIBE_ARCH_PLUGIN_NAMES), not
# the target names: a module is named after its architecture, and four families
# are spelled differently on disk than in CMake (granite -> granite_speech,
# granite_nar -> granite_speech_nar, cohere -> cohere_asr, granite5_ctc ->
# granite_speech5_ctc). Keying this on target names would make the prune delete
# the very modules this configure just installed.
if(TRANSCRIBE_ARCH_DL)
    set(_arch_plugin_keep ${TRANSCRIBE_ARCH_PLUGIN_NAMES})
    install(CODE "
        set(_keep \"${_arch_plugin_keep}\")
        foreach(_arch_dir IN ITEMS
            \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}\"
            \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\")
            file(GLOB _arch_files
                \"\${_arch_dir}/transcribe-arch-*\"
                \"\${_arch_dir}/libtranscribe-arch-*\")
            foreach(_arch_file IN LISTS _arch_files)
                get_filename_component(_arch_name \"\${_arch_file}\" NAME)
                # transcribe-arch-<family>.dll / libtranscribe-arch-<family>.so.0
                # A family is a CMake option suffix ([A-Za-z0-9_]+), so the
                # first dot in the file name is always the extension boundary.
                if(_arch_name MATCHES \"^(lib)?(transcribe-arch-[^.]*)\")
                    set(_arch_stem \"\${CMAKE_MATCH_2}\")
                else()
                    continue()
                endif()
                if(NOT _arch_stem IN_LIST _keep)
                    file(REMOVE \"\${_arch_file}\")
                    message(STATUS
                        \"transcribe install: pruned stale plugin \${_arch_name}\")
                endif()
            endforeach()
        endforeach()
    ")
endif()

# --- the link manifest (transcribe-link.json) --------------------------------
set(_libraries transcribe)
set(_library_paths "")
set(_system_libs "")
set(_frameworks "")
set(_link_flags "")

if(NOT TRANSCRIBE_BUILD_SHARED AND NOT TRANSCRIBE_SHARED_EMBED)
    # Static: the consumer links the whole archive set. Order is
    # single-pass-ld safe: each archive's undefined refs resolve in a later
    # one (transcribe -> ggml -> backends -> ggml-base).
    list(APPEND _libraries ggml ${_backend_targets} ggml-base)

    # The archives are C++; the consumer may be C or Rust.
    if(APPLE)
        list(APPEND _system_libs c++ m)
    elseif(WIN32)
        # MSVC links the CRT and the C++ runtime implicitly. ggml-cpu reads the
        # registry for CPU feature detection (RegOpenKeyEx/RegCloseKey), so the
        # static consumer must pull in advapi32 — ggml's own CMake never links
        # it (it rides MSVC default-lib auto-linking the manifest reconstruction
        # loses).
        list(APPEND _system_libs advapi32)
    elseif(UNIX)
        list(APPEND _system_libs stdc++ m pthread dl)
    endif()

    # Translate libtranscribe's PRIVATE link list (the configure-time truth
    # for OpenMP / Accelerate / system BLAS) into consumer terms. The deflate
    # compressor (miniz) is vendored straight into libtranscribe, so it never
    # appears here.
    get_target_property(_transcribe_links transcribe LINK_LIBRARIES)
    foreach(_dep IN LISTS _transcribe_links)
        if(_dep STREQUAL "OpenMP::OpenMP_CXX")
            list(APPEND _link_flags -fopenmp)
        elseif(_dep MATCHES "^-framework (.+)$")
            list(APPEND _frameworks "${CMAKE_MATCH_1}")
        elseif(_dep MATCHES "\\.(a|so[.0-9]*|dylib|tbd|lib)$")
            # Absolute paths (e.g. find_package(BLAS) results).
            list(APPEND _library_paths "${_dep}")
        endif()
    endforeach()

    # Per-backend system dependencies the ggml archives drag in.
    if("metal" IN_LIST _kinds)
        list(APPEND _frameworks Foundation Metal MetalKit)
    endif()
    if("blas" IN_LIST _kinds AND APPLE)
        list(APPEND _frameworks Accelerate)
    endif()
    if("vulkan" IN_LIST _kinds)
        # The Vulkan import library's basename is platform-specific: Windows'
        # LunarG SDK ships `vulkan-1.lib` (the import lib for the
        # driver-installed vulkan-1.dll loader); every other platform links
        # `libvulkan`. Emit the right name per-OS so a non-CMake consumer
        # reconstructing the link line from this manifest resolves it — a bare
        # `vulkan` becomes `vulkan.lib` on MSVC, which the SDK does not provide,
        # so the link dies with LNK1181.
        if(WIN32)
            list(APPEND _system_libs vulkan-1)
        else()
            list(APPEND _system_libs vulkan)
        endif()
        if(NOT TRANSCRIBE_GGML_BACKEND_DL AND NOT GGML_VULKAN_SHADERC_SHARED)
            # ggml 1.3.0 compiles Vulkan shaders on demand with shaderc and
            # installs this combined archive alongside static ggml-vulkan.
            list(APPEND _libraries ggml-vulkan-shaderc-combined)
        endif()
    endif()
    if("cuda" IN_LIST _kinds)
        # ggml-cuda is an archive in this posture, so the consumer must also
        # link what ggml-cuda links: the CUDA runtime, cuBLAS (which brings
        # cublasLt) and, unless GGML_CUDA_NO_VMM, the driver API. Those are
        # CUDA:: imported targets scoped to ggml-cuda's directory, so find the
        # same toolkit here and record them as absolute paths.
        find_package(CUDAToolkit REQUIRED)
        set(_cuda_libs cudart cublas cublasLt)
        if(NOT GGML_CUDA_NO_VMM)
            list(APPEND _cuda_libs cuda_driver)
        endif()
        foreach(_cuda_lib IN LISTS _cuda_libs)
            if(NOT TARGET CUDA::${_cuda_lib})
                message(FATAL_ERROR
                    "transcribe install: could not resolve CUDA library "
                    "${_cuda_lib} for the static link manifest")
            endif()
            # A driver stub (build host without an NVIDIA driver) is imported
            # as IMPORTED_IMPLIB: a link-time input, never a runtime path.
            get_target_property(_cuda_path CUDA::${_cuda_lib} IMPORTED_LOCATION)
            if(NOT _cuda_path)
                get_target_property(_cuda_path CUDA::${_cuda_lib} IMPORTED_IMPLIB)
            endif()
            list(APPEND _library_paths "${_cuda_path}")
        endforeach()
    endif()
    if("rocm" IN_LIST _kinds)
        # ggml-hip is an archive in this posture, but its HIP/rocBLAS/hipBLAS
        # dependencies are shared ROCm SDK libraries. CMake propagates those
        # imported targets while linking in-tree executables; an installed
        # non-CMake consumer has only this manifest, so record absolute paths
        # rather than assuming /opt/rocm/lib is in its linker search path.
        if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
            set(_rocm_root "$ENV{ROCM_PATH}")
        elseif(EXISTS "/opt/rocm")
            set(_rocm_root "/opt/rocm")
        else()
            set(_rocm_root "/usr")
        endif()
        foreach(_rocm_lib IN ITEMS amdhip64 rocblas hipblas)
            unset(_transcribe_rocm_library CACHE)
            unset(_transcribe_rocm_library)
            find_library(_transcribe_rocm_library
                NAMES ${_rocm_lib}
                HINTS "${_rocm_root}/lib" "${_rocm_root}/lib64")
            if(NOT _transcribe_rocm_library)
                message(FATAL_ERROR
                    "transcribe install: could not resolve ROCm library "
                    "${_rocm_lib} for the static link manifest")
            endif()
            list(APPEND _library_paths "${_transcribe_rocm_library}")
        endforeach()

        # Some HIP packages add compiler-rt builtins directly to hip::host's
        # interface. hip::host is created in ggml-hip's directory and imported
        # targets are directory-scoped, so it normally is not visible here.
        # Query it when a package promotes it to global; otherwise reproduce
        # hip-config.cmake's compiler query using CMake's HIP compiler.
        if(TARGET hip::host)
            get_target_property(_hip_host_links hip::host INTERFACE_LINK_LIBRARIES)
            foreach(_hip_host_link IN LISTS _hip_host_links)
                if(IS_ABSOLUTE "${_hip_host_link}" AND EXISTS "${_hip_host_link}")
                    list(APPEND _library_paths "${_hip_host_link}")
                endif()
            endforeach()
        elseif(CMAKE_HIP_COMPILER)
            execute_process(
                COMMAND "${CMAKE_HIP_COMPILER}"
                    -print-libgcc-file-name --rtlib=compiler-rt
                OUTPUT_VARIABLE _hip_compiler_rt
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE _hip_compiler_rt_result)
            if(_hip_compiler_rt_result EQUAL 0
                    AND IS_ABSOLUTE "${_hip_compiler_rt}"
                    AND EXISTS "${_hip_compiler_rt}")
                list(APPEND _library_paths "${_hip_compiler_rt}")
            endif()
        endif()
        list(REMOVE_DUPLICATES _library_paths)
    endif()
    if(_frameworks)
        list(REMOVE_DUPLICATES _frameworks)
    endif()
    if(_system_libs)
        list(REMOVE_DUPLICATES _system_libs)
    endif()
endif()
# Shared: the consumer links libtranscribe alone; the ggml libraries are
# runtime dependencies resolved through the rpaths set above.

set(_metal_embed false)
if("metal" IN_LIST _kinds AND GGML_METAL_EMBED_LIBRARY)
    set(_metal_embed true)
endif()
if(TRANSCRIBE_BUILD_SHARED OR TRANSCRIBE_SHARED_EMBED)
    set(_shared_json true)
else()
    set(_shared_json false)
endif()
if(TRANSCRIBE_ARCH_DL)
    set(_arch_dl_json true)
else()
    set(_arch_dl_json false)
endif()
if(TRANSCRIBE_GGML_BACKEND_DL)
    set(_backend_dl_json true)
    # ggml installs backend MODULES to GGML_BACKEND_DIR when set, else to
    # bin/. Record where, so a consumer knows what directory to hand to
    # transcribe_init_backends() (DL builds compile in NO backends — without
    # that call the process has zero devices).
    if(GGML_BACKEND_DIR)
        set(_module_dir_json "\"${GGML_BACKEND_DIR}\"")
    else()
        set(_module_dir_json "\"${CMAKE_INSTALL_BINDIR}\"")
    endif()
else()
    set(_backend_dl_json false)
    set(_module_dir_json null)
endif()

# JSON list helper: emits `"a", "b"` (empty list -> empty string -> []).
function(_transcribe_json_strings out)
    set(_quoted "")
    foreach(_item IN LISTS ARGN)
        list(APPEND _quoted "\"${_item}\"")
    endforeach()
    list(JOIN _quoted ", " _joined)
    set(${out} "${_joined}" PARENT_SCOPE)
endfunction()
_transcribe_json_strings(_kinds_json ${_kinds})
_transcribe_json_strings(_libraries_json ${_libraries})
_transcribe_json_strings(_library_paths_json ${_library_paths})
_transcribe_json_strings(_system_libs_json ${_system_libs})
_transcribe_json_strings(_frameworks_json ${_frameworks})
_transcribe_json_strings(_link_flags_json ${_link_flags})
_transcribe_json_strings(_arch_plugins_json ${TRANSCRIBE_ARCH_PLUGIN_NAMES})

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/transcribe-link.json"
"{
  \"version\": \"${PROJECT_VERSION}\",
  \"commit\": \"${TRANSCRIBE_BUILD_COMMIT}\",
  \"shared\": ${_shared_json},
  \"backend_dl\": ${_backend_dl_json},
  \"module_dir\": ${_module_dir_json},
  \"arch_dl\": ${_arch_dl_json},
  \"arch_plugins\": [${_arch_plugins_json}],
  \"arch_plugin_dir\": ${_arch_plugin_dir_json},
  \"backends\": [${_kinds_json}],
  \"metal_embed\": ${_metal_embed},
  \"include_dir\": \"${CMAKE_INSTALL_INCLUDEDIR}\",
  \"lib_dir\": \"${CMAKE_INSTALL_LIBDIR}\",
  \"libraries\": [${_libraries_json}],
  \"library_paths\": [${_library_paths_json}],
  \"system_libs\": [${_system_libs_json}],
  \"frameworks\": [${_frameworks_json}],
  \"link_flags\": [${_link_flags_json}]
}
")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/transcribe-link.json"
    DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRANSCRIBE_SHARED_EMBED)
    set(_install_mode "shared-embed")
elseif(TRANSCRIBE_BUILD_SHARED)
    set(_install_mode "shared")
else()
    set(_install_mode "static")
endif()

message(STATUS
    "transcribe install: ${PROJECT_VERSION} mode=${_install_mode} "
    "backends: ${_kinds} (link manifest: lib/transcribe-link.json)")
