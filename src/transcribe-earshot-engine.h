// transcribe-earshot-engine.h - Earshot VAD scoring engine (2.0.0 default, 1.2.2 opt-in).
//
// Both networks (pykeio/earshot, MIT OR Apache-2.0) score 16 ms frames (256
// samples) of 16 kHz mono audio with bundled weights so nothing is loaded from
// disk:
//   - Version::V2 (default): Earshot 2.0.0 — 19 KB fixed-point network (0.946
//     F1 across 6.8h AMI/VoxConverse/TEN, 1.4-1.75x faster than 1.2.2).
//     Ported from audio.cpp #1519 with fused per-ISA streaming and zero-OpenMP
//     persistent-barrier batch scoring.
//   - Version::V1 (opt-in / TRANSCRIBE_EARSHOT_VERSION=1): Earshot 1.2.2 —
//     254 KB minGRU network ported from audio.cpp #1095 / #1102.
//
// Kernels come in three instruction sets picked at run time: a baseline
// (SSE2 on x86-64, NEON on ARM64, scalar elsewhere), AVX2, and AVX-512
// (F + BW + VNNI). Scores are bit-identical across sets, compilers, thread
// counts and streaming vs batch.
#pragma once

#include <cstdint>
#include <memory>

namespace transcribe::earshot {

inline constexpr int32_t k_sample_rate   = 16000;
inline constexpr int64_t k_frame_samples = 256;  // 16 ms

// Kernel set. Auto picks the widest one this build and CPU support; the
// TRANSCRIBE_EARSHOT_ISA environment variable (baseline | avx2 | avx512) caps
// Auto for benchmarks and tests.
enum class Isa : uint8_t { Auto, Baseline, Avx2, Avx512 };

// Earshot network version. Auto defaults to V2 (Earshot 2.0.0); the
// TRANSCRIBE_EARSHOT_VERSION environment variable (1 | v1 | 1.2.2 | 2 | v2 |
// 2.0.0) selects the default for A/B tests and rollback.
enum class Version : uint8_t { Auto, V1, V2 };

// Whether this build and CPU can run `isa` (Auto and Baseline always can).
bool         isa_supported(Isa isa) noexcept;
// Auto -> the widest supported set (after the environment cap); an explicit
// set this build or CPU cannot run falls back to Baseline.
Isa          resolve_isa(Isa requested) noexcept;
// "auto", "baseline", "avx2" or "avx512".
const char * isa_name(Isa isa) noexcept;

// Auto -> V2 unless TRANSCRIBE_EARSHOT_VERSION=1/v1/1.2.2.
Version      resolve_version(Version requested = Version::Auto) noexcept;
// "auto", "v1" or "v2".
const char * version_name(Version version) noexcept;

// Streaming detector: one 256-sample frame per call, recurrent state carried
// between calls. Mirrors upstream earshot::Detector. Samples are expected in
// [-1, 1]; callers clamp.
class Detector {
  public:
    explicit Detector(Isa isa = Isa::Auto, Version version = Version::Auto);
    ~Detector();
    Detector(Detector &&) noexcept;
    Detector & operator=(Detector &&) noexcept;
    Detector(const Detector &)             = delete;
    Detector & operator=(const Detector &) = delete;

    void  reset() noexcept;
    float predict(const float * frame) noexcept;  // k_frame_samples samples

    Isa isa() const noexcept { return isa_; }

    Version version() const noexcept { return version_; }

  private:
    struct State;
    std::unique_ptr<State> state_;
    Isa                    isa_;
    Version                version_;
};

// Score every complete frame of `n_samples` samples into out[0 .. n_samples /
// k_frame_samples). Equivalent to feeding the frames to a fresh Detector, with
// the front end, the conv stack and the matrix products spread over
// `n_threads` (<= 1: the calling thread only). Throws only std::bad_alloc /
// std::system_error.
void score_frames(const float * samples,
                  int64_t       n_samples,
                  int           n_threads,
                  float *       out,
                  Isa           isa     = Isa::Auto,
                  Version       version = Version::Auto);

}  // namespace transcribe::earshot
