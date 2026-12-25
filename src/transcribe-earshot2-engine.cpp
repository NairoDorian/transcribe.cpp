// transcribe-earshot2-engine.cpp - Earshot 2.0.0 VAD scoring engine with
// per-ISA SIMD kernels (baseline SSE2/NEON/scalar, AVX2, AVX-512 F+BW+VNNI).
//
// Ported from 0xShug0/audio.cpp #1519 (native C++ port of pykeio/earshot 2.0.0,
// MIT OR Apache-2.0). Fork improvements:
//   - Embedded weights/tables (earshot2-weights.inl, ~31 KB) — zero external files.
//   - Fused per-ISA predict_frame() eliminating 6 of 7 indirect calls per frame.
//   - Zero-OpenMP persistent std::barrier worker team reused across all blocks
//     in score_frames().
//   - Contiguous per-worker frontend slices in drive_slice() paying the 4-frame
//     warmup once per worker per block instead of once per 64-frame tile.
//
// Scores are Q15 values divided by 32768 and match upstream Earshot 2.0.0's
// ScalarPredictor + FloatPreprocessor bit for bit across all ISAs, thread
// counts, and streaming vs batch. Strict IEEE arithmetic is required: this file
// must be compiled without FMA contraction (-ffp-contract=off / fp_contract(off)).

#include "transcribe-batch-util.h"
#include "transcribe-earshot-engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

// clang-format off

#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define EARSHOT_SSE2 1
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define EARSHOT_X86_DISPATCH 1
#endif
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define EARSHOT_NEON 1
#endif

#if defined(EARSHOT_X86_DISPATCH) && defined(__clang__)
#define EARSHOT_PUSH_AVX2 _Pragma("clang attribute push(__attribute__((target(\"avx2\"))), apply_to = function)")
#define EARSHOT_PUSH_AVX512 \
    _Pragma("clang attribute push(__attribute__((target(\"avx2,avx512f,avx512bw,avx512vnni\"))), apply_to = function)")
#define EARSHOT_POP_TARGET _Pragma("clang attribute pop")
#elif defined(EARSHOT_X86_DISPATCH) && defined(__GNUC__)
#define EARSHOT_PUSH_AVX2 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2\")")
#define EARSHOT_PUSH_AVX512 _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,avx512f,avx512bw,avx512vnni\")")
#define EARSHOT_POP_TARGET _Pragma("GCC pop_options")
#else
#define EARSHOT_PUSH_AVX2
#define EARSHOT_PUSH_AVX512
#define EARSHOT_POP_TARGET
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define EARSHOT_INLINE __forceinline
#elif defined(__GNUC__)
#define EARSHOT_INLINE inline __attribute__((always_inline))
#else
#define EARSHOT_INLINE inline
#endif

#if defined(__clang__)
#define EARSHOT_KEEP_LOOP _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
#define EARSHOT_KEEP_LOOP _Pragma("GCC unroll 1")
#else
#define EARSHOT_KEEP_LOOP
#endif

// clang-format on

#include "earshot2-weights.inl"

namespace transcribe::earshot::v2 {
namespace {

inline constexpr int64_t kFrameSize     = k_frame_samples;              // 256
inline constexpr int64_t kContextFrames = 3;
inline constexpr int64_t kWindowSize    = kFrameSize * kContextFrames;  // 768
inline constexpr int64_t kPacked        = kWindowSize / 2;              // 384
inline constexpr int64_t kBins          = kPacked + 1;                  // 385
inline constexpr int64_t kMels          = 40;
inline constexpr int64_t kMelPadded     = 48;
inline constexpr int64_t kMelBatches    = (kMels + 1 + 3) / 4;  // 11
inline constexpr int64_t kMelSums       = 4 * kMelBatches + 8;  // 52
inline constexpr int64_t kConvChannels  = 16;
inline constexpr int64_t kRnnInput      = 80;
inline constexpr int64_t kHidden        = 64;
inline constexpr int64_t kGates         = kHidden / 2;       // 32
inline constexpr int64_t kRnnRows       = kGates + kHidden;  // 96
inline constexpr int64_t kHeadHidden    = 32;
inline constexpr int64_t kSigmoidSize   = 177;

constexpr float   kPreEmphasis    = 0.97f;
constexpr float   kFrac1Sqrt2     = 0.70710678118654752440f;
constexpr float   kHalfSqrt3      = 0.8660254f;
constexpr int32_t kLog2Sub2Offset = (127 << 16) + (2 << 16);
constexpr int32_t kFeatureMinQ16  = -40 * 65536;
constexpr int64_t kContextPad     = 32;
constexpr int64_t kBatchBlock     = 4096;
constexpr int64_t kBatchTile      = 64;

template <int64_t InDim> struct EarshotRnnLayer {
    alignas(64) std::array<int16_t, InDim * kRnnRows> pairs{};
    alignas(64) std::array<int16_t, kHidden> u{};
    alignas(64) std::array<int32_t, kGates> rate{};
    alignas(64) std::array<int16_t, kHidden> h0{};
};

struct EarshotWeights {
    alignas(64) std::array<float, kWindowSize> hann{};
    alignas(64) std::array<float, 7 * 48> radix8_re{};
    alignas(64) std::array<float, 7 * 48> radix8_im{};
    alignas(64) std::array<float, 3 * 12> radix4_48_re{};
    alignas(64) std::array<float, 3 * 12> radix4_48_im{};
    alignas(64) std::array<float, 3 * 3> radix4_12_re{};
    alignas(64) std::array<float, 3 * 3> radix4_12_im{};
    alignas(64) std::array<float, kPacked + 16> unpack_re{};
    alignas(64) std::array<float, kPacked + 16> unpack_im{};

    std::array<int32_t, kMelBatches> mel_batch_groups{};
    std::vector<int32_t>             mel_offsets;
    std::vector<float>               mel_coeffs;

    alignas(64) std::array<int32_t, kMelPadded> norm_weight{};
    alignas(64) std::array<int32_t, kMelPadded> norm_round{};
    alignas(64) std::array<int32_t, kMelPadded> norm_bias{};
    std::array<int16_t, kMels> norm_zero{};

    std::array<int32_t, 3> layer1_k01{};
    std::array<int32_t, 3> layer1_k2{};
    alignas(64) std::array<int32_t, kConvChannels> layer1_weight{};
    alignas(64) std::array<int32_t, kConvChannels> layer1_bias{};
    alignas(64) std::array<int16_t, 3 * kConvChannels> layer2_kernel{};
    alignas(64) std::array<int16_t, kConvChannels * kConvChannels> layer2_pairs{};
    alignas(64) std::array<int16_t, kConvChannels> layer2_bias{};
    alignas(64) std::array<int16_t, 3 * kConvChannels> layer3_kernel{};
    alignas(64) std::array<int16_t, kConvChannels * kConvChannels> layer3_pairs{};

    EarshotRnnLayer<kRnnInput> rnn1;
    EarshotRnnLayer<kHidden>   rnn2;

    alignas(64) std::array<int16_t, 2 * kHidden * kHeadHidden> head1_pairs{};
    alignas(64) std::array<int32_t, kHeadHidden> head1_bias{};
    alignas(64) std::array<int32_t, kHeadHidden> head2_weight{};
    int32_t                           head2_bias = 0;
    std::array<int32_t, kSigmoidSize> sigmoid{};
};

struct alignas(64) RnnDrive {
    int32_t gate[kGates];
    int16_t cand[kHidden];
};

struct DetectorState {
    alignas(64) std::array<float, kPacked> even{};
    alignas(64) std::array<float, kPacked> odd{};
    float prev_sample = 0.0f;
    alignas(64) std::array<int16_t, kContextFrames * kMels + kContextPad> context{};
    alignas(64) std::array<int16_t, 2 * kHidden> hidden{};
};

int32_t pair16(int a, int b) {
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(a)) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16));
}

template <size_t N> void copy_f32_bits(const uint32_t (&src)[N], float * dst) {
    std::memcpy(dst, src, N * sizeof(float));
}

void fill_pairs(const int8_t * rows,
                int64_t        row_count,
                int64_t        in_dim,
                int64_t        row_offset,
                int64_t        total_rows,
                int16_t *      pairs) {
    for (int64_t r = 0; r < row_count; ++r) {
        for (int64_t i = 0; i < in_dim; ++i) {
            pairs[((i / 2) * total_rows + row_offset + r) * 2 + (i % 2)] = rows[r * in_dim + i];
        }
    }
}

template <int64_t InDim>
void unpack_rnn_layer(const int8_t *           gate,
                      const int8_t *           weight,
                      const int8_t *           u,
                      const int16_t *          rate,
                      const int16_t *          h0,
                      EarshotRnnLayer<InDim> & layer) {
    fill_pairs(gate, kGates, InDim, 0, kRnnRows, layer.pairs.data());
    fill_pairs(weight, kHidden, InDim, kGates, kRnnRows, layer.pairs.data());
    std::copy(u, u + kHidden, layer.u.begin());
    for (int64_t i = 0; i < kGates; ++i) {
        layer.rate[static_cast<size_t>(i)] = pair16(rate[i], 0);
    }
    std::copy(h0, h0 + kHidden, layer.h0.begin());
}

EarshotWeights build_builtin_weights() {
    EarshotWeights w;

    copy_f32_bits(k_hann_window_bits, w.hann.data());
    copy_f32_bits(k_fft_radix8_re_bits, w.radix8_re.data());
    copy_f32_bits(k_fft_radix8_im_bits, w.radix8_im.data());
    copy_f32_bits(k_fft_radix4_48_re_bits, w.radix4_48_re.data());
    copy_f32_bits(k_fft_radix4_48_im_bits, w.radix4_48_im.data());
    copy_f32_bits(k_fft_radix4_12_re_bits, w.radix4_12_re.data());
    copy_f32_bits(k_fft_radix4_12_im_bits, w.radix4_12_im.data());
    copy_f32_bits(k_fft_unpack_re_bits, w.unpack_re.data());
    copy_f32_bits(k_fft_unpack_im_bits, w.unpack_im.data());

    std::array<float, kBins> rise{};
    copy_f32_bits(k_mel_rise_bits, rise.data());
    for (int64_t batch = 0; batch < kMelBatches; ++batch) {
        int32_t groups = 0;
        for (int64_t s = 4 * batch; s < std::min<int64_t>(4 * batch + 4, kMels + 1); ++s) {
            groups = std::max(groups, (k_mel_segments[s + 1] - k_mel_segments[s] + 3) / 4);
        }
        w.mel_batch_groups[static_cast<size_t>(batch)] = groups;
        for (int32_t group = 0; group < groups; ++group) {
            for (int64_t s = 4 * batch; s < 4 * batch + 4; ++s) {
                std::array<float, 8> coeffs{};
                int32_t              offset = 0;
                if (s <= kMels && k_mel_segments[s] + 4 * group < k_mel_segments[s + 1]) {
                    offset = k_mel_segments[s] + 4 * group;
                    for (int32_t lane = 0; lane < 4 && offset + lane < k_mel_segments[s + 1]; ++lane) {
                        coeffs[static_cast<size_t>(lane)]     = 1.0f;
                        coeffs[static_cast<size_t>(4 + lane)] = rise[static_cast<size_t>(offset + lane)];
                    }
                }
                w.mel_offsets.push_back(offset);
                w.mel_coeffs.insert(w.mel_coeffs.end(), coeffs.begin(), coeffs.end());
            }
        }
    }

    std::copy(k_sigmoid_table, k_sigmoid_table + kSigmoidSize, w.sigmoid.begin());

    for (size_t i = 0; i < static_cast<size_t>(kMels); ++i) {
        w.norm_weight[i] = pair16(k_norm_weight[i], 0);
        w.norm_round[i]  = static_cast<int32_t>(k_norm_weight[i]) * 32768 + 32768;
        w.norm_bias[i]   = k_norm_bias[i];
        w.norm_zero[i]   = static_cast<int16_t>(std::clamp(-static_cast<int32_t>(k_norm_bias[i]), -32768, 32767));
    }

    for (size_t kh = 0; kh < 3; ++kh) {
        w.layer1_k01[kh] = pair16(k_layer1_kernel[kh * 3], k_layer1_kernel[kh * 3 + 1]);
        w.layer1_k2[kh]  = pair16(k_layer1_kernel[kh * 3 + 2], 0);
    }
    for (size_t c = 0; c < static_cast<size_t>(kConvChannels); ++c) {
        w.layer1_weight[c] = pair16(std::max<int>(k_layer1_weight[c], 0), std::min<int>(k_layer1_weight[c], 0));
        w.layer1_bias[c]   = static_cast<int32_t>(k_layer1_bias[c]) * 32768;
    }

    std::copy(k_layer2_kernel, k_layer2_kernel + 3 * kConvChannels, w.layer2_kernel.begin());
    fill_pairs(k_layer2_weight, kConvChannels, kConvChannels, 0, kConvChannels, w.layer2_pairs.data());
    for (size_t c = 0; c < static_cast<size_t>(kConvChannels); ++c) {
        w.layer2_bias[c] = static_cast<int16_t>(static_cast<int32_t>(k_layer2_bias[c]) * 256);
    }

    std::copy(k_layer3_kernel, k_layer3_kernel + 3 * kConvChannels, w.layer3_kernel.begin());
    fill_pairs(k_layer3_weight, kConvChannels, kConvChannels, 0, kConvChannels, w.layer3_pairs.data());

    unpack_rnn_layer(k_rnn1_gate, k_rnn1_weight, k_rnn1_u, k_rnn1_rate, k_rnn1_h0, w.rnn1);
    unpack_rnn_layer(k_rnn2_gate, k_rnn2_weight, k_rnn2_u, k_rnn2_rate, k_rnn2_h0, w.rnn2);

    for (int64_t k = 0; k < 2 * kHidden; ++k) {
        for (int64_t j = 0; j < kHeadHidden; ++j) {
            w.head1_pairs[static_cast<size_t>(((k / 2) * kHeadHidden + j) * 2 + (k % 2))] =
                k_head1_weight[static_cast<size_t>(k * kHeadHidden + j)];
        }
    }
    for (size_t j = 0; j < static_cast<size_t>(kHeadHidden); ++j) {
        w.head1_bias[j]   = static_cast<int32_t>(k_head1_bias[j]) * 32768;
        w.head2_weight[j] = pair16(k_head2_weight[j], 0);
    }
    w.head2_bias = static_cast<int32_t>(k_head2_bias[0]) * 32768;
    return w;
}

const EarshotWeights & builtin_weights() {
    static const EarshotWeights w = build_builtin_weights();
    return w;
}

// Upstream Score::as_q15 and as_f32: sigmoid by table lookup with linear
// interpolation. Result is a Q15 value divided by 32768, so the float is exact.
EARSHOT_INLINE float score_from_raw(const EarshotWeights & w, int32_t raw) {
    const uint32_t x = raw < 0 ? 0u - static_cast<uint32_t>(raw) : static_cast<uint32_t>(raw);
    const uint32_t i = x >> 18;
    uint32_t       y = static_cast<uint32_t>(w.sigmoid[kSigmoidSize - 1]);
    if (i + 1 < static_cast<uint32_t>(kSigmoidSize)) {
        const uint32_t a    = static_cast<uint32_t>(w.sigmoid[i]);
        const uint32_t b    = static_cast<uint32_t>(w.sigmoid[i + 1]);
        const uint32_t frac = x & ((1u << 18) - 1u);
        y                   = a + (((b - a) * frac + (1u << 17)) >> 18);
    }
    return static_cast<float>(raw < 0 ? 32768u - y : y) * (1.0f / 32768.0f);
}

struct Kernels {
    const char * name;
    float (*predict_frame)(const EarshotWeights & w, DetectorState & s, const float * frame);
    void (*drive_slice)(const EarshotWeights & w, const float * samples, int64_t begin, int64_t end, RnnDrive * out);
    void (*gemm)(const int16_t * x, int64_t frames, int64_t in_dim, const int16_t * pairs, RnnDrive * out);
    void (*scan)(const RnnDrive * drive,
                 int64_t          frames,
                 const int16_t *  u,
                 const int32_t *  rate,
                 int16_t *        state,
                 int16_t *        out);
    void (*head_scores)(const EarshotWeights & w, const int16_t * h1, const int16_t * h2, int64_t frames, float * out);
};

// clang-format off
#define EARSHOT2_KERNELS(ns) {#ns, ns::predict_frame, ns::drive_slice, ns::rnn_gemm, ns::rnn_scan, ns::head_scores}

// ------------------------------------------------ baseline (SSE2, NEON or scalar)

namespace baseline {
#include "transcribe-earshot2-kernels.inc"
}  // namespace baseline

const Kernels kBaselineKernels = EARSHOT2_KERNELS(baseline);

#if defined(EARSHOT_X86_DISPATCH)
// ------------------------------------------------ AVX2

EARSHOT_PUSH_AVX2
namespace avx2 {

struct F8 {
    static constexpr int64_t kWidth = 8;
    __m256 v;
    static EARSHOT_INLINE F8 load(const float * p) { return {_mm256_loadu_ps(p)}; }
    EARSHOT_INLINE void store(float * p) const { _mm256_storeu_ps(p, v); }
    static EARSHOT_INLINE F8 set1(float x) { return {_mm256_set1_ps(x)}; }
    static EARSHOT_INLINE F8 zero() { return {_mm256_setzero_ps()}; }
    static EARSHOT_INLINE F8 neg(const F8 & a) { return {_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f))}; }
    static EARSHOT_INLINE F8 reverse(const F8 & a) {
        return {_mm256_permutevar8x32_ps(a.v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))};
    }
    static EARSHOT_INLINE F8 zero_nan(const F8 & a) { return {_mm256_and_ps(a.v, _mm256_cmp_ps(a.v, a.v, _CMP_ORD_Q))}; }
    static EARSHOT_INLINE F8 clamp(const F8 & a, const F8 & lo, const F8 & hi) {
        return {_mm256_min_ps(_mm256_max_ps(a.v, lo.v), hi.v)};
    }
    static EARSHOT_INLINE F8 shift_in(const F8 & prev, const F8 & cur) {
        const __m256i rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        return {_mm256_blend_ps(_mm256_permutevar8x32_ps(cur.v, rotate), _mm256_permutevar8x32_ps(prev.v, rotate), 1)};
    }
    static EARSHOT_INLINE void deinterleave(const float * p, F8 & even, F8 & odd) {
        const __m256 lo = _mm256_loadu_ps(p);
        const __m256 hi = _mm256_loadu_ps(p + 8);
        even.v = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
        odd.v = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    }
    friend EARSHOT_INLINE F8 operator+(const F8 & a, const F8 & b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F8 operator-(const F8 & a, const F8 & b) { return {_mm256_sub_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F8 operator*(const F8 & a, const F8 & b) { return {_mm256_mul_ps(a.v, b.v)}; }
    static EARSHOT_INLINE void store_transposed8(F8 * v, float * out) {
        const __m256 t0 = _mm256_unpacklo_ps(v[0].v, v[1].v);
        const __m256 t1 = _mm256_unpackhi_ps(v[0].v, v[1].v);
        const __m256 t2 = _mm256_unpacklo_ps(v[2].v, v[3].v);
        const __m256 t3 = _mm256_unpackhi_ps(v[2].v, v[3].v);
        const __m256 t4 = _mm256_unpacklo_ps(v[4].v, v[5].v);
        const __m256 t5 = _mm256_unpackhi_ps(v[4].v, v[5].v);
        const __m256 t6 = _mm256_unpacklo_ps(v[6].v, v[7].v);
        const __m256 t7 = _mm256_unpackhi_ps(v[6].v, v[7].v);
        const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        const __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        const __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        _mm256_storeu_ps(out, _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_storeu_ps(out + 16, _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_storeu_ps(out + 24, _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_storeu_ps(out + 32, _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_storeu_ps(out + 40, _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_storeu_ps(out + 48, _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_storeu_ps(out + 56, _mm256_permute2f128_ps(u3, u7, 0x31));
    }
};

struct P8 {
    __m256 v;
    static EARSHOT_INLINE P8 zero() { return {_mm256_setzero_ps()}; }
    static EARSHOT_INLINE P8 dup(const float * p) { return {_mm256_broadcast_ps(reinterpret_cast<const __m128 *>(p))}; }
    static EARSHOT_INLINE P8 load(const float * p) { return {_mm256_loadu_ps(p)}; }
    friend EARSHOT_INLINE P8 operator+(const P8 & a, const P8 & b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE P8 operator*(const P8 & a, const P8 & b) { return {_mm256_mul_ps(a.v, b.v)}; }
    static EARSHOT_INLINE void lane_sums(P8 * s, float * all, float * rising) {
        const __m256 sums = _mm256_hadd_ps(_mm256_hadd_ps(s[0].v, s[1].v), _mm256_hadd_ps(s[2].v, s[3].v));
        _mm_storeu_ps(all, _mm256_castps256_ps128(sums));
        _mm_storeu_ps(rising, _mm256_extractf128_ps(sums, 1));
    }
};

struct I8 {
    static constexpr int kLanes = 8;
    using Half = I8;
    static constexpr int kNarrowIn = 2;
    static constexpr int kSums = 6;
    static constexpr bool kFusedDpw = false;
    __m256i v;
    static EARSHOT_INLINE I8 load(const void * p) { return {_mm256_loadu_si256(static_cast<const __m256i *>(p))}; }
    EARSHOT_INLINE void store(void * p) const { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }
    static EARSHOT_INLINE I8 zero() { return {_mm256_setzero_si256()}; }
    static EARSHOT_INLINE I8 set1_32(int32_t x) { return {_mm256_set1_epi32(x)}; }
    template <int I>
    static EARSHOT_INLINE I8 bcast_lane(const I8 & a) { return {_mm256_permutevar8x32_epi32(a.v, _mm256_set1_epi32(I))}; }
    static EARSHOT_INLINE I8 next_lane(const I8 & a, const I8 & next) {
        return {_mm256_permutevar8x32_epi32(_mm256_blend_epi32(a.v, next.v, 1), _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0))};
    }
    static EARSHOT_INLINE I8 madd(const I8 & a, const I8 & b) { return {_mm256_madd_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 dpw(const I8 & acc, const I8 & a, const I8 & b) {
        return {_mm256_add_epi32(acc.v, _mm256_madd_epi16(a.v, b.v))};
    }
    static EARSHOT_INLINE I8 add32(const I8 & a, const I8 & b) { return {_mm256_add_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 sub32(const I8 & a, const I8 & b) { return {_mm256_sub_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 srai32(const I8 & a, int n) { return {_mm256_srai_epi32(a.v, n)}; }
    static EARSHOT_INLINE I8 slli32(const I8 & a, int n) { return {_mm256_slli_epi32(a.v, n)}; }
    static EARSHOT_INLINE I8 and_(const I8 & a, const I8 & b) { return {_mm256_and_si256(a.v, b.v)}; }
    static EARSHOT_INLINE I8 or_(const I8 & a, const I8 & b) { return {_mm256_or_si256(a.v, b.v)}; }
    static EARSHOT_INLINE I8 packs32(const I8 & lo, const I8 & hi) { return {_mm256_packs_epi32(lo.v, hi.v)}; }
    static EARSHOT_INLINE I8 unpacklo16(const I8 & a, const I8 & b) { return {_mm256_unpacklo_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpackhi16(const I8 & a, const I8 & b) { return {_mm256_unpackhi_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpacklo32(const I8 & a, const I8 & b) { return {_mm256_unpacklo_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 unpackhi32(const I8 & a, const I8 & b) { return {_mm256_unpackhi_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 max16(const I8 & a, const I8 & b) { return {_mm256_max_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 min16(const I8 & a, const I8 & b) { return {_mm256_min_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 adds16(const I8 & a, const I8 & b) { return {_mm256_adds_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I8 max32(const I8 & a, const I8 & b) { return {_mm256_max_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I8 clamp_q15(const I8 & a) {
        return {_mm256_min_epi32(_mm256_max_epi32(a.v, _mm256_setzero_si256()), _mm256_set1_epi32(32767))};
    }
    static EARSHOT_INLINE I8 sat16(const I8 & a) {
        return {_mm256_min_epi32(_mm256_max_epi32(a.v, _mm256_set1_epi32(-32768)), _mm256_set1_epi32(32767))};
    }
    static EARSHOT_INLINE Half narrow(const I8 * a) {
        return {_mm256_permute4x64_epi64(_mm256_packs_epi32(a[0].v, a[1].v), 0xD8)};
    }
    static EARSHOT_INLINE int32_t hsum32(const I8 & a) {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a.v), _mm256_extracti128_si256(a.v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }
};

#define EARSHOT_VF F8
#define EARSHOT_VFB F8
#define EARSHOT_VP P8
#define EARSHOT_VI I8
#include "transcribe-earshot2-kernels.inc"
#undef EARSHOT_VF
#undef EARSHOT_VFB
#undef EARSHOT_VP
#undef EARSHOT_VI

}  // namespace avx2
EARSHOT_POP_TARGET

const Kernels kAvx2Kernels = EARSHOT2_KERNELS(avx2);

// ------------------------------------------------ AVX-512 (F, BW, VNNI)

EARSHOT_PUSH_AVX512
namespace avx512 {

struct F16 {
    static constexpr int64_t kWidth = 16;
    __m512 v;
    static EARSHOT_INLINE F16 load(const float * p) { return {_mm512_loadu_ps(p)}; }
    EARSHOT_INLINE void store(float * p) const { _mm512_storeu_ps(p, v); }
    static EARSHOT_INLINE F16 set1(float x) { return {_mm512_set1_ps(x)}; }
    static EARSHOT_INLINE F16 zero() { return {_mm512_setzero_ps()}; }
    static EARSHOT_INLINE F16 neg(const F16 & a) {
        return {_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a.v),
                                                     _mm512_set1_epi32(static_cast<int32_t>(0x80000000u))))};
    }
    static EARSHOT_INLINE F16 reverse(const F16 & a) {
        return {_mm512_permutexvar_ps(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), a.v)};
    }
    static EARSHOT_INLINE F16 zero_nan(const F16 & a) {
        return {_mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a.v, a.v, _CMP_ORD_Q), a.v)};
    }
    static EARSHOT_INLINE F16 clamp(const F16 & a, const F16 & lo, const F16 & hi) {
        return {_mm512_min_ps(_mm512_max_ps(a.v, lo.v), hi.v)};
    }
    static EARSHOT_INLINE F16 shift_in(const F16 & prev, const F16 & cur) {
        return {_mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(cur.v), _mm512_castps_si512(prev.v), 15))};
    }
    static EARSHOT_INLINE void deinterleave(const float * p, F16 & even, F16 & odd) {
        const __m512 lo = _mm512_loadu_ps(p);
        const __m512 hi = _mm512_loadu_ps(p + 16);
        even.v = _mm512_permutex2var_ps(
            lo, _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), hi);
        odd.v = _mm512_permutex2var_ps(
            lo, _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31), hi);
    }
    friend EARSHOT_INLINE F16 operator+(const F16 & a, const F16 & b) { return {_mm512_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F16 operator-(const F16 & a, const F16 & b) { return {_mm512_sub_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F16 operator*(const F16 & a, const F16 & b) { return {_mm512_mul_ps(a.v, b.v)}; }
    static EARSHOT_INLINE void transpose_chunks(const F16 * v, __m512 * t) {
        const __m512 a = _mm512_unpacklo_ps(v[0].v, v[1].v);
        const __m512 b = _mm512_unpackhi_ps(v[0].v, v[1].v);
        const __m512 c = _mm512_unpacklo_ps(v[2].v, v[3].v);
        const __m512 d = _mm512_unpackhi_ps(v[2].v, v[3].v);
        t[0] = _mm512_shuffle_ps(a, c, 0x44);
        t[1] = _mm512_shuffle_ps(a, c, 0xEE);
        t[2] = _mm512_shuffle_ps(b, d, 0x44);
        t[3] = _mm512_shuffle_ps(b, d, 0xEE);
    }
    static EARSHOT_INLINE void store_transposed8(F16 * v, float * out) {
        __m512 lo[4];
        __m512 hi[4];
        transpose_chunks(v, lo);
        transpose_chunks(v + 4, hi);
        for (int j = 0; j < 4; j += 2) {
            const __m512 a01 = _mm512_shuffle_f32x4(lo[j], hi[j], _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 a23 = _mm512_shuffle_f32x4(lo[j], hi[j], _MM_SHUFFLE(3, 2, 3, 2));
            const __m512 b01 = _mm512_shuffle_f32x4(lo[j + 1], hi[j + 1], _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 b23 = _mm512_shuffle_f32x4(lo[j + 1], hi[j + 1], _MM_SHUFFLE(3, 2, 3, 2));
            _mm512_storeu_ps(out + 8 * j, _mm512_shuffle_f32x4(a01, b01, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_storeu_ps(out + 8 * (4 + j), _mm512_shuffle_f32x4(a01, b01, _MM_SHUFFLE(3, 1, 3, 1)));
            _mm512_storeu_ps(out + 8 * (8 + j), _mm512_shuffle_f32x4(a23, b23, _MM_SHUFFLE(2, 0, 2, 0)));
            _mm512_storeu_ps(out + 8 * (12 + j), _mm512_shuffle_f32x4(a23, b23, _MM_SHUFFLE(3, 1, 3, 1)));
        }
    }
};

struct I16 {
    static constexpr int kLanes = 16;
    using Half = avx2::I8;
    static constexpr int kNarrowIn = 1;
    static constexpr int kSums = 12;
    static constexpr bool kFusedDpw = true;
    __m512i v;
    static EARSHOT_INLINE I16 load(const void * p) { return {_mm512_loadu_si512(p)}; }
    EARSHOT_INLINE void store(void * p) const { _mm512_storeu_si512(p, v); }
    static EARSHOT_INLINE I16 zero() { return {_mm512_setzero_si512()}; }
    static EARSHOT_INLINE I16 set1_32(int32_t x) { return {_mm512_set1_epi32(x)}; }
    template <int I>
    static EARSHOT_INLINE I16 bcast_lane(const I16 & a) { return {_mm512_permutexvar_epi32(_mm512_set1_epi32(I), a.v)}; }
    template <int I>
    static EARSHOT_INLINE I16 bcast_lane(const avx2::I8 & a) {
        return {_mm512_permutexvar_epi32(_mm512_set1_epi32(I), _mm512_castsi256_si512(a.v))};
    }
    static EARSHOT_INLINE I16 next_lane(const I16 & a, const I16 & next) { return {_mm512_alignr_epi32(next.v, a.v, 1)}; }
    static EARSHOT_INLINE I16 madd(const I16 & a, const I16 & b) { return {_mm512_madd_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 dpw(const I16 & acc, const I16 & a, const I16 & b) {
        return {_mm512_dpwssd_epi32(acc.v, a.v, b.v)};
    }
    static EARSHOT_INLINE I16 add32(const I16 & a, const I16 & b) { return {_mm512_add_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 sub32(const I16 & a, const I16 & b) { return {_mm512_sub_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 srai32(const I16 & a, int n) { return {_mm512_srai_epi32(a.v, static_cast<unsigned>(n))}; }
    static EARSHOT_INLINE I16 slli32(const I16 & a, int n) { return {_mm512_slli_epi32(a.v, static_cast<unsigned>(n))}; }
    static EARSHOT_INLINE I16 and_(const I16 & a, const I16 & b) { return {_mm512_and_si512(a.v, b.v)}; }
    static EARSHOT_INLINE I16 or_(const I16 & a, const I16 & b) { return {_mm512_or_si512(a.v, b.v)}; }
    static EARSHOT_INLINE I16 packs32(const I16 & lo, const I16 & hi) { return {_mm512_packs_epi32(lo.v, hi.v)}; }
    static EARSHOT_INLINE I16 unpacklo16(const I16 & a, const I16 & b) { return {_mm512_unpacklo_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpackhi16(const I16 & a, const I16 & b) { return {_mm512_unpackhi_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpacklo32(const I16 & a, const I16 & b) { return {_mm512_unpacklo_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 unpackhi32(const I16 & a, const I16 & b) { return {_mm512_unpackhi_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 max16(const I16 & a, const I16 & b) { return {_mm512_max_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 min16(const I16 & a, const I16 & b) { return {_mm512_min_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I16 max32(const I16 & a, const I16 & b) { return {_mm512_max_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I16 clamp_q15(const I16 & a) {
        return {_mm512_min_epi32(_mm512_max_epi32(a.v, _mm512_setzero_si512()), _mm512_set1_epi32(32767))};
    }
    static EARSHOT_INLINE I16 sat16(const I16 & a) {
        return {_mm512_min_epi32(_mm512_max_epi32(a.v, _mm512_set1_epi32(-32768)), _mm512_set1_epi32(32767))};
    }
    static EARSHOT_INLINE Half narrow(const I16 * a) { return {_mm512_cvtsepi32_epi16(a[0].v)}; }
    static EARSHOT_INLINE int32_t hsum32(const I16 & a) { return _mm512_reduce_add_epi32(a.v); }
};

#define EARSHOT_VF F16
#define EARSHOT_VFB avx2::F8
#define EARSHOT_VP avx2::P8
#define EARSHOT_VI I16
#include "transcribe-earshot2-kernels.inc"
#undef EARSHOT_VF
#undef EARSHOT_VFB
#undef EARSHOT_VP
#undef EARSHOT_VI

}  // namespace avx512
EARSHOT_POP_TARGET

const Kernels kAvx512Kernels = EARSHOT2_KERNELS(avx512);
#endif  // EARSHOT_X86_DISPATCH
// clang-format on

const Kernels & kernels_for(Isa isa) noexcept {
    switch (isa) {
#if defined(EARSHOT_X86_DISPATCH)
        case Isa::Avx512:
            return kAvx512Kernels;
        case Isa::Avx2:
            return kAvx2Kernels;
#endif
        default:
            return kBaselineKernels;
    }
}

void reset_state(const EarshotWeights & w, DetectorState & s) noexcept {
    s = DetectorState{};
    for (int64_t frame = 0; frame < kContextFrames; ++frame) {
        std::copy(w.norm_zero.begin(), w.norm_zero.end(), s.context.begin() + frame * kMels);
    }
    std::copy(w.rnn1.h0.begin(), w.rnn1.h0.end(), s.hidden.begin());
    std::copy(w.rnn2.h0.begin(), w.rnn2.h0.end(), s.hidden.begin() + kHidden);
}

}  // namespace

// Internal v2 hooks called by transcribe-earshot-engine.cpp.
struct V2State {
    DetectorState state;
};

V2State * v2_state_new() {
    const EarshotWeights & w = builtin_weights();
    auto *                 s = new V2State();
    reset_state(w, s->state);
    return s;
}

void v2_state_free(V2State * s) noexcept {
    delete s;
}

void v2_state_reset(V2State * s) noexcept {
    if (s != nullptr) {
        reset_state(builtin_weights(), s->state);
    }
}

float v2_state_predict(V2State * s, Isa isa, const float * frame) noexcept {
    if (s == nullptr || frame == nullptr) {
        return 0.0f;
    }
    return kernels_for(isa).predict_frame(builtin_weights(), s->state, frame);
}

void v2_score_frames(const float * samples, int64_t n_samples, int n_threads, float * out, Isa isa) {
    const int64_t frame_count = samples != nullptr && out != nullptr ? n_samples / kFrameSize : 0;
    if (frame_count <= 0) {
        return;
    }
    const EarshotWeights & w       = builtin_weights();
    const Kernels &        k       = kernels_for(resolve_isa(isa));
    const unsigned         cores   = std::thread::hardware_concurrency();
    const int              threads = std::max(1, cores > 0 ? std::min(n_threads, static_cast<int>(cores)) : n_threads);
    const int              workers = (threads > 1 && frame_count >= 4 * kBatchTile) ? threads : 1;

    const int64_t         block_frames = std::min(kBatchBlock, frame_count);
    std::vector<RnnDrive> drive(static_cast<size_t>(block_frames));
    std::vector<int16_t>  h1(static_cast<size_t>(block_frames * kHidden));
    std::vector<int16_t>  h2(static_cast<size_t>(block_frames * kHidden));
    alignas(64) int16_t   state1[kHidden];
    alignas(64) int16_t   state2[kHidden];
    std::copy(w.rnn1.h0.begin(), w.rnn1.h0.end(), state1);
    std::copy(w.rnn2.h0.begin(), w.rnn2.h0.end(), state2);

    // Launch the worker team ONCE across all 4096-frame blocks (reusing threads
    // and std::barrier instead of spawning/joining per block).
    std::barrier<>    phase(workers);
    std::atomic<bool> aborted{ false };
    const auto        sync = [&phase, workers] {
        if (workers > 1) {
            phase.arrive_and_wait();
        }
    };
    const auto share = [workers](int64_t n, int tid, int64_t & begin, int64_t & end) {
        begin = n * tid / workers;
        end   = n * (tid + 1) / workers;
    };

    const auto work = [&](int tid) {
        for (int64_t block = 0; block < frame_count; block += kBatchBlock) {
            const int64_t count = std::min(kBatchBlock, frame_count - block);
            int64_t       b     = 0;
            int64_t       e     = 0;
            share(count, tid, b, e);
            if (b < e && !aborted.load(std::memory_order_acquire)) {
                k.drive_slice(w, samples, block + b, block + e, drive.data() + b);
            }
            sync();
            if (aborted.load(std::memory_order_acquire)) {
                return;
            }
            if (tid == 0) {
                k.scan(drive.data(), count, w.rnn1.u.data(), w.rnn1.rate.data(), state1, h1.data());
            }
            sync();
            if (b < e) {
                k.gemm(h1.data() + b * kHidden, e - b, kHidden, w.rnn2.pairs.data(), drive.data() + b);
            }
            sync();
            if (tid == 0) {
                k.scan(drive.data(), count, w.rnn2.u.data(), w.rnn2.rate.data(), state2, h2.data());
            }
            sync();
            if (b < e) {
                k.head_scores(w, h1.data() + b * kHidden, h2.data() + b * kHidden, e - b, out + block + b);
            }
            if (block + kBatchBlock < frame_count) {
                sync();
            }
        }
    };

    const auto release_missing = [&phase, &aborted](int n_missing) {
        aborted.store(true, std::memory_order_release);
        for (int i = 0; i < n_missing; ++i) {
            phase.arrive_and_drop();
        }
    };
    run_on_threads(workers, work, release_missing);
}

}  // namespace transcribe::earshot::v2
