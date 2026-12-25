// mel_unit.cpp - unit tests for the precomputed buffers in
// transcribe::MelFrontend.
//
// Validates the constructor outputs (the symmetric-Hann window
// zero-padded to n_fft, and the librosa Slaney mel filterbank)
// in isolation, before the full pipeline runs. Catches the kinds of
// off-by-one bugs that would silently bias the entire frontend:
//
//   - periodic vs symmetric Hann (the most common subtle window bug)
//   - off-by-one in the win_length / n_fft zero-pad placement
//   - wrong mel scale formula (HTK vs Slaney)
//   - missing Slaney area normalization (would scale by ~50x)
//
// Plus the SpeechBrain (ecapa_tdnn) options: the periodic Hamming window
// and the "sentence_mean" normalize (dB, top-dB floor, per-bin mean, no
// frame drop), run end to end on a synthetic one-hot filterbank.
//
// All reference values are bit-precise constants captured from
// librosa 0.11 and the symmetric-hann formula. Regenerate via the
// preflight script if librosa updates and the tolerances drift.

#include "transcribe-fft-pow2.h"
#include "transcribe-kaldi-fbank.h"
#include "transcribe-mel.h"
#include "transcribe-spectrum-simd.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                                                          \
    do {                                                                                                           \
        const double _a = static_cast<double>(actual);                                                             \
        const double _e = static_cast<double>(expected);                                                           \
        const double _d = std::fabs(_a - _e);                                                                      \
        if (_d > (tol)) {                                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s = %.17g, expected %.17g, diff %.6g > %.6g\n", __FILE__, __LINE__, \
                         #actual, _a, _e, _d, (tol));                                                              \
            ++g_failures;                                                                                          \
        }                                                                                                          \
    } while (0)

// Real Parakeet 0.6B frontend config (v2 + v3 share these values).
transcribe::MelConfig parakeet_config() {
    transcribe::MelConfig cfg;
    cfg.sample_rate  = 16000;
    cfg.num_mels     = 128;
    cfg.n_fft        = 512;
    cfg.win_length   = 400;
    cfg.hop_length   = 160;
    cfg.pre_emphasis = 0.97f;
    cfg.f_min        = 0.0f;
    cfg.f_max        = 8000.0f;
    return cfg;
}

void test_window() {
    transcribe::MelFrontend mf(parakeet_config());
    const auto &            w = mf.window();

    CHECK(w.size() == 512);

    // First and last 56 entries are the zero pad: (n_fft - win_length) / 2
    // on each side. The 57th entry from each end is the first non-zero
    // sample of the symmetric Hann.
    for (int i = 0; i < 56; ++i) {
        CHECK(w[i] == 0.0);
    }
    for (int i = 0; i < 56; ++i) {
        CHECK(w[511 - i] == 0.0);
    }

    // Symmetric Hann formula 0.5 - 0.5*cos(2*pi*k/(N-1)) with N=400.
    // The boundary samples at the edge of the Hann are tiny but non-zero.
    // Reference values captured from numpy and librosa, machine-precision.
    CHECK_NEAR(w[56], 0.0, 1e-15);
    CHECK_NEAR(w[57], 6.199333200590518e-05, 1e-15);
    CHECK_NEAR(w[58], 0.0002479579553307798, 1e-15);
    CHECK_NEAR(w[59], 0.0005578477557081074, 1e-15);
    CHECK_NEAR(w[60], 0.0009915858887327156, 1e-15);

    // Peak region. For a symmetric N=400 Hann the peak straddles indices
    // 199 and 200 (in window space) = 255 and 256 in the padded buffer,
    // both equal to ~0.99998 (NOT 1.0 - that would be the periodic form).
    CHECK_NEAR(w[254], 0.9998605186060137, 1e-15);
    CHECK_NEAR(w[255], 0.9999845014267927, 1e-15);
    CHECK_NEAR(w[256], 0.9999845014267927, 1e-15);
    CHECK_NEAR(w[257], 0.9998605186060137, 1e-15);
    CHECK_NEAR(w[258], 0.9996125837088883, 1e-15);

    // Sum of a symmetric Hann window of length 400 is exactly
    // (N - 1) / 2 = 199.5. Off by anything > a few ULPs means the
    // formula is wrong.
    double sum = 0.0;
    for (double v : w) {
        sum += v;
    }
    CHECK_NEAR(sum, 199.5, 1e-12);

    // Sum of squares: closed form for a symmetric Hann length N is
    // (3N - 4) / 8. For N=400: (1200 - 4) / 8 = 149.5. But the
    // librosa-style symmetric form (k / (N-1)) gives a slightly
    // different value; reference captured from numpy directly:
    double sumsq = 0.0;
    for (double v : w) {
        sumsq += v * v;
    }
    CHECK_NEAR(sumsq, 149.625, 1e-12);
}

void test_mel_filterbank() {
    transcribe::MelFrontend mf(parakeet_config());
    const auto &            fb     = mf.filterbank();
    const int               n_freq = mf.n_freq();
    const int               n_mels = mf.num_mels();

    CHECK(static_cast<int>(fb.size()) == n_mels * n_freq);
    CHECK(n_freq == 257);
    CHECK(n_mels == 128);

    auto get = [&](int m, int k) -> float {
        return fb[static_cast<size_t>(m) * n_freq + k];
    };

    // Total filterbank sum. Captured from librosa 0.11 with the
    // exact (sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000,
    // norm='slaney') call.
    double total = 0.0;
    for (float v : fb) {
        total += static_cast<double>(v);
    }
    CHECK_NEAR(total, 4.090487480163574, 5e-6);

    // Per-row spot checks. Slaney filters are sparse at low mel
    // bins (some span only 1-3 freq bins) and progressively wider
    // at the top.

    // Mel bin 0: only fft bin 1 has a nonzero weight.
    for (int k = 0; k < n_freq; ++k) {
        if (k == 1) {
            CHECK_NEAR(get(0, k), 0.02837754227221012, 5e-7);
        } else {
            CHECK(get(0, k) == 0.0f);
        }
    }

    // Mel bin 5: triangular filter spanning fft bins 4 and 5.
    CHECK_NEAR(get(5, 4), 0.014789481647312641, 5e-7);
    CHECK_NEAR(get(5, 5), 0.013588061556220055, 5e-7);
    CHECK(get(5, 3) == 0.0f);
    CHECK(get(5, 6) == 0.0f);

    // Mel bin 64: middle of the bank.
    CHECK_NEAR(get(64, 55), 0.018818283453584, 5e-7);

    // Mel bin 100: 6 nonzero bins centered at fft bin 130.
    CHECK_NEAR(get(100, 130), 0.009136910550296, 5e-7);

    // Mel bin 127 (top): widest filter, peak at fft bin 250.
    CHECK_NEAR(get(127, 250), 0.005223188549280, 5e-7);

    // Per-row sums (Slaney area-normalized triangles, so each row's
    // sum is 2/(width) * triangle area = roughly constant per
    // octave; reference values from librosa).
    double row_0_sum   = 0.0;
    double row_64_sum  = 0.0;
    double row_127_sum = 0.0;
    for (int k = 0; k < n_freq; ++k) {
        row_0_sum += get(0, k);
        row_64_sum += get(64, k);
        row_127_sum += get(127, k);
    }
    CHECK_NEAR(row_0_sum, 0.028377542272210, 5e-7);
    CHECK_NEAR(row_64_sum, 0.030684133991599, 5e-6);
    CHECK_NEAR(row_127_sum, 0.031943686306477, 5e-6);

    // Total nonzero count: librosa Slaney with these params gives
    // exactly 504 non-zero entries out of 32896. A wrong formula
    // would either widen the filters (more nonzeros) or break the
    // mel scale (different distribution).
    int nonzero = 0;
    for (float v : fb) {
        if (v != 0.0f) {
            ++nonzero;
        }
    }
    CHECK(nonzero == 504);
}

void test_n_frames_for() {
    transcribe::MelFrontend mf(parakeet_config());
    // jfk.wav is 176000 samples = 11 s @ 16 kHz.
    // n_frames = 176000 / 160 + 1 = 1101.
    CHECK(mf.n_frames_for(176000) == 1101);
    // Another spot check.
    CHECK(mf.n_frames_for(16000) == 101);
    // Empty audio still returns the +1.
    CHECK(mf.n_frames_for(0) == 1);
}

// ---------------------------------------------------------------------
// Incremental (streaming) extraction: the equality gate.
//
// compute_incremental() claims to be compute() restricted to the frames
// that changed -- not an approximation of it. Everything downstream of the
// frontend (the encoder prefix cache in arch/qwen3_asr, which reuses
// encoder rows across R2T2 ticks) is built on that claim, and a silent
// divergence here would show up as transcript drift far from the cause. So
// the claim is tested directly: feed the same audio in growing prefixes and
// require every emitted buffer to be bit-identical to compute()'s over the
// same prefix.
//
// Bit-identical (`==` on the floats), not near-equal: both paths run the
// same FusedFrameStepper::frame on the same padded values, and the clamp
// level is the same maximum, so anything other than exact equality means a
// frame is being reused that should have been recomputed.
// ---------------------------------------------------------------------

// Qwen3-ASR / Whisper-style frontend: this is what R2T2 streams through.
transcribe::MelConfig qwen3_asr_config() {
    transcribe::MelConfig cfg;
    cfg.sample_rate  = 16000;
    cfg.num_mels     = 128;
    cfg.n_fft        = 400;
    cfg.win_length   = 400;
    cfg.hop_length   = 160;
    cfg.pre_emphasis = 0.0f;
    cfg.f_min        = 0.0f;
    cfg.f_max        = 8000.0f;
    cfg.pad_mode     = "reflect";
    cfg.window_type  = "hann_periodic";
    cfg.normalize    = "per_utterance";
    return cfg;
}

// Deterministic pseudo-random audio in [-1, 1). A LCG rather than
// sin()+rand() so the test is reproducible across machines and libm
// versions -- the point is to exercise the arithmetic, not to be pretty.
// Mixed amplitude is deliberate: a signal whose level wanders is what makes
// the per-utterance maximum move, which is the case the running-maximum
// bookkeeping exists for.
std::vector<float> make_audio(size_t n) {
    std::vector<float> pcm(n);
    unsigned long long s    = 0x2545F4914F6CDD1DULL;
    auto               next = [&]() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((s >> 11) & 0xFFFFFFFFULL) / 2147483648.0 - 1.0;
    };
    double env = 0.05;
    for (size_t i = 0; i < n; ++i) {
        // A slow envelope, so loud passages arrive late and the global max
        // rises after many frames are already final.
        if ((i % 4096) == 0) {
            env = 0.02 + 0.9 * std::fabs(next());
        }
        pcm[i] = static_cast<float>(env * next());
    }
    return pcm;
}

// Feed `pcm` in growing prefixes and compare against the batch result.
// `steps` is the prefix length in samples for each call; the last entry
// must be pcm.size().
void check_incremental_equivalence(const char *                  tag,
                                   const transcribe::MelConfig & cfg,
                                   const std::vector<float> &    pcm,
                                   const std::vector<size_t> &   steps) {
    transcribe::MelFrontend    mf(cfg);
    transcribe::MelStreamState st;

    if (!mf.supports_incremental()) {
        std::fprintf(stderr, "FAIL %s: config should support incremental extraction\n", tag);
        ++g_failures;
        return;
    }

    int compared = 0;
    for (size_t n : steps) {
        std::vector<float> inc;
        int                inc_mels = 0, inc_frames = 0;
        const auto         rc = mf.compute_incremental(st, pcm.data(), n, inc, inc_mels, inc_frames);
        if (rc != TRANSCRIBE_OK) {
            std::fprintf(stderr, "FAIL %s: compute_incremental returned %d at n=%zu\n", tag, static_cast<int>(rc), n);
            ++g_failures;
            return;
        }

        std::vector<float> batch;
        int                b_mels = 0, b_frames = 0;
        if (mf.compute(pcm.data(), n, batch, b_mels, b_frames) != TRANSCRIBE_OK) {
            continue;  // prefix too short for the batch path; nothing to compare
        }

        if (inc_frames != b_frames || inc_mels != b_mels) {
            std::fprintf(stderr, "FAIL %s: shape at n=%zu: incremental [%d,%d] vs batch [%d,%d]\n", tag, n, inc_mels,
                         inc_frames, b_mels, b_frames);
            ++g_failures;
            return;
        }
        if (inc.size() != batch.size()) {
            std::fprintf(stderr, "FAIL %s: size at n=%zu: %zu vs %zu\n", tag, n, inc.size(), batch.size());
            ++g_failures;
            return;
        }
        for (size_t i = 0; i < inc.size(); ++i) {
            if (inc[i] != batch[i]) {
                const int t = static_cast<int>(i % static_cast<size_t>(inc_frames));
                const int m = static_cast<int>(i / static_cast<size_t>(inc_frames));
                std::fprintf(stderr, "FAIL %s: n=%zu mel[%d][%d]: %.9g (incremental) != %.9g (batch)\n", tag, n, m, t,
                             static_cast<double>(inc[i]), static_cast<double>(batch[i]));
                ++g_failures;
                return;
            }
        }
        ++compared;
    }
    // A gate that silently compared nothing would pass for the wrong reason.
    if (compared < 4) {
        std::fprintf(stderr, "FAIL %s: only %d prefixes compared\n", tag, compared);
        ++g_failures;
    }
}

void test_incremental_equivalence() {
    // Long enough to cross many frames and several envelope changes; no
    // network, so the cost is the batch re-derivation, which is the point
    // (it is the work the incremental path avoids).
    const auto pcm = make_audio(300000);  // 18.75 s @ 16 kHz

    // Regular 80 ms ticks (1280 samples = 8 hops), which is the cadence the
    // 80 ms R2T2 mode streams at.
    {
        std::vector<size_t> steps;
        for (size_t n = 1280; n <= pcm.size(); n += 1280) {
            steps.push_back(n);
        }
        if (steps.empty() || steps.back() != pcm.size()) {
            steps.push_back(pcm.size());
        }
        transcribe::MelConfig cfg = qwen3_asr_config();
        check_incremental_equivalence("qwen3_asr/80ms", cfg, pcm, steps);
    }

    // Irregular prefixes: audio does not arrive on a frame boundary, and a
    // stream that starts late (or an early flush) feeds a prefix that is not
    // a multiple of hop. The increments here are deliberately not multiples
    // of the 160-sample hop, so the prefix length walks through every phase
    // of the frame grid. Every prefix must be exact, not just the ones that
    // land on a hop.
    //
    // The list is kept short on purpose: each entry costs a full batch
    // extraction (that is the reference the incremental result is checked
    // against), so the useful thing is a handful of awkward prefixes, not
    // thousands of redundant ones.
    {
        std::vector<size_t> steps;
        unsigned long long  s = 12345;
        size_t              n = 1280;
        while (n < 40000) {
            steps.push_back(n);
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            n += 161 + static_cast<size_t>((s >> 33) % 4000);
        }
        steps.push_back(pcm.size());
        transcribe::MelConfig cfg = qwen3_asr_config();
        check_incremental_equivalence("qwen3_asr/irregular", cfg, pcm, steps);
    }

    // normalize="global" (Voxtral Realtime): no running maximum at all, the
    // clamp level is a constant, so this isolates the frame-reuse logic from
    // the level bookkeeping.
    {
        std::vector<size_t> steps;
        for (size_t n = 3200; n <= pcm.size(); n += 3200) {
            steps.push_back(n);
        }
        if (steps.back() != pcm.size()) {
            steps.push_back(pcm.size());
        }
        transcribe::MelConfig cfg = qwen3_asr_config();
        cfg.normalize             = "global";
        cfg.global_log_mel_max    = 1.5f;
        check_incremental_equivalence("global", cfg, pcm, steps);
    }

    // normalize="none": emits every raw frame plus the zeroed trailing
    // center-pad column, so the emitted count differs from the Whisper
    // modes and the last column is written by the mask rather than by the
    // STFT. Also exercises the non-whisper log() branch of the frame body.
    {
        std::vector<size_t> steps;
        for (size_t n = 1600; n <= pcm.size(); n += 6400) {
            steps.push_back(n);
        }
        if (steps.back() != pcm.size()) {
            steps.push_back(pcm.size());
        }
        transcribe::MelConfig cfg = qwen3_asr_config();
        cfg.normalize             = "none";
        check_incremental_equivalence("none", cfg, pcm, steps);
    }

    // pad_mode="constant": zero padding, so every frame is final as soon as
    // its window fits and the provisional tail is empty. Same values must
    // come out as the batch path's.
    {
        std::vector<size_t> steps;
        for (size_t n = 1280; n <= pcm.size(); n += 5120) {
            steps.push_back(n);
        }
        if (steps.back() != pcm.size()) {
            steps.push_back(pcm.size());
        }
        transcribe::MelConfig cfg = qwen3_asr_config();
        cfg.pad_mode              = "constant";
        check_incremental_equivalence("constant-pad", cfg, pcm, steps);
    }
}

void test_incremental_rejects_unsupported() {
    transcribe::MelFrontend mf(parakeet_config());  // per_feature, pow2 n_fft
    CHECK(!mf.supports_incremental());

    transcribe::MelConfig cfg = parakeet_config();
    cfg.normalize             = "per_feature";
    cfg.n_fft                 = 400;
    cfg.win_length            = 400;
    cfg.window_type           = "hann_periodic";
    transcribe::MelFrontend mf2(cfg);
    CHECK(!mf2.supports_incremental());

    // pad_mode="none" has its own frame grid; not offered.
    transcribe::MelConfig cfg3 = qwen3_asr_config();
    cfg3.pad_mode              = "none";
    transcribe::MelFrontend mf3(cfg3);
    CHECK(!mf3.supports_incremental());

    // The call must refuse rather than silently fall back, so a caller that
    // forgets to check cannot get a wrong answer.
    transcribe::MelStreamState st;
    std::vector<float>         out;
    int                        m = 0, f = 0;
    const std::vector<float>   pcm(16000, 0.1f);
    CHECK(mf.compute_incremental(st, pcm.data(), pcm.size(), out, m, f) == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
}

// A state reused across a config change (or a restarted stream) must not mix
// frames from two frontends; it restarts instead. Distinct configs whose
// frames differ (different n_fft) must both come out equal to their batch
// results from the same state object.
void test_incremental_state_reuse() {
    const auto pcm = make_audio(40000);

    transcribe::MelConfig cfg_a = qwen3_asr_config();
    transcribe::MelConfig cfg_b = qwen3_asr_config();
    cfg_b.n_fft                 = 200;
    cfg_b.win_length            = 200;
    cfg_b.normalize             = "global";

    transcribe::MelFrontend    a(cfg_a);
    transcribe::MelFrontend    b(cfg_b);
    transcribe::MelStreamState st;

    for (int pass = 0; pass < 2; ++pass) {
        const transcribe::MelFrontend & mf = (pass == 0) ? a : b;
        for (size_t n = 8000; n <= pcm.size(); n += 8000) {
            std::vector<float> inc, batch;
            int                im = 0, ifr = 0, bm = 0, bfr = 0;
            CHECK(mf.compute_incremental(st, pcm.data(), n, inc, im, ifr) == TRANSCRIBE_OK);
            CHECK(mf.compute(pcm.data(), n, batch, bm, bfr) == TRANSCRIBE_OK);
            CHECK(im == bm && ifr == bfr && inc.size() == batch.size());
            for (size_t i = 0; i < inc.size() && i < batch.size(); ++i) {
                CHECK(inc[i] == batch[i]);
            }
        }
    }
}

void test_spectrum_simd() {
    const size_t test_sizes[] = { 3, 7, 8, 15, 16, 25, 201, 257, 513 };
    for (size_t n : test_sizes) {
        std::vector<float> complex_in(2 * n);
        std::vector<float> ref_pwr(n);
        std::vector<float> ref_mag(n);
        for (size_t i = 0; i < n; ++i) {
            float re              = std::sin(static_cast<float>(i) * 0.17f) * 1.5f;
            float im              = std::cos(static_cast<float>(i) * 0.23f) * 1.2f;
            complex_in[2 * i]     = re;
            complex_in[2 * i + 1] = im;
            ref_pwr[i]            = (re * re + im * im) * 0.5f;
            ref_mag[i]            = std::sqrt(re * re + im * im) * 0.5f;
        }

        // Test out-of-place f32 power spectrum
        std::vector<float> test_pwr(n, 0.0f);
        transcribe::compute_power_spectrum_f32(complex_in.data(), test_pwr.data(), n, 0.5f);
        for (size_t i = 0; i < n; ++i) {
            CHECK_NEAR(test_pwr[i], ref_pwr[i], 1e-5);
        }

        // Test in-place f32 power spectrum (used by VAD)
        std::vector<float> in_place_buf = complex_in;
        transcribe::compute_power_spectrum_f32(in_place_buf.data(), in_place_buf.data(), n, 0.5f);
        for (size_t i = 0; i < n; ++i) {
            CHECK_NEAR(in_place_buf[i], ref_pwr[i], 1e-5);
        }

        // Test f32 magnitude spectrum (fast reciprocal square root)
        std::vector<float> test_mag(n, 0.0f);
        transcribe::compute_magnitude_spectrum_f32(complex_in.data(), test_mag.data(), n, 0.5f);
        for (size_t i = 0; i < n; ++i) {
            // Newton-Raphson approximation within ~1e-4 relative tolerance
            CHECK_NEAR(test_mag[i], ref_mag[i], 5e-4);
        }

        // Test f64 to f32 power spectrum
        std::vector<double> complex_d(2 * n);
        for (size_t i = 0; i < 2 * n; ++i) {
            complex_d[i] = static_cast<double>(complex_in[i]);
        }
        std::vector<float> test_pwr_d(n, 0.0f);
        transcribe::compute_power_spectrum_f64_to_f32(complex_d.data(), test_pwr_d.data(), n, 0.5f);
        for (size_t i = 0; i < n; ++i) {
            CHECK_NEAR(test_pwr_d[i], ref_pwr[i], 1e-5);
        }
    }

    // Zero-bin magnitude must be exact 0.0f in both SIMD and scalar paths.
    {
        const std::vector<float> zeros(32, 0.0f);
        std::vector<float>       mags(16, -1.0f);
        transcribe::compute_magnitude_spectrum_f32(zeros.data(), mags.data(), 16, 1.0f);
        for (size_t i = 0; i < 16; ++i) {
            CHECK(mags[i] == 0.0f);
        }
    }

    // compute_filterbank_dot must never read past k_end in either scalar or SIMD path.
    {
        const float        nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> fb_nan(16, nan);
        std::vector<float> pwr_nan(16, nan);
        std::vector<float> fb_val(16, 100.0f);
        std::vector<float> pwr_val(16, 100.0f);
        double             ref = 0.0;
        for (int k = 0; k < 5; ++k) {
            fb_nan[k]  = static_cast<float>(k + 1) * 0.25f;
            pwr_nan[k] = static_cast<float>(k + 2) * 0.5f;
            fb_val[k]  = fb_nan[k];
            pwr_val[k] = pwr_nan[k];
            ref += static_cast<double>(fb_nan[k]) * static_cast<double>(pwr_nan[k]);
        }
        for (bool disable_simd : { false, true }) {
            const double got_nan =
                transcribe::compute_filterbank_dot(fb_nan.data(), pwr_nan.data(), 0, 5, 16, disable_simd);
            const double got_val =
                transcribe::compute_filterbank_dot(fb_val.data(), pwr_val.data(), 0, 5, 16, disable_simd);
            CHECK(std::isfinite(got_nan));
            CHECK_NEAR(got_nan, ref, 1e-12);
            CHECK_NEAR(got_val, ref, 1e-12);
        }
    }
}

// #252: the frontend emits floor(n / hop) + 1 frames, NeMo counts
// floor(n / hop). The trailing frame of every mel row must go and the
// row-major layout must survive the in-place compaction.
void test_drop_nemo_padding_frame() {
    const transcribe::MelFrontend mf(parakeet_config());
    const int                     n_mels = mf.num_mels();
    // The #252 clips (80640, 168960 samples) and unaligned neighbours.
    for (const size_t n : { size_t{ 80640 }, size_t{ 80639 }, size_t{ 168960 }, size_t{ 160 }, size_t{ 1601 } }) {
        const int          n_frames = mf.n_frames_for(n);
        const int          valid    = n_frames - 1;
        std::vector<float> mel(static_cast<size_t>(n_mels) * static_cast<size_t>(n_frames));
        for (int m = 0; m < n_mels; ++m) {
            for (int t = 0; t < n_frames; ++t) {
                mel[static_cast<size_t>(m) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] =
                    static_cast<float>(m * 10000 + t);
            }
        }
        CHECK(mf.drop_nemo_padding_frame(mel, n_frames, n) == valid);
        CHECK(mel.size() == static_cast<size_t>(n_mels) * static_cast<size_t>(valid));
        bool layout_ok = true;
        for (int m = 0; m < n_mels; ++m) {
            for (int t = 0; t < valid; ++t) {
                layout_ok =
                    layout_ok && mel[static_cast<size_t>(m) * static_cast<size_t>(valid) + static_cast<size_t>(t)] ==
                                     static_cast<float>(m * 10000 + t);
            }
        }
        CHECK(layout_ok);
        // Already at the valid length: untouched.
        CHECK(mf.drop_nemo_padding_frame(mel, valid, n) == valid);
        CHECK(mel.size() == static_cast<size_t>(n_mels) * static_cast<size_t>(valid));
    }
}

// SpeechBrain (ecapa_tdnn) config: periodic Hamming, constant pad, no
// pre-emphasis, 10*log10 with an 80 dB top-dB floor, per-bin mean only.
// The filterbank is a synthetic one-hot bank (mel m reads FFT bin 3*m),
// since the real one is checkpoint-provided.
transcribe::MelConfig speechbrain_config() {
    transcribe::MelConfig cfg;
    cfg.num_mels      = 60;
    cfg.n_fft         = 400;
    cfg.win_length    = 400;
    cfg.hop_length    = 160;
    cfg.pre_emphasis  = 0.0f;
    cfg.pad_mode      = "constant";
    cfg.window_type   = "hamming_periodic";
    cfg.normalize     = "sentence_mean";
    cfg.log_clamp_min = 1e-10f;
    cfg.top_db        = 80.0f;
    cfg.filterbank.assign(static_cast<size_t>(60) * 201, 0.0f);
    for (int m = 0; m < 60; ++m) {
        cfg.filterbank[static_cast<size_t>(m) * 201 + static_cast<size_t>(m) * 3] = 1.0f;
    }
    return cfg;
}

void test_hamming_window() {
    transcribe::MelFrontend mf(speechbrain_config());
    const auto &            w = mf.window();
    CHECK(w.size() == 400);
    if (w.size() != 400) {
        return;
    }
    // Periodic: the peak lands ON sample N/2 (a symmetric Hamming of
    // length 400 never reaches 1.0), and w[1] uses 2*pi*n/N, not N-1.
    CHECK_NEAR(w[0], 0.08, 1e-15);
    CHECK_NEAR(w[100], 0.54, 1e-15);
    CHECK_NEAR(w[200], 1.0, 1e-15);
    CHECK_NEAR(w[1], 0.0800567490584361, 1e-15);
    double sum = 0.0;
    for (double v : w) {
        sum += v;
    }
    CHECK_NEAR(sum, 216.0, 1e-12);  // 0.54 * N: the cosine term cancels
}

void test_sentence_mean() {
    // 1 kHz sine, 1 s, through the full sentence_mean pipeline.
    std::vector<float> pcm(16000);
    for (int i = 0; i < 16000; ++i) {
        pcm[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * M_PI * 1000.0 * i / 16000.0));
    }
    transcribe::MelFrontend mf(speechbrain_config());
    std::vector<float>      out;
    int                     n_mels   = 0;
    int                     n_frames = 0;
    CHECK(mf.compute(pcm.data(), pcm.size(), out, n_mels, n_frames, 1) == TRANSCRIBE_OK);
    // torch center=True framing with no trailing-frame drop.
    CHECK(n_mels == 60);
    CHECK(n_frames == 101);
    if (out.size() != static_cast<size_t>(60) * 101) {
        CHECK(false);
        return;
    }
    // Mean removed per mel bin over all frames ([n_mels, n_frames] rows),
    // and nothing else: a variance normalize would also pin each row's
    // spread, so require one row with spread well above 1.
    double max_spread = 0.0;
    for (int m = 0; m < 60; ++m) {
        const float * row = out.data() + static_cast<size_t>(m) * 101;
        double        sum = 0.0;
        float         lo  = row[0];
        float         hi  = row[0];
        for (int t = 0; t < 101; ++t) {
            sum += static_cast<double>(row[t]);
            lo = std::min(lo, row[t]);
            hi = std::max(hi, row[t]);
        }
        CHECK_NEAR(sum / 101.0, 0.0, 1e-4);
        max_spread = std::max(max_spread, static_cast<double>(hi - lo));
        // Top-dB floor: before the mean shift every value sat in
        // [max_all - 80, max_all], so no row can span more than 80 dB.
        CHECK(static_cast<double>(hi - lo) <= 80.0 + 1e-3);
    }
    CHECK(max_spread > 1.0);

    // With the floor disabled the -100 dB (amin) bins reappear, so some
    // row must now span more than 80 dB: proves the floor above did work.
    transcribe::MelConfig no_floor_cfg = speechbrain_config();
    no_floor_cfg.top_db                = 0.0f;
    transcribe::MelFrontend no_floor(no_floor_cfg);
    CHECK(no_floor.compute(pcm.data(), pcm.size(), out, n_mels, n_frames, 1) == TRANSCRIBE_OK);
    double raw_spread = 0.0;
    for (int m = 0; m < 60 && out.size() == static_cast<size_t>(60) * 101; ++m) {
        const float * row = out.data() + static_cast<size_t>(m) * 101;
        const auto    mm  = std::minmax_element(row, row + 101);
        raw_spread        = std::max(raw_spread, static_cast<double>(*mm.second - *mm.first));
    }
    CHECK(raw_spread > 80.0);
}

void test_non_pow2_pad_mode_none() {
    transcribe::MelConfig cfg = speechbrain_config();
    cfg.pad_mode              = "none";
    cfg.normalize             = "none";
    cfg.window_type           = "hann_periodic";
    transcribe::MelFrontend mf(cfg);

    std::vector<float> zeros(400, 0.0f);
    std::vector<float> impulse(400, 0.0f);
    impulse[250] = 1.0f;

    std::vector<float> out_zero;
    std::vector<float> out_imp;
    int                m0 = 0, f0 = 0, m1 = 0, f1 = 0;
    CHECK(mf.compute(zeros.data(), zeros.size(), out_zero, m0, f0, 1) == TRANSCRIBE_OK);
    CHECK(mf.compute(impulse.data(), impulse.size(), out_imp, m1, f1, 1) == TRANSCRIBE_OK);
    CHECK(m0 == 60 && f0 == 1);
    CHECK(m1 == 60 && f1 == 1);
    bool differs = false;
    for (size_t i = 0; i < out_imp.size() && i < out_zero.size(); ++i) {
        if (out_imp[i] > out_zero[i] + 1.0f) {
            differs = true;
            break;
        }
    }
    CHECK(differs);
}

void test_real_fft_pow2() {
    {
        transcribe::RealFftPow2 empty;
        transcribe::RealFftPow2 bad(300);
        CHECK(!empty.ready());
        CHECK(!bad.ready());
        empty.power_spectrum_f32(nullptr, nullptr, nullptr);
        empty.windowed_power_spectrum_f32(nullptr, nullptr, nullptr, nullptr);
        empty.padded_f32_power_spectrum_f32(nullptr, 0, nullptr, nullptr);
        bad.power_spectrum_f32(nullptr, nullptr, nullptr);
    }
    for (int n : { 64, 256, 512, 1024 }) {
        transcribe::RealFftPow2 fft(n);
        CHECK(fft.ready() && fft.size() == n);
        std::vector<double> x(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            x[static_cast<size_t>(i)] =
                0.7 * std::sin(2.0 * M_PI * 7.0 * i / n) + 0.3 * std::cos(2.0 * M_PI * 19.0 * i / n) - 0.1 * (i % 5);
        }
        const int           n_freq = n / 2 + 1;
        std::vector<float>  got(static_cast<size_t>(n_freq), -1.0f);
        std::vector<double> scratch(fft.scratch_doubles(), 0.0);
        fft.power_spectrum_f32(x.data(), got.data(), scratch.data());

        // Compare against direct O(N^2) DFT in fp64.
        double max_rel = 0.0;
        for (int k = 0; k < n_freq; ++k) {
            double re = 0.0;
            double im = 0.0;
            for (int t = 0; t < n; ++t) {
                const double ang = -2.0 * M_PI * k * t / n;
                re += x[static_cast<size_t>(t)] * std::cos(ang);
                im += x[static_cast<size_t>(t)] * std::sin(ang);
            }
            const double ref   = re * re + im * im;
            const double denom = std::max(1.0, ref);
            max_rel = std::max(max_rel, std::fabs(static_cast<double>(got[static_cast<size_t>(k)]) - ref) / denom);
        }
        CHECK(max_rel < 1e-6);
    }
}

void test_kaldi_fbank_accuracy() {
    transcribe::KaldiFbankParams p;
    p.n_mels          = 80;
    p.sample_rate     = 16000;
    p.win_length      = 400;
    p.hop_length      = 160;
    p.lfr_m           = 7;
    p.lfr_n           = 6;
    p.d_input         = 80 * 7;
    p.upscale_samples = true;
    p.apply_cmvn      = false;

    transcribe::KaldiFbankFrontend fe(p);
    // 1.5 s of mixed tones -> 148 frames (>= 64, exercises multi-threaded path).
    std::vector<float>             pcm(24000);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.25f * std::sin(2.0f * static_cast<float>(M_PI) * 440.0f * static_cast<float>(i) / 16000.0f) +
                 0.15f * std::cos(2.0f * static_cast<float>(M_PI) * 1760.0f * static_cast<float>(i) / 16000.0f);
    }
    std::vector<float> out1;
    std::vector<float> out2;
    const int          t1 = fe.compute(pcm.data(), pcm.size(), out1);
    const int          t2 = fe.compute(pcm.data(), pcm.size(), out2);
    CHECK(t1 > 0 && t1 == t2);
    CHECK(out1 == out2);
    std::vector<float> out_1t;
    std::vector<float> out_4t;
    const int          t_1t = fe.compute(pcm.data(), pcm.size(), out_1t, 1);
    const int          t_4t = fe.compute(pcm.data(), pcm.size(), out_4t, 4);
    CHECK(t_1t == t1 && t_4t == t1);
    CHECK(out_1t == out_4t);
    for (float v : out1) {
        CHECK(std::isfinite(v));
    }
}

}  // namespace

int main() {
    test_spectrum_simd();
    test_window();
    test_mel_filterbank();
    test_n_frames_for();
    test_incremental_equivalence();
    test_incremental_rejects_unsupported();
    test_incremental_state_reuse();
    test_drop_nemo_padding_frame();
    test_hamming_window();
    test_sentence_mean();
    test_non_pow2_pad_mode_none();
    test_real_fft_pow2();
    test_kaldi_fbank_accuracy();

    if (g_failures > 0) {
        std::fprintf(stderr, "mel_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "mel_unit: ok\n");
    return EXIT_SUCCESS;
}
