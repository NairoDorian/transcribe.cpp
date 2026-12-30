// transcribe-kaldi-fbank.cpp - kaldi HTK fbank + LFR (+ optional CMVN).
//
// Pure host code (no ggml). See transcribe-kaldi-fbank.h for the
// high-level contract.

#include "transcribe-kaldi-fbank.h"

#include "transcribe-batch-util.h"
#include "transcribe-env.h"
#include "transcribe-spectrum-simd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace transcribe {

namespace {

constexpr float kPreemphasis = 0.97f;  // kaldi default
constexpr float kMelLowFreq  = 20.0f;  // kaldi default
constexpr float kMelHighFreq = 0.0f;   // 0 → use sample_rate / 2

int next_pow2(int n) {
    int p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

// HTK mel formula. The constant 1127.x = 1000 / log10(1 + 1000/700) up
// to ~ulp; using 1127.0 here matches kaldi's `mel-computations.h`.
double hz_to_mel(double f) {
    return 1127.0 * std::log(1.0 + f / 700.0);
}

double mel_to_hz(double m) {
    return 700.0 * (std::exp(m / 1127.0) - 1.0);
}

// HTK mel filterbank: [n_mels, n_freq] row-major f32, n_freq =
// padded_n_fft/2 + 1. Triangular bins peak at 1.0 with no area
// normalization (HTK semantics; differs from slaney).
std::vector<float> build_htk_mel_filterbank(int   sample_rate,
                                            int   padded_n_fft,
                                            int   n_mels,
                                            float low_freq,
                                            float high_freq,
                                            bool  lhotse) {
    const int n_freq = padded_n_fft / 2 + 1;
    if (high_freq <= 0.0f) {
        high_freq = static_cast<float>(sample_rate) * 0.5f;
    }
    const double mel_low  = hz_to_mel(low_freq);
    const double mel_high = hz_to_mel(high_freq);
    const double mel_step = (mel_high - mel_low) / (n_mels + 1);

    // kaldi-style fft_bin_width = sample_rate / padded_n_fft.
    const double fft_bin_width = static_cast<double>(sample_rate) / static_cast<double>(padded_n_fft);

    std::vector<float> fb(static_cast<size_t>(n_mels) * n_freq, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        if (lhotse) {
            // Lhotse interpolates in mel space with float32 breakpoints.
            const float low    = static_cast<float>(mel_low);
            const float step   = static_cast<float>(mel_step);
            const float left   = low + m * step;
            const float center = low + (m + 1) * step;
            const float right  = low + (m + 2) * step;
            for (int b = 0; b < n_freq - 1; ++b) {
                const float mel  = 1127.0f * std::log(1.0f + static_cast<float>(b * fft_bin_width) / 700.0f);
                const float up   = (mel - left) / (center - left);
                const float down = (right - mel) / (right - center);
                fb[static_cast<size_t>(m) * n_freq + b] = std::max(0.0f, std::min(up, down));
            }
            continue;
        }
        const double left_mel   = mel_low + m * mel_step;
        const double center_mel = mel_low + (m + 1) * mel_step;
        const double right_mel  = mel_low + (m + 2) * mel_step;
        const double left_hz    = mel_to_hz(left_mel);
        const double center_hz  = mel_to_hz(center_mel);
        const double right_hz   = mel_to_hz(right_mel);

        for (int b = 0; b < n_freq; ++b) {
            const double bin_hz = b * fft_bin_width;
            double       w      = 0.0;
            if (bin_hz > left_hz && bin_hz < right_hz) {
                if (bin_hz <= center_hz) {
                    w = (bin_hz - left_hz) / (center_hz - left_hz);
                } else {
                    w = (right_hz - bin_hz) / (right_hz - center_hz);
                }
            }
            if (w < 0.0) {
                w = 0.0;
            }
            fb[static_cast<size_t>(m) * n_freq + b] = static_cast<float>(w);
        }
    }
    return fb;
}

// Both Hamming and Povey windows are symmetric (nonperiodic).
std::vector<float> build_window(int N, bool povey) {
    std::vector<float> w(static_cast<size_t>(N));
    if (N <= 1) {
        for (auto & v : w) {
            v = 1.0f;
        }
        return w;
    }
    const double a = 2.0 * M_PI / (N - 1);
    for (int i = 0; i < N; ++i) {
        if (povey) {
            w[static_cast<size_t>(i)] = std::pow(0.5f - 0.5f * std::cos(static_cast<float>(a) * i), 0.85f);
        } else {
            w[static_cast<size_t>(i)] = static_cast<float>(0.54 - 0.46 * std::cos(a * i));
        }
    }
    return w;
}

}  // namespace

KaldiFbankFrontend::KaldiFbankFrontend(KaldiFbankParams params) :
    params_(std::move(params)),
    padded_n_fft_(next_pow2(params_.win_length)),
    fft_pow2_(padded_n_fft_) {
    const float high = params_.lhotse ? params_.sample_rate * 0.5f - 400.0f : kMelHighFreq;
    mel_fb_ =
        build_htk_mel_filterbank(params_.sample_rate, padded_n_fft_, params_.n_mels, kMelLowFreq, high, params_.lhotse);
    window_ = build_window(params_.win_length, params_.lhotse);

    // Trailing zeros are trimmed first so an all-zero band collapses to an
    // empty span rather than [0, n_freq).
    const int n_freq = padded_n_fft_ / 2 + 1;
    fb_begin_.assign(static_cast<size_t>(params_.n_mels), 0);
    fb_end_.assign(static_cast<size_t>(params_.n_mels), 0);
    for (int m = 0; m < params_.n_mels; ++m) {
        const float * row = mel_fb_.data() + static_cast<size_t>(m) * n_freq;
        int           lo  = 0;
        while (lo < n_freq && row[lo] == 0.0f) {
            ++lo;
        }
        int hi = n_freq;
        while (hi > lo && row[hi - 1] == 0.0f) {
            --hi;
        }
        fb_begin_[static_cast<size_t>(m)] = lo;
        fb_end_[static_cast<size_t>(m)]   = hi;
    }
}

int KaldiFbankFrontend::compute(const float *        pcm,
                                size_t               n_samples,
                                std::vector<float> & out_features,
                                int                  n_threads) const {
    const int win_length = params_.win_length;
    const int hop_length = params_.hop_length;
    const int n_mels     = params_.n_mels;
    const int lfr_m      = params_.lfr_m;
    const int lfr_n      = params_.lfr_n;
    const int d_input    = params_.d_input;

    if (pcm == nullptr || n_samples < static_cast<size_t>(win_length)) {
        out_features.clear();
        return 0;
    }

    // Snip-edges framing: T_frames = 1 + floor((N - win_length) / hop).
    // With snip_edges=false (lhotse) the first frame is centered at half a hop.
    // n_samples >= win_length above keeps every reflected index in range.
    const size_t hop       = static_cast<size_t>(hop_length);
    const int    frame_pad = params_.lhotse ? (win_length - hop_length) / 2 : 0;
    const int    T_frames  = params_.lhotse ? static_cast<int>((n_samples + hop / 2) / hop) :
                                              1 + static_cast<int>((n_samples - static_cast<size_t>(win_length)) / hop);
    if (T_frames <= 0) {
        out_features.clear();
        return 0;
    }

    const int   n_freq       = padded_n_fft_ / 2 + 1;
    const float upscale      = params_.upscale_samples ? 32768.0f : 1.0f;
    const bool  disable_simd = env::flag("TRANSCRIBE_DISABLE_MEL_SIMD");

    // Mel features [T_frames, n_mels] row-major.
    std::vector<float> mel(static_cast<size_t>(T_frames) * n_mels, 0.0f);

    const int eff_threads = n_threads > 0 ? n_threads : default_n_threads();
    const int workers     = (T_frames >= 64) ? std::max(1, std::min(eff_threads, T_frames / 32)) : 1;

    auto worker = [&](int tid) {
        std::vector<double> fft_scratch(fft_pow2_.scratch_doubles());
        std::vector<float>  frame_f(static_cast<size_t>(win_length), 0.0f);
        std::vector<float>  power(static_cast<size_t>(n_freq), 0.0f);

        for (int t = tid; t < T_frames; t += workers) {
            // Step 1-2: read frame, upscale, and accumulate DC mean in one pass.
            const int64_t base = static_cast<int64_t>(t) * hop_length - frame_pad;
            const int64_t n    = static_cast<int64_t>(n_samples);
            double        sum  = 0.0;
            for (int i = 0; i < win_length; ++i) {
                int64_t index = base + i;
                // Inclusive reflection: sample -1 maps to 0 and N maps to N-1.
                if (index < 0) {
                    index = -index - 1;
                } else if (index >= n) {
                    index = 2 * n - 1 - index;
                }
                const float v                   = pcm[index] * upscale;
                frame_f[static_cast<size_t>(i)] = v;
                sum += v;
            }
            const float mean = static_cast<float>(sum / win_length);
            for (int i = 0; i < win_length; ++i) {
                frame_f[static_cast<size_t>(i)] -= mean;
            }

            // Step 3-4: backward kaldi preemphasis fused with the analysis window.
            for (int i = win_length - 1; i >= 1; --i) {
                frame_f[static_cast<size_t>(i)] =
                    (frame_f[static_cast<size_t>(i)] - kPreemphasis * frame_f[static_cast<size_t>(i - 1)]) *
                    window_[static_cast<size_t>(i)];
            }
            frame_f[0] = frame_f[0] * (1.0f - kPreemphasis) * window_[0];

            // Step 5-6: precomputed half-size real FFT + power spectrum.
            fft_pow2_.padded_f32_power_spectrum_f32(frame_f.data(), win_length, power.data(), fft_scratch.data());

            // Step 7-8: HTK mel filterbank + log with energy_floor (FLT_EPSILON).
            bool power_finite = true;
            for (int b = 0; b < n_freq; ++b) {
                power_finite = power_finite && std::isfinite(power[static_cast<size_t>(b)]);
            }
            float * mel_row = mel.data() + static_cast<size_t>(t) * n_mels;
            for (int m = 0; m < n_mels; ++m) {
                const float * fb_row = mel_fb_.data() + static_cast<size_t>(m) * n_freq;
                const int     b_lo   = power_finite ? (fb_begin_[static_cast<size_t>(m)] / 4) * 4 : 0;
                const int     b_hi   = power_finite ? fb_end_[static_cast<size_t>(m)] : n_freq;
                const float   acc =
                    static_cast<float>(compute_filterbank_dot(fb_row, power.data(), b_lo, b_hi, n_freq, disable_simd));
                constexpr float kMelEpsilon     = 1.1920928955078125e-07f;
                const float     floored         = std::max(acc, kMelEpsilon);
                mel_row[static_cast<size_t>(m)] = std::log(floored);
            }
        }
    };

    if (workers <= 1) {
        worker(0);
    } else {
        run_on_threads(workers, worker);
    }

    if (lfr_m == 1 && lfr_n == 1 && !params_.apply_cmvn) {
        out_features = std::move(mel);
        return T_frames;
    }

    // Step 9: LFR stacking. Mirrors funasr.frontends.wav_frontend.apply_lfr.
    // Left-pad mel by (lfr_m - 1) / 2 copies of mel frame 0 BEFORE
    // striding (so the first LFR row sees a centered context around
    // mel frame 0). Row i then covers padded[i·lfr_n : i·lfr_n + lfr_m];
    // when a row reads past the last real mel frame, the source index
    // is clamped to T_frames - 1 (right-edge replication).
    //
    // T_lfr = ceil(T_frames / lfr_n) — based on the ORIGINAL mel frame
    // count, NOT the left-padded count. This matches apply_lfr.
    const int left_pad = (lfr_m - 1) / 2;
    const int T_lfr    = (T_frames + lfr_n - 1) / lfr_n;
    out_features.assign(static_cast<size_t>(T_lfr) * d_input, 0.0f);
    for (int t_lfr = 0; t_lfr < T_lfr; ++t_lfr) {
        float * out_row = out_features.data() + static_cast<size_t>(t_lfr) * d_input;
        for (int k = 0; k < lfr_m; ++k) {
            const int padded_idx = t_lfr * lfr_n + k;
            // Map padded index back to real mel frame.
            int       src;
            if (padded_idx < left_pad) {
                src = 0;
            } else {
                src = padded_idx - left_pad;
                if (src >= T_frames) {
                    src = T_frames - 1;
                }
            }
            const float * src_row = mel.data() + static_cast<size_t>(src) * n_mels;
            std::memcpy(out_row + static_cast<size_t>(k) * n_mels, src_row, sizeof(float) * n_mels);
        }
        // Step 10: optional per-feature CMVN: (x + shift) * scale.
        if (params_.apply_cmvn) {
            const float * shift = params_.cmvn_shift.data();
            const float * scale = params_.cmvn_scale.data();
            for (int j = 0; j < d_input; ++j) {
                out_row[j] = (out_row[j] + shift[j]) * scale[j];
            }
        }
    }

    return T_lfr;
}

}  // namespace transcribe
