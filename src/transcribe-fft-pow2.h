// transcribe-fft-pow2.h - Precomputed real-to-complex power-of-2 FFT (fp64).
//
// Private header (src/, not exported). Shared by MelFrontend (pow2 path on
// non-Apple builds) and KaldiFbankFrontend. Packs N real samples into an
// N/2-point complex FFT using precomputed bit-reversal and twiddle tables
// (zero std::cos/std::sin during compute, half the butterfly work of an
// N-point complex FFT), then unpacks the N/2 + 1 real-input power bins.
#pragma once

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace transcribe {

class RealFftPow2 {
  public:
    RealFftPow2() = default;

    explicit RealFftPow2(int n_fft) { init(n_fft); }

    void init(int n_fft) {
        n_ = n_fft;
        m_ = n_fft / 2;
        bitrev_.clear();
        stage_tw_re_.clear();
        stage_tw_im_.clear();
        unpack_re_.clear();
        unpack_im_.clear();

        if (n_ < 2 || (n_ & (n_ - 1)) != 0) {
            n_ = 0;
            m_ = 0;
            return;
        }

        // Bit-reversal table for the M = N/2 complex FFT.
        bitrev_.resize(static_cast<size_t>(m_), 0);
        int j = 0;
        for (int i = 1; i < m_; ++i) {
            int bit = m_ >> 1;
            for (; j & bit; bit >>= 1) {
                j ^= bit;
            }
            j ^= bit;
            bitrev_[static_cast<size_t>(i)] = j;
        }

        // Precomputed twiddles for every butterfly stage len = 2, 4, ..., M.
        // Total entries across all stages = M - 1 (stage len has len/2 entries).
        stage_tw_re_.reserve(static_cast<size_t>(m_));
        stage_tw_im_.reserve(static_cast<size_t>(m_));
        for (int len = 2; len <= m_; len <<= 1) {
            const int    half = len >> 1;
            const double step = -2.0 * M_PI / static_cast<double>(len);
            for (int k = 0; k < half; ++k) {
                const double ang = step * static_cast<double>(k);
                stage_tw_re_.push_back(std::cos(ang));
                stage_tw_im_.push_back(std::sin(ang));
            }
        }

        // Precomputed real-unpack twiddles W_k = exp(-2*pi*i*k/N) for k = 0..M/2.
        const int half_m = m_ / 2;
        unpack_re_.resize(static_cast<size_t>(half_m + 1));
        unpack_im_.resize(static_cast<size_t>(half_m + 1));
        const double ustep = -2.0 * M_PI / static_cast<double>(n_);
        for (int k = 0; k <= half_m; ++k) {
            const double ang                   = ustep * static_cast<double>(k);
            unpack_re_[static_cast<size_t>(k)] = std::cos(ang);
            unpack_im_[static_cast<size_t>(k)] = std::sin(ang);
        }
    }

    int size() const noexcept { return n_; }

    bool ready() const noexcept { return n_ >= 2; }

    // Scratch buffer size required by power_spectrum_f32 (2 * M = N doubles).
    size_t scratch_doubles() const noexcept { return static_cast<size_t>(n_); }

    // Compute power spectrum |FFT(real_in)|^2 for bins 0..N/2 (n_freq = N/2+1)
    // into `power_out`. `real_in` has N doubles; `scratch` has at least N
    // doubles (interleaved M-point complex buffer). `real_in` may alias
    // `scratch` (it is read in-place via bit-reversed scatter if aliased? No:
    // require non-aliasing so we scatter directly in bit-reversed order!).
    void power_spectrum_f32(const double * real_in, float * power_out, double * scratch) const noexcept {
        if (!ready()) {
            return;
        }
        // Pack even/odd real samples into M complex numbers in bit-reversed order.
        for (int i = 0; i < m_; ++i) {
            const int dst        = bitrev_[static_cast<size_t>(i)];
            scratch[2 * dst]     = real_in[2 * i];
            scratch[2 * dst + 1] = real_in[2 * i + 1];
        }
        fft_complex_half(scratch);
        unpack_power(scratch, power_out);
    }

    // Same as power_spectrum_f32, but multiplies each input sample by
    // `window[k]` on the fly during the bit-reversed pack (avoids a separate
    // windowed-frame buffer pass).
    void windowed_power_spectrum_f32(const double * src,
                                     const double * window,
                                     float *        power_out,
                                     double *       scratch) const noexcept {
        if (!ready()) {
            return;
        }
        for (int i = 0; i < m_; ++i) {
            const int dst        = bitrev_[static_cast<size_t>(i)];
            scratch[2 * dst]     = src[2 * i] * window[2 * i];
            scratch[2 * dst + 1] = src[2 * i + 1] * window[2 * i + 1];
        }
        fft_complex_half(scratch);
        unpack_power(scratch, power_out);
    }

    // Same as power_spectrum_f32 for a zero-padded float frame of length
    // `win_len <= N` (KaldiFbankFrontend).
    void padded_f32_power_spectrum_f32(const float * src,
                                       int           win_len,
                                       float *       power_out,
                                       double *      scratch) const noexcept {
        if (!ready()) {
            return;
        }
        for (int i = 0; i < m_; ++i) {
            const int dst        = bitrev_[static_cast<size_t>(i)];
            const int e          = 2 * i;
            const int o          = e + 1;
            scratch[2 * dst]     = (e < win_len) ? static_cast<double>(src[e]) : 0.0;
            scratch[2 * dst + 1] = (o < win_len) ? static_cast<double>(src[o]) : 0.0;
        }
        fft_complex_half(scratch);
        unpack_power(scratch, power_out);
    }

  private:
    void fft_complex_half(double * data) const noexcept {
        const double * tw_re = stage_tw_re_.data();
        const double * tw_im = stage_tw_im_.data();
        size_t         off   = 0;
        for (int len = 2; len <= m_; len <<= 1) {
            const int half = len >> 1;
            for (int i = 0; i < m_; i += len) {
                for (int k = 0; k < half; ++k) {
                    const int    a    = 2 * (i + k);
                    const int    b    = 2 * (i + k + half);
                    const double w_re = tw_re[off + static_cast<size_t>(k)];
                    const double w_im = tw_im[off + static_cast<size_t>(k)];
                    const double u_re = data[a];
                    const double u_im = data[a + 1];
                    const double v_re = data[b] * w_re - data[b + 1] * w_im;
                    const double v_im = data[b] * w_im + data[b + 1] * w_re;
                    data[a]           = u_re + v_re;
                    data[a + 1]       = u_im + v_im;
                    data[b]           = u_re - v_re;
                    data[b + 1]       = u_im - v_im;
                }
            }
            off += static_cast<size_t>(half);
        }
    }

    void unpack_power(const double * z, float * power_out) const noexcept {
        const double dc      = z[0] + z[1];
        const double nyquist = z[0] - z[1];
        power_out[0]         = static_cast<float>(dc * dc);
        power_out[m_]        = static_cast<float>(nyquist * nyquist);

        const int      half_m = m_ / 2;
        const double * ure    = unpack_re_.data();
        const double * uim    = unpack_im_.data();
        for (int k = 1; k <= half_m; ++k) {
            const int    mk  = m_ - k;
            const double ar  = z[2 * k];
            const double ai  = z[2 * k + 1];
            const double br  = z[2 * mk];
            const double bi  = z[2 * mk + 1];
            const double er  = 0.5 * (ar + br);
            const double ei  = 0.5 * (ai - bi);
            const double or_ = 0.5 * (ai + bi);
            const double oi  = 0.5 * (br - ar);
            const double wr  = ure[k];
            const double wi  = uim[k];
            const double tr  = wr * or_ - wi * oi;
            const double ti  = wr * oi + wi * or_;
            const double xr  = er + tr;
            const double xi  = ei + ti;
            const double yr  = er - tr;
            const double yi  = ei - ti;
            power_out[k]     = static_cast<float>(xr * xr + xi * xi);
            power_out[mk]    = static_cast<float>(yr * yr + yi * yi);
        }
    }

    int                 n_ = 0;
    int                 m_ = 0;
    std::vector<int>    bitrev_;
    std::vector<double> stage_tw_re_;
    std::vector<double> stage_tw_im_;
    std::vector<double> unpack_re_;
    std::vector<double> unpack_im_;
};

}  // namespace transcribe
