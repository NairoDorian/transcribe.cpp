#include "decoder.h"

#include "transcribe-debug.h"
#include "transcribe-tokenizer.h"
#include "weights.h"

#if TRANSCRIBE_HAS_BLAS
#    ifdef __APPLE__
#        if defined(__MAC_13_3) && __MAC_OS_X_VERSION_MIN_REQUIRED >= __MAC_13_3 && !defined(ACCELERATE_NEW_LAPACK)
#            define ACCELERATE_NEW_LAPACK
#        endif
#        include <Accelerate/Accelerate.h>
#    else
#        include <cblas.h>
#    endif
#endif

#if defined(__SSE2__) || defined(_M_X64)
#    include <emmintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <vector>

namespace transcribe::tinyasr {

float host_dot(const float * a, const float * b, int n) {
    // Eight independent sums, added in lane order: the same value from the
    // vector and the scalar path.
    float sums[8] = {};
    int   j       = 0;
#if defined(__SSE2__) || defined(_M_X64)
    __m128 lo = _mm_setzero_ps();
    __m128 hi = _mm_setzero_ps();
    for (; j + 8 <= n; j += 8) {
        lo = _mm_add_ps(lo, _mm_mul_ps(_mm_loadu_ps(a + j), _mm_loadu_ps(b + j)));
        hi = _mm_add_ps(hi, _mm_mul_ps(_mm_loadu_ps(a + j + 4), _mm_loadu_ps(b + j + 4)));
    }
    _mm_storeu_ps(sums, lo);
    _mm_storeu_ps(sums + 4, hi);
#else
    for (; j + 8 <= n; j += 8) {
        for (int k = 0; k < 8; ++k) {
            sums[k] += a[j + k] * b[j + k];
        }
    }
#endif
    float value = 0.0f;
    for (float sum : sums) {
        value += sum;
    }
    for (; j < n; ++j) {
        value += a[j] * b[j];
    }
    return value;
}

void host_linear(const float * matrix, const float * bias, const float * x, float * y, int rows, int cols) {
#if TRANSCRIBE_HAS_BLAS
    if (bias) {
        std::copy_n(bias, rows, y);
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, matrix, cols, x, 1, bias ? 1.0f : 0.0f, y, 1);
#else
    for (int i = 0; i < rows; ++i) {
        y[i] = host_dot(matrix + static_cast<size_t>(i) * cols, x, cols) + (bias ? bias[i] : 0.0f);
    }
#endif
}

namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void dump_row(const char * name, const float * row, int width) {
    const long long shape[] = { 1, width };
    debug::dump_host_f32(name, row, width, shape, 2, "decoder");
}

void advance(const Weights & w, DecoderState & state, int token, int language, bool dump) {
    const Config & cfg        = w.config;
    const int      dim        = cfg.decoder_dim;
    const int      context    = cfg.context;
    const int      group_sz   = 4;
    const int      joiner_dim = cfg.joiner_dim;
    const float *  embeddings = w.host("decoder.embedding.weight");
    const float *  current    = embeddings + static_cast<size_t>(token) * dim;
    const bool     has_lstm   = w.has("decoder.lstm.weight_ih_l0");

    if (has_lstm) {
        host_linear(w.host("decoder.lstm.weight_ih_l0"), w.host("decoder.lstm.bias_ih_l0"), current, state.gates.data(),
                    4 * dim, dim);
        host_linear(w.host("decoder.lstm.weight_hh_l0"), w.host("decoder.lstm.bias_hh_l0"), state.hidden.data(),
                    state.recurrent.data(), 4 * dim, dim);
        for (int i = 0; i < 4 * dim; ++i) {
            state.gates[static_cast<size_t>(i)] += state.recurrent[static_cast<size_t>(i)];
        }
        // PyTorch LSTM gate order is input, forget, candidate, output.
        for (int i = 0; i < dim; ++i) {
            const float gi                       = sigmoid(state.gates[static_cast<size_t>(i)]);
            const float gf                       = sigmoid(state.gates[static_cast<size_t>(dim + i)]);
            const float gg                       = std::tanh(state.gates[static_cast<size_t>(2 * dim + i)]);
            const float go                       = sigmoid(state.gates[static_cast<size_t>(3 * dim + i)]);
            state.cell[static_cast<size_t>(i)]   = gf * state.cell[static_cast<size_t>(i)] + gi * gg;
            state.hidden[static_cast<size_t>(i)] = go * std::tanh(state.cell[static_cast<size_t>(i)]);
        }
        host_linear(w.host("decoder.lstm_proj.weight"), nullptr, state.hidden.data(), state.prediction.data(), dim,
                    dim);
    }
    const float   gate   = has_lstm ? *w.host("decoder.lstm_gate_m.g") : 0.0f;
    const float * kernel = w.host("decoder.conv.weight");
    // Grouped convolution [out, 4, context] over the last context embeddings.
    for (int i = 0; i < dim; ++i) {
        float     value         = 0.0f;
        const int group_channel = (i / group_sz) * group_sz;
        for (int j = 0; j < group_sz; ++j) {
            const int channel = group_channel + j;
            for (int t = 0; t < context; ++t) {
                const int input_token = t + 1 < context ? state.history[static_cast<size_t>(t)] : token;
                value += kernel[static_cast<size_t>(i) * group_sz * context + j * context + t] *
                         embeddings[static_cast<size_t>(input_token) * dim + channel];
            }
        }
        state.prediction[static_cast<size_t>(i)] =
            std::max(0.0f, value) + (has_lstm ? gate * state.prediction[i] : 0.0f);
    }
    if (w.has("lang_dec.weight")) {
        const float * lang_row = w.host("lang_dec.weight") + static_cast<size_t>(language) * dim;
        for (int i = 0; i < dim; ++i) {
            state.prediction[static_cast<size_t>(i)] += lang_row[i];
        }
    }
    if (dump) {
        dump_row("dec.token_emb", current, dim);
        dump_row("dec.out_before_head", state.prediction.data(), dim);
    }
    host_linear(w.host("joiner.decoder_proj.weight"), w.host("joiner.decoder_proj.bias"), state.prediction.data(),
                state.projected.data(), joiner_dim, dim);
    if (state.history.size() > 1) {
        for (size_t i = 0; i + 1 < state.history.size(); ++i) {
            state.history[i] = state.history[i + 1];
        }
    }
    if (!state.history.empty()) {
        state.history.back() = token;
    }
    state.last_token = token;
}

int best_token(const Weights &     w,
               const float *       joint,
               int                 language,
               bool                dump,
               const PhraseBoost * boost,
               int                 boost_state,
               float *             logits) {
    // Every language admits shared punctuation, the base block (English for
    // the v5tok packs that include it) and its own block. For the first step
    // compute the full raw logit row and dump it before applying the mask.
    const Config & cfg    = w.config;
    const float *  matrix = w.host("joiner.output_linear.weight");
    const float *  bias   = w.host("joiner.output_linear.bias");
    const int      dim    = cfg.joiner_dim;
    const int      vocab  = cfg.vocab;
    if (cfg.lang_size <= 0 || cfg.active_lang_blocks <= 1) {
        // Shared-only or alias/single-block packs: every active token is allowed;
        // the language row still selects the language embedding.
        host_linear(matrix, bias, joint, logits, vocab, dim);
        if (dump) {
            dump_row("dec.logits_raw", logits, vocab);
        }
        int best = static_cast<int>(std::max_element(logits, logits + vocab) - logits);
        if (boost != nullptr && best != 0) {
            boost->apply(boost_state, logits, vocab, 0);
            best = static_cast<int>(std::max_element(logits + 1, logits + vocab) - logits);
        }
        return best;
    }

    // Shared ids plus the language's own token block; when the pack has an
    // English base block (row 0), English pieces stay available in every language.
    struct Interval {
        int start;
        int end;
    };

    Interval raw[3];
    int      n_intervals = 0;
    raw[n_intervals++]   = { 0, cfg.shared };
    raw[n_intervals++]   = { cfg.shared + language * cfg.lang_size, cfg.shared + (language + 1) * cfg.lang_size };
    if (cfg.en_row >= 0 && cfg.en_row != language) {
        raw[n_intervals++] = { cfg.shared + cfg.en_row * cfg.lang_size, cfg.shared + (cfg.en_row + 1) * cfg.lang_size };
    }
    // Insertion sort by start, then merge overlaps/adjacent ranges.
    for (int i = 1; i < n_intervals; ++i) {
        const Interval key = raw[i];
        int            j   = i - 1;
        while (j >= 0 && raw[j].start > key.start) {
            raw[j + 1] = raw[j];
            --j;
        }
        raw[j + 1] = key;
    }
    Interval merged[3];
    int      n_merged = 0;
    for (int i = 0; i < n_intervals; ++i) {
        if (n_merged > 0 && raw[i].start <= merged[n_merged - 1].end) {
            merged[n_merged - 1].end = std::max(merged[n_merged - 1].end, raw[i].end);
        } else {
            merged[n_merged++] = raw[i];
        }
    }
    auto clamp_interval = [&](Interval & interval) {
        interval.start = std::max(0, std::min(interval.start, vocab));
        interval.end   = std::max(interval.start, std::min(interval.end, vocab));
    };
    for (int i = 0; i < n_merged; ++i) {
        clamp_interval(merged[i]);
    }
    if (dump) {
        host_linear(matrix, bias, joint, logits, vocab, dim);
        dump_row("dec.logits_raw", logits, vocab);
    } else {
        for (int i = 0; i < n_merged; ++i) {
            if (merged[i].end > merged[i].start) {
                host_linear(matrix + static_cast<size_t>(merged[i].start) * dim, bias + merged[i].start, joint,
                            logits + merged[i].start, merged[i].end - merged[i].start, dim);
            }
        }
    }
    const auto best_from = [&](int first) {
        int best_index = -1;
        for (int i = 0; i < n_merged; ++i) {
            const int start = std::max(merged[i].start, first);
            if (merged[i].end <= start) {
                continue;
            }
            const float * best = std::max_element(logits + start, logits + merged[i].end);
            if (best_index < 0 || *best > logits[best_index]) {
                best_index = static_cast<int>(best - logits);
            }
        }
        return std::max(best_index, 0);
    };
    // The model alone decides between blank and a token; the vocabulary only
    // re-ranks the tokens, so it cannot write words over silence. Rows outside
    // the merged ranges hold stale values, never read.
    const int best_index = best_from(0);
    if (boost == nullptr || best_index == 0) {
        return best_index;
    }
    boost->apply(boost_state, logits, vocab, 0);
    return best_from(1);
}

void init_state(const Config & cfg, DecoderState & state) {
    if (state.dim != 0) {
        return;
    }
    const int dim        = cfg.decoder_dim;
    const int joiner_dim = cfg.joiner_dim;
    state.dim            = dim;
    state.joiner_dim     = joiner_dim;
    state.hidden.assign(static_cast<size_t>(dim), 0.0f);
    state.cell.assign(static_cast<size_t>(dim), 0.0f);
    state.projected.assign(static_cast<size_t>(joiner_dim), 0.0f);
    state.gates.assign(static_cast<size_t>(4 * dim), 0.0f);
    state.recurrent.assign(static_cast<size_t>(4 * dim), 0.0f);
    state.prediction.assign(static_cast<size_t>(dim), 0.0f);
    state.history.assign(static_cast<size_t>(cfg.context > 0 ? cfg.context - 1 : 0), 0);
}

}  // namespace

transcribe_status decode(const Weights &         w,
                         const float *           encoded,
                         int                     frames,
                         int                     language,
                         SessionCore *           session,
                         const PhraseBoost *     boost,
                         std::vector<Emission> & out) {
    out.clear();
    DecoderState state;
    return decode_chunk(w, encoded, frames, language, session, boost, state, out);
}

transcribe_status decode_chunk(const Weights &         w,
                               const float *           encoded,
                               int                     frames,
                               int                     language,
                               SessionCore *           session,
                               const PhraseBoost *     boost,
                               DecoderState &          state,
                               std::vector<Emission> & out) {
    const Config & cfg = w.config;
    if (language < 0 || language >= cfg.n_langs) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (state.dim == 0) {
        init_state(cfg, state);
    } else if (state.dim != cfg.decoder_dim || state.joiner_dim != cfg.joiner_dim) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int          dim          = cfg.joiner_dim;
    const bool         has_duration = w.has("joiner.duration_linear.weight");
    std::vector<float> acoustic(static_cast<size_t>(dim));
    std::vector<float> joint(static_cast<size_t>(dim));
    std::vector<float> duration(static_cast<size_t>(k_durations));
    std::vector<float> logits(static_cast<size_t>(cfg.vocab));
    int                repeats = 0;
    int                frame   = state.skip;
    while (frame < frames) {
        if (session && session->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const bool dump = !state.started && session && debug::enabled();
        if (!state.started) {
            // Start the convolution at [blank, blank], but feed the LSTM only once.
            advance(w, state, 0, language, dump);
            state.started = true;
        }
        if (repeats == 0) {
            host_linear(w.host("joiner.encoder_proj.weight"), w.host("joiner.encoder_proj.bias"),
                        encoded + static_cast<size_t>(frame) * cfg.encoder_width, acoustic.data(), dim,
                        cfg.encoder_width);
        }
        for (int i = 0; i < dim; ++i) {
            joint[static_cast<size_t>(i)] =
                std::tanh(acoustic[static_cast<size_t>(i)] + state.projected[static_cast<size_t>(i)]);
        }
        const int token = best_token(w, joint.data(), language, dump, boost, state.boost, logits.data());
        int       step  = 1;
        if (has_duration) {
            host_linear(w.host("joiner.duration_linear.weight"), w.host("joiner.duration_linear.bias"), joint.data(),
                        duration.data(), k_durations, dim);
            if (dump) {
                dump_row("dec.duration", duration.data(), k_durations);
            }
        }

        // Blank must choose among positive durations. Force progress after
        // five consecutive zero-duration symbols on one frame. Packs without
        // a duration head use one frame per symbol (standard RNNT greedy).
        if (token != 0) {
            out.push_back({ token, 1, state.base + frame });
            if (boost != nullptr) {
                state.boost = boost->next(state.boost, token);
            }
            advance(w, state, token, language, false);
        }
        if (has_duration) {
            step = static_cast<int>(std::max_element(duration.begin() + (token == 0 ? 1 : 0), duration.end()) -
                                    duration.begin());
            if (token != 0 && step > 1) {
                out.back().length = step;
            }
            if (step == 0 && ++repeats == 5) {
                step = 1;
            }
        } else {
            if (token == 0) {
                step    = 1;
                repeats = 0;
            } else {
                step = 0;
                if (++repeats >= 20) {
                    step    = 1;
                    repeats = 0;
                }
            }
        }
        if (step > 0) {
            frame += step;
            repeats = 0;
        }
    }
    state.skip = frame - frames;
    state.base += frames;
    return TRANSCRIBE_OK;
}

// Head of the makers' runtime (Apache-2.0, src/model.rs `Head::prob`): the
// frames, projected and given a position counted back from the last one, are
// pooled by attention and joined to the last frame and the predictor output.
float turn_end_probability(const Weights &               w,
                           const float *                 encoded,
                           int                           frames,
                           int                           language,
                           const std::vector<Emission> & out) {
    const Config & cfg   = w.config;
    const int      valid = std::min(frames, k_turn_frames);
    if (valid <= 0) {
        return 0.0f;
    }
    const auto gelu = [](float * x, int n) {
        for (int i = 0; i < n; ++i) {
            x[i] *= 0.5f * (1.0f + std::erf(x[i] * 0.70710678118654752f));
        }
    };

    // The predictor after the text alone: the end-of-utterance marker the
    // search may have emitted is not part of it.
    DecoderState state;
    init_state(cfg, state);
    advance(w, state, 0, language, false);
    for (const Emission & e : out) {
        if (e.id != k_eou_id) {
            advance(w, state, e.id, language, false);
        }
    }

    constexpr int      hidden = k_turn_hidden;
    std::vector<float> h(static_cast<size_t>(valid) * hidden);
    std::vector<float> scores(static_cast<size_t>(valid));
    const float *      pos     = w.host("eou_head.pos") + static_cast<size_t>(k_turn_frames - valid) * hidden;
    const float *      attn    = w.host("eou_head.att.weight");
    const float *      enc_w   = w.host("eou_head.e.0.weight");
    const float *      enc_b   = w.host("eou_head.e.0.bias");
    const float *      first   = encoded + static_cast<size_t>(frames - valid) * cfg.encoder_width;
    float              highest = -1e30f;
    for (int t = 0; t < valid; ++t) {
        float * row = h.data() + static_cast<size_t>(t) * hidden;
        host_linear(enc_w, enc_b, first + static_cast<size_t>(t) * cfg.encoder_width, row, hidden, cfg.encoder_width);
        gelu(row, hidden);
        for (int i = 0; i < hidden; ++i) {
            row[i] += pos[static_cast<size_t>(t) * hidden + i];
        }
        // The bias is the same for every frame, so the softmax drops it.
        scores[static_cast<size_t>(t)] = host_dot(attn, row, hidden);
        highest                        = std::max(highest, scores[static_cast<size_t>(t)]);
    }
    float total = 0.0f;
    for (float & score : scores) {
        score = std::exp(score - highest);
        total += score;
    }
    float x[2 * k_turn_hidden + k_turn_predictor] = {};
    for (int t = 0; t < valid; ++t) {
        const float * row    = h.data() + static_cast<size_t>(t) * hidden;
        const float   weight = scores[static_cast<size_t>(t)] / total;
        for (int i = 0; i < hidden; ++i) {
            x[i] += weight * row[i];
        }
    }
    std::copy_n(h.data() + static_cast<size_t>(valid - 1) * hidden, hidden, x + hidden);
    host_linear(w.host("eou_head.d.0.weight"), w.host("eou_head.d.0.bias"), state.prediction.data(), x + 2 * hidden,
                k_turn_predictor, cfg.decoder_dim);
    gelu(x + 2 * hidden, k_turn_predictor);
    float y[k_turn_hidden];
    host_linear(w.host("eou_head.out.0.weight"), w.host("eou_head.out.0.bias"), x, y, hidden,
                2 * hidden + k_turn_predictor);
    gelu(y, hidden);
    return sigmoid(host_dot(w.host("eou_head.out.2.weight"), y, hidden) + *w.host("eou_head.out.2.bias"));
}

std::string render(const Tokenizer & tokenizer, const std::vector<Emission> & out) {
    std::vector<int> pieces;
    for (const Emission & e : out) {
        if (is_text_token(e.id)) {
            pieces.push_back(e.id);
        }
    }
    std::string  text  = tokenizer.decode(pieces.data(), static_cast<int>(pieces.size()));
    const size_t start = text.find_first_not_of(' ');
    return start == std::string::npos ? std::string() : text.substr(start, text.find_last_not_of(' ') - start + 1);
}

}  // namespace transcribe::tinyasr
