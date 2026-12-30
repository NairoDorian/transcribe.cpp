#pragma once

#include "transcribe-phrase-boost.h"
#include "transcribe-session-core.h"
#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe {
class Tokenizer;
}

namespace transcribe::tinyasr {

struct Weights;

// v5tok uses the old double-quote slot as an end-of-utterance marker.
constexpr int k_eou_id = 12;

constexpr bool is_text_token(int id) {
    return id >= 3 && id != k_eou_id;
}

// One emitted token: the encoder frame it was emitted on, counted from the
// start of the stream or piece, and the frames its duration spans (>= 1).
struct Emission {
    int32_t id     = 0;
    int32_t length = 1;
    int64_t frame  = 0;
};

constexpr int k_frame_ms = 40;

// Host matvec on row-major F32 weights, shared by both decoders and the
// end-of-turn head. A null bias is zero.
float host_dot(const float * a, const float * b, int n);
void  host_linear(const float * matrix, const float * bias, const float * x, float * y, int rows, int cols);

struct DecoderState {
    int                  dim        = 0;
    int                  joiner_dim = 0;
    std::vector<float>   hidden;
    std::vector<float>   cell;
    std::vector<float>   projected;
    std::vector<float>   gates;
    std::vector<float>   recurrent;
    std::vector<float>   prediction;
    std::vector<int32_t> history;
    int                  last_token = 0;
    int                  skip       = 0;
    int                  boost      = PhraseBoost::root;
    int64_t              base       = 0;  // frames consumed before this chunk
    bool                 started    = false;
};

// Consume only newly encoded frames. Append emissions to out, carrying both
// the predictor and any part of the last duration beyond the chunk boundary.
// `boost` may be null: then no logit changes.
transcribe_status decode_chunk(const Weights &         w,
                               const float *           encoded,
                               int                     frames,
                               int                     language,
                               SessionCore *           session,
                               const PhraseBoost *     boost,
                               DecoderState &          state,
                               std::vector<Emission> & out);

// Greedy TDT on [frames, encoder_width] host floats. Emissions include the
// end-of-utterance marker, which participates in prediction but is omitted
// from display. Parallel batch workers pass a null session to skip abort
// polling and dumps.
transcribe_status decode(const Weights &         w,
                         const float *           encoded,
                         int                     frames,
                         int                     language,
                         SessionCore *           session,
                         const PhraseBoost *     boost,
                         std::vector<Emission> & out);

// Probability that the speaker has finished, from the pack's end-of-turn head:
// the last k_turn_frames encoder frames and the predictor state after the text
// tokens of `out`. Only for packs with Config::turn_head.
float turn_end_probability(const Weights &               w,
                           const float *                 encoded,
                           int                           frames,
                           int                           language,
                           const std::vector<Emission> & out);

std::string render(const Tokenizer & tokenizer, const std::vector<Emission> & out);

}  // namespace transcribe::tinyasr
