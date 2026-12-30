#pragma once

#include "decoder.h"
#include "encoder.h"
#include "frontend.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "transcribe-turn.h"
#include "weights.h"
#include "zap_decoder.h"
#include "zap_encoder.h"
#include "zap_meta.h"

#include <atomic>
#include <memory>

struct ggml_cgraph;

namespace transcribe::tinyasr {

void apply_family_invariants(transcribe_model & model);

struct TinyASRModel final : transcribe_model {
    Config                     config;
    Tokenizer                  tok;
    Weights                    weights;
    ggml_context *             ctx_meta = nullptr;
    BackendPlan                plan;
    load_common::WeightStorage storage;
    // Encoder linear weights in ggml's repacked layout, where it has a kernel
    // for their type on this CPU.
    ggml_backend_buffer_t      cpu_repack_buffer = nullptr;
    TurnModelInfo              turn_info;
    // shortcut: transcribe_turn_params names no language, so the turn role
    // listens in the row the model last transcribed. Two sessions that speak
    // different languages at once need a language field there.
    std::atomic<int>           turn_language{ 0 };
    bool                       is_zap = false;
    ZapConfig                  zap_cfg;
    ZapHostWeights             zap_host;

    ~TinyASRModel() override;

    const Tokenizer * tokenizer() const override { return &tok; }
};

struct EncoderGraph {
    ggml_cgraph *  graph    = nullptr;
    ggml_tensor *  input    = nullptr;
    ggml_tensor *  features = nullptr;
    ggml_tensor *  output   = nullptr;
    EncoderInputs  inputs;
    SubsampleCache stem;
    ZapFullGraph   zap;
    ZapStreamGraph zap_stream;
    bool           is_zap = false;
};

struct StreamState {
    EncoderGraph          graph;
    EncoderState          encoder;
    DecoderState          decoder;
    ZapStreamState        zap;
    ZapDecodeState        zap_decoder;
    float                 stem[k_subsample_cache] = {};
    std::vector<float>    pcm;
    std::vector<float>    mel;
    std::vector<Emission> out;
    PhraseBoost           boost;
    int                   language = 0;
    int64_t               chunks   = 0;
    int64_t               received = 0;
    int64_t               dropped  = 0;  // Zapformer: samples trimmed from the front of pcm
};

struct TinyASRSession final : transcribe_session {
    std::unique_ptr<StreamState> stream;

    void on_scratch_released() noexcept override { stream.reset(); }
};

int               language_index(const transcribe_model & model, const char * language);
transcribe_status compute_graph(SessionCore & s, const EncoderGraph & g);
transcribe_status build_graph(SessionCore &                 s,
                              EncoderGraph &                g,
                              int                           frames,
                              int                           language,
                              std::vector<ggml_backend_t> & backends,
                              bool                          streaming);

// Audio decoded on its own, from silence: the whole clip or stream, or one cut
// of a long clip. n_out counts the emissions up to its end.
struct Piece {
    size_t  n_out = 0;
    int64_t t0_ms = 0;
    int64_t t1_ms = 0;
};

// Publish the emissions as tokens, words, segments and text. A stream calls
// it again as `out` grows: tokens and closed words stay, the last word may
// still gain tokens.
void populate(transcribe_session &          s,
              const Tokenizer &             tok,
              const std::vector<Emission> & out,
              const std::vector<Piece> &    pieces,
              bool                          streaming);
// The run's vocabulary terms in the tokens `language` may emit; empty (and
// then unused) when there are none.
void build_boost(const TinyASRModel & m, int language, const transcribe_run_params * params, PhraseBoost & boost);
transcribe_status stream_begin(transcribe_session *, const transcribe_run_params *, const transcribe_stream_params *);
transcribe_status stream_feed(transcribe_session *, const float *, int, transcribe_stream_update *);
transcribe_status stream_finalize(transcribe_session *, transcribe_stream_update *);
void              stream_reset(transcribe_session *);

}  // namespace transcribe::tinyasr
