#pragma once

#include "decoder.h"
#include "transcribe.h"
#include "zap_meta.h"

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe {
class Tokenizer;
}

namespace transcribe::tinyasr {

struct Weights;

constexpr int k_zap_decoder_dim = 512;
constexpr int k_zap_max_context = 16;

struct ZapDecodeState {
    int     window[k_zap_max_context] = {};
    float   dec_out[512]              = {};
    float   dec_proj[512]             = {};
    int     skip                      = 0;
    int     boost                     = PhraseBoost::root;
    int64_t base                      = 0;  // frames consumed before this chunk
    bool    started                   = false;
    bool    dumped_probe              = false;
};

struct ZapHostWeights {
    const float *                     embedding   = nullptr;
    const float *                     conv        = nullptr;
    const float *                     conv2_dw_w  = nullptr;
    const float *                     conv2_dw_b  = nullptr;
    const float *                     conv2_in_w  = nullptr;
    const float *                     conv2_in_b  = nullptr;
    const float *                     conv2_out_w = nullptr;
    float                             conv2_gate  = 0.0f;
    const float *                     enc_proj_w  = nullptr;
    const float *                     enc_proj_b  = nullptr;
    const float *                     dec_proj_w  = nullptr;
    const float *                     dec_proj_b  = nullptr;
    const float *                     out_w       = nullptr;
    const float *                     out_b       = nullptr;
    const float *                     dur_w       = nullptr;
    const float *                     dur_b       = nullptr;
    const float *                     lang_dec_w  = nullptr;
    int                               vocab       = 0;
    int                               context     = 0;
    int                               dec_conv2_k = 0;
    int                               k1          = 0;
    std::vector<std::vector<int32_t>> allowed;  // per language row: the token ids it may emit, ascending
};

// Bind host float pointers from the prepared Weights map.
transcribe_status zap_prepare_decoder(const Weights &   w,
                                      const ZapConfig & cfg,
                                      const Tokenizer & tok,
                                      ZapHostWeights &  hw);

void zap_decode_state_init(const ZapConfig & cfg, int lang, ZapDecodeState & st);

transcribe_status zap_decode_chunk(const ZapConfig &       cfg,
                                   const ZapHostWeights &  hw,
                                   const float *           encoded,
                                   int                     frames,
                                   int                     lang,
                                   SessionCore *           session,
                                   const PhraseBoost *     boost,
                                   ZapDecodeState &        st,
                                   std::vector<Emission> & out);

transcribe_status zap_decode(const ZapConfig &       cfg,
                             const ZapHostWeights &  hw,
                             const float *           encoded,
                             int                     frames,
                             int                     lang,
                             SessionCore *           session,
                             const PhraseBoost *     boost,
                             std::vector<Emission> & out);

}  // namespace transcribe::tinyasr
