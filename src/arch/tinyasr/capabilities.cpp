#include "tinyasr.h"

namespace transcribe::tinyasr {

void apply_family_invariants(transcribe_model & model) {
    model.caps.native_sample_rate = 16000;
    model.caps.max_audio_ms       = 0;  // longer than 35 s runs in pieces cut at pauses
    model.caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, true);
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
}

}  // namespace transcribe::tinyasr
