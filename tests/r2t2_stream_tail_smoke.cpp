// samples/jfk.wav stops right after "country.". The 0.6B model ends such audio on
// its tentative mark `|`, and a stream that is cut there loses the word, so
// finalize lets the model hear silence after the last sample. That silence is not
// counted as input, and a stream without speech stays empty.

#include "transcribe.h"
#include "transcribe/r2t2.h"
#include "wav.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::string stream_text(transcribe_session * ctx, const std::vector<float> & pcm, uint32_t chunk_ms) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    transcribe_stream_params sp;
    transcribe_stream_params_init(&sp);
    transcribe_r2t2_stream_ext ext;
    transcribe_r2t2_stream_ext_init(&ext);
    ext.chunk_size_ms = chunk_ms;
    sp.family         = &ext.ext;

    CHECK(transcribe_stream_begin(ctx, &rp, &sp) == TRANSCRIBE_OK);
    const size_t chunk = static_cast<size_t>(chunk_ms) * 16;
    for (size_t pos = 0; pos < pcm.size(); pos += chunk) {
        const size_t take = std::min(chunk, pcm.size() - pos);
        CHECK(transcribe_stream_feed(ctx, pcm.data() + pos, static_cast<int>(take), nullptr) == TRANSCRIBE_OK);
    }
    transcribe_stream_update final_update;
    transcribe_stream_update_init(&final_update);
    CHECK(transcribe_stream_finalize(ctx, &final_update) == TRANSCRIBE_OK);

    const int64_t fed_ms = static_cast<int64_t>(pcm.size()) / 16;
    CHECK(final_update.input_received_ms == fed_ms);
    CHECK(final_update.audio_committed_ms == fed_ms);
    CHECK(final_update.buffered_ms == 0);

    const char * text = transcribe_full_text(ctx);
    return text == nullptr ? "" : text;
}

}  // namespace

int main() {
    const char * model_path = std::getenv("TRANSCRIBE_R2T2_06B_GGUF");
    if (model_path == nullptr || *model_path == '\0') {
        std::fprintf(stderr, "skipping: TRANSCRIBE_R2T2_06B_GGUF unset\n");
        return 77;
    }

    const std::string  sample_path = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
    std::vector<float> pcm;
    std::string        error;
    if (!transcribe_cli::load_wav_mono_16k(sample_path, pcm, error)) {
        std::fprintf(stderr, "failed to load %s: %s\n", sample_path.c_str(), error.c_str());
        return 1;
    }

    transcribe_model_load_params model_params;
    transcribe_model_load_params_init(&model_params);
    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    transcribe_model *   model = nullptr;
    transcribe_session * ctx   = nullptr;
    if (transcribe_model_load_file(model_path, &model_params, &model) != TRANSCRIBE_OK ||
        transcribe_session_init(model, &session_params, &ctx) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "failed to initialize model/session\n");
        transcribe_model_free(model);
        return 1;
    }

    // 320 ms is the library's default; 640 ms is where the word was lost.
    for (const uint32_t chunk_ms : { 320u, 640u }) {
        const std::string text = stream_text(ctx, pcm, chunk_ms);
        std::fprintf(stderr, "%u ms: %s\n", chunk_ms, text.c_str());
        CHECK(text.find("do for your country") != std::string::npos);
    }
    CHECK(stream_text(ctx, std::vector<float>(100, 0.0f), 320).empty());

    transcribe_session_free(ctx);
    transcribe_model_free(model);
    return g_failures == 0 ? 0 : 1;
}
