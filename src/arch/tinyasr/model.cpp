#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "tinyasr.h"
#include "transcribe-arch.h"
#include "transcribe-batch-util.h"
#include "transcribe-chunking.h"
#include "transcribe-debug.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-prompting.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

extern const Arch arch;

TinyASRModel::~TinyASRModel() {
    ggml_free(ctx_meta);
    storage.reset();
    if (cpu_repack_buffer != nullptr) {
        safe_buffer_free(cpu_repack_buffer);
    }
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
}

namespace {

std::string ascii_lower(std::string value) {
    for (char & c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

std::string language_base(const std::string & tag) {
    const size_t end = tag.find_first_of("-_");
    return end == std::string::npos ? tag : tag.substr(0, end);
}

std::vector<std::string> build_language_aliases(const Config & config) {
    std::vector<std::string> aliases;
    auto                     add = [&](const std::string & alias) {
        if (alias.empty()) {
            return;
        }
        if (std::find(config.languages.begin(), config.languages.end(), alias) != config.languages.end()) {
            return;
        }
        if (std::find(aliases.begin(), aliases.end(), alias) == aliases.end()) {
            aliases.push_back(alias);
        }
    };
    for (const auto & language : config.languages) {
        const std::string lower = ascii_lower(language);
        add(lower);
        add(language_base(lower));
    }
    return aliases;
}

transcribe_status load_header(Loader & loader, const transcribe_model_load_params *, transcribe_model ** out) {
    auto m     = std::make_unique<TinyASRModel>();
    m->arch    = &arch;
    m->variant = loader.variant();
    m->is_zap  = zap_is_arch(loader.gguf());
    if (auto st = read_header(loader.gguf(), m->tok, m->config, m->is_zap ? &m->zap_cfg : nullptr);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->caps.n_languages != m->config.n_langs || m->caps.languages == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: general.languages does not match n_langs");
        return TRANSCRIBE_ERR_GGUF;
    }
    for (int i = 0; i < m->config.n_langs; ++i) {
        if (!m->caps.languages[i] || m->config.languages[static_cast<size_t>(i)] != m->caps.languages[i]) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: general.languages changed between header phases");
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    m->set_language_aliases(build_language_aliases(m->config));
    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->caps.supports_translate || m->caps.supports_language_detect) {
        return TRANSCRIBE_ERR_GGUF;
    }
    apply_family_invariants(*m);
    if (m->config.turn_head) {
        m->roles                       = TRANSCRIBE_ROLE_ASR | TRANSCRIBE_ROLE_TURN;
        m->turn_info.max_audio_samples = 30 * 16000;  // the makers' window
    }
    *out = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m       = static_cast<TinyASRModel *>(model);
    // Let the common loader validate an exact device against the original request.
    auto   request = params->backend;
    if (!params->device) {
        if (request == TRANSCRIBE_BACKEND_AUTO) {
            request = TRANSCRIBE_BACKEND_CPU_ACCEL;
        } else if (request != TRANSCRIBE_BACKEND_CPU && request != TRANSCRIBE_BACKEND_CPU_ACCEL) {
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> data(
        gguf_init_from_file(loader.path().c_str(), { true, &m->ctx_meta }), gguf_free);
    if (!data) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (m->is_zap) {
        if (auto st = zap_bind_weights(m->ctx_meta, m->weights, m->zap_cfg); st != TRANSCRIBE_OK) {
            return st;
        }
    } else {
        m->weights.config = m->config;
        if (auto st = build_weights(m->ctx_meta, m->weights); st != TRANSCRIBE_OK) {
            return st;
        }
    }
    if (auto st = load_common::init_backends(request, params->device, "tinyasr", m->plan); st != TRANSCRIBE_OK) {
        return st;
    }
    // The predictor reads host weights directly. Reject GPU primaries before placing weights.
    if (m->plan.primary_kind != BackendKind::Cpu) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: CPU device required");
        return TRANSCRIBE_ERR_BACKEND;
    }
    m->backend           = ggml_backend_name(m->plan.primary);
    m->primary_backend   = m->plan.primary;
    // The predictor, joiner and turn head are read on the host, so only the
    // encoder's linear weights, consumed directly as MUL_MAT src0, qualify.
    m->cpu_repack_buffer = load_common::alloc_cpu_repack_weights(
        m->plan, m->ctx_meta,
        [](const ggml_tensor * t) {
            const char * name = ggml_get_name(t);
            return ggml_is_quantized(t->type) &&
                   (std::strncmp(name, "enc.", 4) == 0 || std::strcmp(name, "encoder_embed.out.weight") == 0);
        },
        "tinyasr");
    if (auto st =
            load_common::load_weights(loader.path(), data.get(), m->ctx_meta, m->plan, params, "tinyasr", m->storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->weights.prepare_decoder(); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->is_zap) {
        return zap_prepare_decoder(m->weights, m->zap_cfg, m->tok, m->zap_host);
    }
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out) {
    auto session       = std::make_unique<TinyASRSession>();
    session->model     = model;
    session->n_threads = params->n_threads;
    session->kv_type   = params->kv_type;
    *out               = session.release();
    return TRANSCRIBE_OK;
}

}  // namespace

namespace {

std::string norm_lang(const char * s) {
    std::string out;
    if (!s) {
        return out;
    }
    for (; *s; ++s) {
        char c = *s;
        if (c == '_') {
            c = '-';
        }
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        out.push_back(c);
    }
    return out;
}

}  // namespace

int language_index(const transcribe_model & model, const char * language) {
    // No hint selects the first pack row.
    if (language == nullptr || language[0] == '\0') {
        return 0;
    }
    const int n = model.caps.n_languages;
    if (n > 0 && model.caps.languages != nullptr) {
        const std::string want = norm_lang(language);
        for (int i = 0; i < n; ++i) {
            if (norm_lang(model.caps.languages[i]) == want) {
                return i;
            }
        }
        // Base-code alias: e.g. "no" -> first "no-*" row, or a subtag whose
        // primary code matches a row's primary code.
        for (int i = 0; i < n; ++i) {
            const std::string cand = norm_lang(model.caps.languages[i]);
            if (cand.size() > want.size() && cand.compare(0, want.size(), want) == 0 && cand[want.size()] == '-') {
                return i;
            }
        }
        const size_t dash = want.find('-');
        if (dash != std::string::npos) {
            const std::string base = want.substr(0, dash);
            for (int i = 0; i < n; ++i) {
                const std::string cand = norm_lang(model.caps.languages[i]);
                if (cand == base || (cand.size() > base.size() && cand.compare(0, base.size(), base) == 0 &&
                                     cand[base.size()] == '-')) {
                    return i;
                }
            }
        }
    }
    return -1;
}

// Chinese and Japanese are written without spaces, so there every piece is a
// timed unit. True for a UTF-8 lead of kana or CJK ideographs (U+3040-U+9FFF),
// not for their punctuation, which stays with the word before it.
static bool starts_ideograph(const std::string & text) {
    if (text.size() < 3) {
        return false;
    }
    const auto a = static_cast<unsigned char>(text[0]);
    const auto b = static_cast<unsigned char>(text[1]);
    return (a == 0xE3 && b >= 0x81) || (a >= 0xE4 && a <= 0xE9);
}

// Words over the tokens not yet covered, reopening the last word. A piece that
// starts with a space opens a word; punctuation and suffixes extend it.
static void extend_words(transcribe_session & s) {
    if (!s.words.empty()) {
        s.words.pop_back();
    }
    const size_t first =
        s.words.empty() ? 0 : static_cast<size_t>(s.words.back().first_token + s.words.back().n_tokens);
    bool open = false;
    for (size_t i = first; i < s.tokens.size(); ++i) {
        auto & token     = s.tokens[i];
        token.word_index = -1;
        if (token.text.empty()) {
            continue;                                            // a marker, not text
        }
        const bool blank = open && s.words.back().text.empty();  // only a lone space so far
        if (!open || token.seg_index != s.words.back().seg_index ||
            (!blank && (token.text[0] == ' ' || starts_ideograph(token.text)))) {
            if (blank) {
                s.words.pop_back();
            }
            transcribe_session::WordEntry word;
            word.t0_ms       = token.t0_ms;
            word.seg_index   = token.seg_index;
            word.first_token = static_cast<int>(i);
            s.words.push_back(std::move(word));
            open = true;
        }
        auto & word = s.words.back();
        word.text += word.text.empty() ? prompting::strip(token.text) : token.text;
        word.t1_ms       = token.t1_ms;
        word.n_tokens    = static_cast<int>(i) - word.first_token + 1;
        token.word_index = static_cast<int>(s.words.size()) - 1;
    }
    if (open && s.words.back().text.empty()) {
        for (size_t i = static_cast<size_t>(s.words.back().first_token); i < s.tokens.size(); ++i) {
            s.tokens[i].word_index = -1;
        }
        s.words.pop_back();
    }
}

void populate(transcribe_session &          s,
              const Tokenizer &             tok,
              const std::vector<Emission> & out,
              const std::vector<Piece> &    pieces,
              bool                          streaming) {
    // A stream's silence fast path hides skipped audio from the family; its
    // times go back onto the caller's clock.
    const auto caller_ms = [&](int64_t ms) {
        return streaming ? s.stream_real_ms(ms) : ms;
    };

    std::vector<int> ids;
    ids.reserve(out.size());
    for (const Emission & e : out) {
        ids.push_back(e.id);
    }
    s.full_text = render(tok, out);
    s.raw_text  = ids.empty() ? std::string() : tok.decode(ids.data(), static_cast<int>(ids.size()));

    s.segments.clear();
    size_t begin = 0;
    for (const Piece & piece : pieces) {
        if (piece.n_out == begin) {
            continue;
        }
        const int64_t end_ms = caller_ms(piece.t1_ms);
        for (size_t i = std::max(begin, s.tokens.size()); i < piece.n_out; ++i) {
            transcribe_session::TokenEntry token;
            token.id = out[i].id;
            token.p  = std::numeric_limits<float>::quiet_NaN();
            if (is_text_token(token.id)) {
                token.text = tok.decode(&token.id, 1);
            }
            const int64_t start = piece.t0_ms + out[i].frame * k_frame_ms;
            token.t0_ms         = std::min(caller_ms(start), end_ms);
            token.t1_ms     = std::max(token.t0_ms, std::min(caller_ms(start + out[i].length * k_frame_ms), end_ms));
            token.seg_index = static_cast<int>(s.segments.size());
            s.tokens.push_back(std::move(token));
        }
        transcribe_session::SegmentEntry segment;
        segment.t0_ms       = caller_ms(piece.t0_ms);
        segment.t1_ms       = end_ms;
        segment.first_token = static_cast<int>(begin);
        segment.n_tokens    = static_cast<int>(piece.n_out - begin);
        const auto from     = out.begin() + static_cast<ptrdiff_t>(begin);
        const auto to       = out.begin() + static_cast<ptrdiff_t>(piece.n_out);
        segment.text        = render(tok, std::vector<Emission>(from, to));
        s.segments.push_back(std::move(segment));
        begin = piece.n_out;
    }
    extend_words(s);
    for (size_t i = 0; i < s.words.size(); ++i) {
        auto & segment = s.segments[static_cast<size_t>(s.words[i].seg_index)];
        if (segment.n_words++ == 0) {
            segment.first_word = static_cast<int>(i);
        }
    }
    s.result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    s.has_result  = true;
}

void build_boost(const TinyASRModel & m, int language, const transcribe_run_params * params, PhraseBoost & boost) {
    const std::vector<std::string> terms = prompting::terms(params);
    if (terms.empty()) {
        return;
    }
    // Every language block spells the same pieces with its own ids: a term must
    // be written in the ids this language emits.
    int lo = 0;
    int hi = -1;
    if (m.config.lang_size > 0) {
        lo = m.config.shared + (m.config.active_lang_blocks == 1 ? 0 : language) * m.config.lang_size;
        hi = lo + m.config.lang_size;
    }
    boost.build(prompting::boost_phrases(m.tok, terms, lo, hi, "tinyasr"), prompting::k_vocabulary_boost);
}

static transcribe_status graph_oom(const char * stage) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: out of memory during %s", stage);
    return TRANSCRIBE_ERR_OOM;
}

transcribe_status compute_graph(SessionCore & s, const EncoderGraph & g) {
    const auto status = ggml_backend_sched_graph_compute(s.sched, g.graph);
    if (status == GGML_STATUS_ALLOC_FAILED) {
        return graph_oom("encoder computation");
    }
    return status == GGML_STATUS_SUCCESS ? TRANSCRIBE_OK : TRANSCRIBE_ERR_BACKEND;
}

transcribe_status build_graph(SessionCore &                 s,
                              EncoderGraph &                g,
                              int                           frames,
                              int                           lang,
                              std::vector<ggml_backend_t> & backends,
                              bool                          streaming) {
    auto &           m     = *static_cast<TinyASRModel *>(s.model);
    constexpr size_t nodes = 16384;
    const size_t     arena = nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false);
    s.compute_ctx          = ggml_init({ arena, nullptr, true });
    auto * ctx             = s.compute_ctx;
    if (!ctx) {
        return graph_oom("graph creation");
    }
    if (lang < 0 || lang >= m.config.n_langs) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    g.is_zap = m.is_zap;
    if (m.is_zap) {
        if (streaming) {
            if (auto st = zap_build_stream_graph(ctx, m.weights, m.zap_cfg, false, g.zap_stream); st != TRANSCRIBE_OK) {
                return st;
            }
            g.graph    = g.zap_stream.graph;
            g.input    = g.zap_stream.mel;
            g.features = nullptr;
            g.output   = g.zap_stream.output;
            ggml_set_output(g.output);
        } else {
            if (auto st = zap_build_full_graph(ctx, m.weights, m.zap_cfg, frames, lang, g.zap); st != TRANSCRIBE_OK) {
                return st;
            }
            g.graph    = g.zap.graph;
            g.input    = g.zap.inputs.mel;
            g.features = g.zap.dumps.subsample;
            g.output   = g.zap.dumps.final;
            ggml_set_output(g.output);
        }
    } else {
        g.graph = ggml_new_graph_custom(ctx, nodes, false);
        g.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, frames);
        ggml_set_input(g.input);
        g.features = subsample(ctx, m.weights, g.input, streaming ? &g.stem : nullptr);
        debug::mark_tensor_for_dump(g.features);
        auto * table = m.weights.get("lang_embed.weight");
        if (lang >= table->ne[1]) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        auto * embedding = ggml_view_1d(ctx, table, table->ne[0], static_cast<size_t>(lang) * table->nb[1]);
        g.output         = encode(ctx, m.weights, ggml_add(ctx, g.features, embedding), g.inputs, streaming);
        ggml_set_output(g.output);
        ggml_build_forward_expand(g.graph, g.output);
        if (streaming) {
            ggml_build_forward_expand(g.graph, g.stem.output);
        }
    }
    s.sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), nodes, false, true);
    if (!s.sched) {
        return graph_oom("scheduler creation");
    }
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s.sched, g.graph, "tinyasr")) {
        return graph_oom("graph allocation");
    }
    // ggml's threads meet after every node and spin until the last has come, and
    // idle ones spin on for some hundred ms: in a stream, always. By its sizes a
    // chunk is some 300 million multiplications, little for one core in 320 ms,
    // so it runs on the calling thread alone.
    // shortcut: 4 for a clip when the caller names no count is chosen, not
    // measured; raise it when transcribe-bench shows a gain.
    configure_sched_n_threads(s.sched, streaming ? 1 : s.n_threads > 0 ? s.n_threads : default_n_threads(4));
    return TRANSCRIBE_OK;
}

namespace {

// Full-context attention is quadratic in the length: up to 35 s runs whole
// (the 30 s training window plus headroom), longer audio in pieces.
constexpr int   k_max_whole_samples  = 35 * 16000;
constexpr int   k_piece_samples      = 30 * 16000;
// The planner stops at the first 50 ms below this level, else takes the
// quietest. Low enough that the closure of a consonant is not a pause.
constexpr float k_piece_silence_dbfs = -60.0f;
constexpr int   k_piece_cut_window   = 10 * 16000;  // look for the pause in the piece's last 10 s
constexpr int   k_dump_single        = -1;
constexpr int   k_dump_none          = -2;

// Features and encoder of one piece. On success g.output holds
// [encoder width, frames]. `dump`: k_dump_*, or the batch slot.
transcribe_status encode_piece(SessionCore &                 s,
                               const float *                 pcm,
                               int                           n_samples,
                               int                           language,
                               std::vector<ggml_backend_t> & backends,
                               int                           dump,
                               EncoderGraph &                g) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto         start = ggml_time_us();
    std::vector<float> mel;
    const int          frames = compute_fbank(pcm, n_samples, mel);
    if (frames < 9) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - start;
    if (auto st = build_graph(s, g, frames, language, backends, false); st != TRANSCRIBE_OK) {
        return st;
    }
    ggml_backend_tensor_set(g.input, mel.data(), 0, mel.size() * sizeof(float));
    if (g.is_zap) {
        zap_fill_full_inputs(g.zap, m.zap_cfg);
    } else {
        set_encoder_inputs(g.inputs, m.config);
    }
    if (dump == k_dump_single) {
        debug::dump_tensor("enc.mel.in", g.input, "frontend");
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    s.t_encode_us += ggml_time_us() - encode_start;
    if (!debug::enabled() || dump == k_dump_none) {
        return TRANSCRIBE_OK;
    }
    if (dump >= 0) {
        const auto name = "enc.final.b" + std::to_string(dump);
        debug::dump_tensor(name.c_str(), g.output, "encoder");
        return TRANSCRIBE_OK;
    }
    if (g.is_zap) {
        debug::dump_tensor("enc.pre_encode.out", g.zap.dumps.subsample, "encoder");
        for (int i = 0; i < g.zap.n_stacks; ++i) {
            const auto name = "enc.stack." + std::to_string(i) + ".out";
            debug::dump_tensor(name.c_str(), g.zap.dumps.stack[i], "encoder");
        }
    } else {
        debug::dump_tensor("enc.pre_encode.out", g.features, "encoder");
        const int last = m.config.n_stacks - 1;
        const int mid  = m.config.n_stacks / 2;
        for (int i = 0; i <= last; ++i) {
            if (i == 0 || i == mid || i == last) {
                const auto name = "enc.block." + std::to_string(i) + ".out";
                debug::dump_tensor(name.c_str(), g.inputs.stacks[static_cast<size_t>(i)], "encoder");
            }
        }
    }
    debug::dump_tensor("enc.final", g.output, "encoder");
    return TRANSCRIBE_OK;
}

transcribe_status decode_piece(const TinyASRModel &    m,
                               const EncoderGraph &    g,
                               int                     language,
                               SessionCore *           session,
                               const PhraseBoost *     boost,
                               std::vector<Emission> & out) {
    const float * encoded = ggml_get_data_f32(g.output);
    const int     frames  = static_cast<int>(g.output->ne[1]);
    return g.is_zap ? zap_decode(m.zap_cfg, m.zap_host, encoded, frames, language, session, boost, out) :
                      decode(m.weights, encoded, frames, language, session, boost, out);
}

transcribe_status run_one(transcribe_session &          s,
                          const float *                 pcm,
                          int                           n_samples,
                          int                           language,
                          const PhraseBoost *           boost,
                          std::vector<ggml_backend_t> & backends,
                          int                           batch_index) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (!pcm || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    s.t_mel_us    = 0;
    s.t_encode_us = 0;
    s.t_decode_us = 0;

    std::vector<chunking::AudioChunkSpan> spans(1);
    spans[0].valid_samples = n_samples;
    if (n_samples > k_max_whole_samples) {
        spans = chunking::plan_quiet_energy_audio_chunks(pcm, n_samples, k_piece_samples, k_piece_cut_window,
                                                         k_piece_silence_dbfs);
    }
    std::vector<Emission> out;
    std::vector<Emission> piece_out;
    std::vector<Piece>    pieces;
    transcribe_status     st = TRANSCRIBE_OK;
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto & span = spans[i];
        if (i > 0) {
            s.release_scratch();
        }
        EncoderGraph g;
        st = encode_piece(s, pcm + span.start_sample, static_cast<int>(span.valid_samples), language, backends,
                          i == 0 ? batch_index : k_dump_none, g);
        if (st == TRANSCRIBE_ERR_INPUT_TOO_SHORT && spans.size() > 1) {
            st = TRANSCRIBE_OK;  // a tail of under 0.1 s holds no word
            continue;
        }
        if (st != TRANSCRIBE_OK) {
            break;
        }
        const auto    decode_start = ggml_time_us();
        // Parallel batch workers neither poll nor dump.
        SessionCore * core         = (batch_index < 0 && i == 0) || s.abort_cb ? &s : nullptr;
        st                         = decode_piece(m, g, language, core, boost, piece_out);
        s.t_decode_us += ggml_time_us() - decode_start;
        if (st != TRANSCRIBE_OK) {
            break;
        }
        out.insert(out.end(), piece_out.begin(), piece_out.end());
        if (!piece_out.empty()) {
            pieces.push_back({ out.size(), span.start_sample / 16, (span.start_sample + span.valid_samples + 8) / 16 });
        }
    }
    // An abort keeps the pieces that finished before it.
    if (st == TRANSCRIBE_OK || (st == TRANSCRIBE_ERR_ABORTED && !pieces.empty())) {
        populate(s, m.tok, out, pieces, /*streaming=*/false);
    }
    return st;
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    debug::init();
    auto &    m        = *static_cast<TinyASRModel *>(session->model);
    const int language = language_index(m, params->language);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    m.turn_language = language;
    PhraseBoost boost;
    build_boost(m, language, params, boost);
    session->release_scratch();
    return run_one(*session, pcm, n_samples, language, boost.empty() ? nullptr : &boost, m.plan.scheduler_list,
                   k_dump_single);
}

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    debug::init();
    auto &    m        = *static_cast<TinyASRModel *>(session->model);
    const int language = language_index(m, params->language);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    m.turn_language = language;
    PhraseBoost store;
    build_boost(m, language, params, store);
    const PhraseBoost * boost = store.empty() ? nullptr : &store;
    // Never invoke a caller callback from a worker.
    if (session->abort_cb || session->n_threads == 1 || n == 1) {
        return run_batch_serial(session, pcm, n_samples, n, [&](const float * samples, int count) {
            session->release_scratch();
            // The serial helper records invalid slots without calling this lambda.
            const int index = static_cast<int>(session->batch_results.size());
            return run_one(*session, samples, count, language, boost, m.plan.scheduler_list, index);
        });
    }
    // Independent graphs avoid padding variable lengths through the
    // chunkwise convolutions. Each worker needs its own backend workspace.
    const int threads = session->n_threads > 0 ? session->n_threads : default_n_threads();
    // Bound the number of simultaneous quadratic attention workspaces.
    const int workers = std::min({ n, threads, 2 });
    std::vector<std::unique_ptr<ggml_backend, decltype(&safe_backend_free)>> owned;
    std::vector<ggml_backend_t>                                              secondary;
    owned.reserve(m.plan.scheduler_list.size());
    for (auto * backend : m.plan.scheduler_list) {
        owned.emplace_back(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr), safe_backend_free);
        if (!owned.back()) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        secondary.push_back(owned.back().get());
    }
    session->batch_results.resize(n);
    run_on_threads(workers, [&](int worker) {
        auto & backends = worker == 0 ? m.plan.scheduler_list : secondary;
        for (int i = worker; i < n; i += workers) {
            transcribe_session item;
            item.model                = session->model;
            item.n_threads            = threads / workers;
            auto st                   = run_one(item, pcm[i], n_samples[i], language, boost, backends, i);
            session->batch_results[i] = item.capture_result(st);
        }
    });
    return TRANSCRIBE_OK;
}

struct TurnSession final : transcribe_turn_session {};

const TurnModelInfo & turn_info(const transcribe_model * model) {
    return static_cast<const TinyASRModel *>(model)->turn_info;
}

transcribe_turn_session * new_turn_session() {
    return new TurnSession();
}

// The makers ask the head at 0.24 s of silence and again at 0.48 s, over the
// turn so far; the clip is transcribed whole because the head reads the
// predictor after the text.
transcribe_status score_turn(transcribe_turn_session * session, const float * pcm, int64_t n_samples, float * p) {
    debug::init();
    auto & m = *static_cast<TinyASRModel *>(session->model);
    session->release_scratch();
    ScratchReleaseGuard guard;
    guard.session        = session;
    guard.armed          = true;
    session->t_mel_us    = 0;
    session->t_encode_us = 0;
    session->t_decode_us = 0;

    const int    language = m.turn_language;
    EncoderGraph g;
    if (auto st =
            encode_piece(*session, pcm, static_cast<int>(n_samples), language, m.plan.scheduler_list, k_dump_none, g);
        st != TRANSCRIBE_OK) {
        return st;
    }
    const auto            decode_start = ggml_time_us();
    std::vector<Emission> out;
    if (auto st = decode_piece(m, g, language, session, nullptr, out); st != TRANSCRIBE_OK) {
        return st;
    }
    *p = turn_end_probability(m.weights, ggml_get_data_f32(g.output), static_cast<int>(g.output->ne[1]), language, out);
    session->t_decode_us = ggml_time_us() - decode_start;
    return TRANSCRIBE_OK;
}

const TurnOps turn_ops = { turn_info, new_turn_session, score_turn };

}  // namespace

extern const Arch arch = {
    "tinyasr",
    load_header,
    load_weights,
    init_context,
    run,
    run_batch,
    /* stream_validate */ nullptr,
    stream_begin,
    stream_feed,
    stream_finalize,
    stream_reset,
    /* accepts_ext_kind */ nullptr,
    /* run_validate */ nullptr,
    /* diarize */ nullptr,
    /* langid */ nullptr,
    /* vad */ nullptr,
    /* turn */ &turn_ops,
};

}  // namespace transcribe::tinyasr
