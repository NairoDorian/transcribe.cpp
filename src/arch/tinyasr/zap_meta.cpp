#include "zap_meta.h"

#include "gguf.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace transcribe::tinyasr {

namespace {

transcribe_status bad_key(const char * key) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing or incompatible metadata: %s", key);
    return TRANSCRIBE_ERR_GGUF;
}

bool get_u32_or_i32(const gguf_context * gguf, const char * key, uint32_t & out) {
    if (read_uint32_kv(gguf, key, out) == KvResult::Ok) {
        return true;
    }
    int32_t s = 0;
    if (read_int32_kv(gguf, key, s) == KvResult::Ok) {
        out = static_cast<uint32_t>(s);
        return s >= 0;
    }
    return false;
}

// Read a per-stack field as either an int32/uint32 array or a uniform scalar.
bool read_stack_field(const gguf_context * gguf, const char * key, int n, std::vector<int> & out) {
    const int64_t kid = gguf_find_key(gguf, key);
    if (kid < 0) {
        return false;
    }
    const gguf_type kt = gguf_get_kv_type(gguf, kid);
    out.assign(static_cast<size_t>(n), 0);
    if (kt == GGUF_TYPE_ARRAY) {
        const gguf_type et = gguf_get_arr_type(gguf, kid);
        const size_t    an = gguf_get_arr_n(gguf, kid);
        if (an != static_cast<size_t>(n) || (et != GGUF_TYPE_INT32 && et != GGUF_TYPE_UINT32)) {
            return false;
        }
        const void * data = gguf_get_arr_data(gguf, kid);
        if (data == nullptr) {
            return false;
        }
        if (et == GGUF_TYPE_INT32) {
            const auto * p = static_cast<const int32_t *>(data);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = p[i];
            }
        } else {
            const auto * p = static_cast<const uint32_t *>(data);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = static_cast<int>(p[i]);
            }
        }
        return true;
    }
    if (kt == GGUF_TYPE_INT32) {
        const int v = gguf_get_val_i32(gguf, kid);
        for (int i = 0; i < n; ++i) {
            out[static_cast<size_t>(i)] = v;
        }
        return true;
    }
    if (kt == GGUF_TYPE_UINT32) {
        const int v = static_cast<int>(gguf_get_val_u32(gguf, kid));
        for (int i = 0; i < n; ++i) {
            out[static_cast<size_t>(i)] = v;
        }
        return true;
    }
    return false;
}

}  // namespace

bool zap_is_arch(const gguf_context * gguf) {
    if (!gguf) {
        return false;
    }
    std::string arch;
    if (read_string_kv(gguf, "stt.tinyasr.arch", arch) == KvResult::Ok) {
        return arch == "zapformer";
    }
    // Fallback for GGUFs written before stt.tinyasr.arch existed: zapformer
    // configs carry output_downsampling_factor/dec_conv2_k and a 4-stack
    // geometry that zipformer does not.
    uint32_t v = 0;
    if (read_uint32_kv(gguf, "stt.tinyasr.output_downsampling_factor", v) == KvResult::Ok) {
        return true;
    }
    if (read_uint32_kv(gguf, "stt.tinyasr.dec_conv2_k", v) == KvResult::Ok) {
        return true;
    }
    return false;
}

transcribe_status zap_read_config(const gguf_context * gguf, ZapConfig & cfg) {
    if (!gguf) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    cfg = ZapConfig{};

    uint32_t u = 0;
    if (!get_u32_or_i32(gguf, "stt.tinyasr.n_stacks", u)) {
        return bad_key("stt.tinyasr.n_stacks");
    }
    cfg.n_stacks = static_cast<int>(u);
    if (cfg.n_stacks <= 0 || cfg.n_stacks > 16) {
        return bad_key("stt.tinyasr.n_stacks");
    }

    struct U32Field {
        const char * key;
        int *        dst;
    };

    const U32Field required[] = {
        { "stt.tinyasr.output_downsampling_factor", &cfg.out_ds          },
        { "stt.tinyasr.left_context",               &cfg.left_context    },
        { "stt.tinyasr.chunk",                      &cfg.chunk           },
        { "stt.tinyasr.context",                    &cfg.context         },
        { "stt.tinyasr.dec_conv2_k",                &cfg.dec_conv2_k     },
        { "stt.tinyasr.n_langs",                    &cfg.n_langs         },
        { "stt.tinyasr.shared",                     &cfg.shared          },
        { "stt.tinyasr.lang_size",                  &cfg.lang_size       },
        { "stt.tinyasr.first_block_all",            &cfg.first_block_all },
        { "stt.tinyasr.vocab",                      &cfg.vocab           },
    };
    for (const auto & f : required) {
        if (!get_u32_or_i32(gguf, f.key, u)) {
            return bad_key(f.key);
        }
        *f.dst = static_cast<int>(u);
    }

    const U32Field optional[] = {
        { "stt.tinyasr.decoder_dim",      &cfg.decoder_dim  },
        { "stt.tinyasr.joiner_dim",       &cfg.joiner_dim   },
        { "stt.tinyasr.blank",            &cfg.blank        },
        { "stt.tinyasr.causal",           &cfg.causal       },
        { "stt.tinyasr.zap_embed_causal", &cfg.embed_causal },
        { "stt.tinyasr.zap_proj_raw",     &cfg.proj_raw     },
    };
    for (const auto & f : optional) {
        if (get_u32_or_i32(gguf, f.key, u)) {
            *f.dst = static_cast<int>(u);
        }
    }
    if (get_u32_or_i32(gguf, "stt.tinyasr.active_lang_blocks", u)) {
        cfg.active_lang_blocks = static_cast<int>(u);
    } else if (cfg.lang_size > 0 && cfg.vocab > cfg.shared) {
        cfg.active_lang_blocks = (cfg.vocab - cfg.shared) / cfg.lang_size;
    }
    if (get_u32_or_i32(gguf, "stt.tinyasr.num_freqs", u)) {
        cfg.num_freqs = static_cast<int>(u);
    }
    // The runtime has fixed-size decoder buffers, a 16-row language table and a
    // 2x output downsampler; reject any other geometry before it is used.
    if (cfg.n_langs < 1 || cfg.n_langs > 16) {
        return bad_key("stt.tinyasr.n_langs");
    }
    if (cfg.out_ds != 2) {
        return bad_key("stt.tinyasr.output_downsampling_factor");
    }
    if (cfg.context < 1 || cfg.context > 16) {
        return bad_key("stt.tinyasr.context");
    }
    if (cfg.dec_conv2_k < 1 || cfg.dec_conv2_k > cfg.context) {
        return bad_key("stt.tinyasr.dec_conv2_k");
    }
    if (cfg.decoder_dim != 512) {
        return bad_key("stt.tinyasr.decoder_dim");
    }
    if (cfg.joiner_dim != 512) {
        return bad_key("stt.tinyasr.joiner_dim");
    }
    if (cfg.blank != 0) {
        return bad_key("stt.tinyasr.blank");
    }
    // The angular basis is built for 64 frequencies.
    if (cfg.num_freqs != 64) {
        return bad_key("stt.tinyasr.num_freqs");
    }
    if (cfg.vocab <= 0 || cfg.shared < 0 || cfg.lang_size < 0) {
        return bad_key("stt.tinyasr.vocab");
    }
    if (cfg.lang_size == 0) {
        if (cfg.shared != cfg.vocab) {
            return bad_key("stt.tinyasr.shared");
        }
    } else if ((cfg.active_lang_blocks != 1 && cfg.active_lang_blocks != cfg.n_langs) ||
               static_cast<int64_t>(cfg.shared) + static_cast<int64_t>(cfg.active_lang_blocks) * cfg.lang_size !=
                   cfg.vocab) {
        return bad_key("stt.tinyasr.active_lang_blocks");
    }
    // Optional per-language exclusive-character sets (own.json). Absent keys
    // preserve the old behaviour (no own-character token masking).
    {
        std::vector<std::string> own(static_cast<size_t>(cfg.n_langs));
        bool                     any = false;
        for (int i = 0; i < cfg.n_langs; ++i) {
            const std::string key = "stt.tinyasr.own." + std::to_string(i);
            std::string       val;
            const KvResult    r = read_string_kv(gguf, key.c_str(), val);
            if (r == KvResult::Ok) {
                own[static_cast<size_t>(i)] = std::move(val);
                any                         = true;
            } else if (r == KvResult::BadType) {
                return bad_key(key.c_str());
            }
        }
        if (any) {
            cfg.own = std::move(own);
        }
    }
    // Streaming starts each window 6 mel frames before the last one ended.
    if (cfg.chunk < 4 || cfg.chunk > k_max_chunk || cfg.chunk % 2 != 0 || cfg.left_context <= 0 ||
        cfg.left_context > k_max_left_context) {
        return bad_key("stt.tinyasr geometry");
    }

    std::vector<int> dims_stacks;
    const char *     stack_keys[] = {
        "stt.tinyasr.encoder_dim",  "stt.tinyasr.num_encoder_layers", "stt.tinyasr.downsampling_factor",
        "stt.tinyasr.num_heads",    "stt.tinyasr.query_head_dim",     "stt.tinyasr.value_head_dim",
        "stt.tinyasr.pos_head_dim", "stt.tinyasr.cnn_module_kernel",
    };
    std::vector<std::vector<int>> vals(8);
    for (int i = 0; i < 8; ++i) {
        if (!read_stack_field(gguf, stack_keys[i], cfg.n_stacks, vals[static_cast<size_t>(i)])) {
            return bad_key(stack_keys[i]);
        }
    }
    std::vector<int> ff;
    const bool       have_ff = read_stack_field(gguf, "stt.tinyasr.feedforward_dim", cfg.n_stacks, ff);
    cfg.stacks.resize(static_cast<size_t>(cfg.n_stacks));
    int max_ds       = 1;
    int total_layers = 0;
    for (int i = 0; i < cfg.n_stacks; ++i) {
        auto & s = cfg.stacks[static_cast<size_t>(i)];
        s.dim    = vals[0][static_cast<size_t>(i)];
        s.layers = vals[1][static_cast<size_t>(i)];
        s.ds     = vals[2][static_cast<size_t>(i)];
        s.heads  = vals[3][static_cast<size_t>(i)];
        s.qdim   = vals[4][static_cast<size_t>(i)];
        s.vdim   = vals[5][static_cast<size_t>(i)];
        s.pdim   = vals[6][static_cast<size_t>(i)];
        s.kernel = vals[7][static_cast<size_t>(i)];
        s.ff     = have_ff ? ff[static_cast<size_t>(i)] : 0;
        // kernel 0 = no convolution module in this stack.
        if (s.dim <= 0 || s.dim > k_max_dim || s.layers <= 0 || s.layers > k_max_layers - total_layers || s.ds <= 0 ||
            s.ds > cfg.chunk || s.heads <= 0 || s.heads > k_max_heads || s.qdim <= 0 || s.qdim > k_max_head_dim ||
            s.vdim <= 0 || s.vdim > k_max_head_dim || s.pdim <= 0 || s.pdim > k_max_head_dim || s.kernel < 0 ||
            s.kernel == 1 || s.kernel > k_max_kernel || s.ff < 0 || s.ff > 4 * k_max_dim) {
            return bad_key("stt.tinyasr stack geometry");
        }
        if (cfg.left_context % cfg.chunk != 0 || cfg.chunk % s.ds != 0) {
            return bad_key("stt.tinyasr chunk geometry");
        }
        max_ds = std::max(max_ds, s.ds);
        total_layers += s.layers;
    }
    // The stem writes 256 channels, and the joiner reads two of the encoder's
    // frames as one 512-wide vector.
    if (cfg.stacks[0].dim != 256) {
        return bad_key("stt.tinyasr.encoder_dim");
    }
    // The full-context graph pads the frames to a multiple of the largest
    // factor, then reshapes by every factor and by the output's 2.
    bool divides = max_ds % cfg.out_ds == 0;
    for (const auto & s : cfg.stacks) {
        divides = divides && max_ds % s.ds == 0;
    }
    if (!divides) {
        return bad_key("stt.tinyasr.downsampling_factor");
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::tinyasr
