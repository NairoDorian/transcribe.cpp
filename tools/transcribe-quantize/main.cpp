// transcribe-quantize - re-quantize a transcribe.cpp GGUF.
//
// Reads an input GGUF (typically the source/reference-dtype conversion),
// walks every tensor, and writes a new GGUF where each tensor's dtype is
// chosen by a per-preset table. The dequantize → fp32 → requantize path
// uses ggml's reference quantizers (the same ones llama.cpp's
// llama-quantize uses), so the output is bit-compatible with anything
// that consumes standard GGUF blocks.
//
// Quants live in C++ rather than the Python converters because gguf-py
// has no K-quant / IQ-quant support: conversion stays Python (checkpoint →
// reference-dtype GGUF), every derived quant is produced here against libggml.
//
// The tool is intentionally family-aware in exactly one place: the
// policy (classify_tensor() plus the general.architecture-scoped rules
// in resolve_target_type()). If you change a family tensor catalog,
// keep this policy and the loader's dtype allowlists in sync.
//
// Output writes use gguf_write_to_file() with only_meta=false: the
// gguf_context's tensor list owns its own ggml_context, and tensor data
// is held inside that context, so the writer streams everything in one
// pass without any external file handling.

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "policy.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using transcribe::quantize::find_preset;
using transcribe::quantize::Preset;
using transcribe::quantize::preset_table;
using transcribe::quantize::resolve_target_type;

namespace {

// Special sentinel for "keep tensor's original dtype unchanged".
constexpr ggml_type kKeepSourceType = GGML_TYPE_COUNT;

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

bool parse_ggml_type_name(const std::string & raw, ggml_type & out) {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s == "keep" || s == "orig") {
        out = kKeepSourceType;
        return true;
    }
    if (s == "f32" || s == "fp32") {
        out = GGML_TYPE_F32;
        return true;
    }
    if (s == "f16" || s == "fp16") {
        out = GGML_TYPE_F16;
        return true;
    }
    if (s == "bf16") {
        out = GGML_TYPE_BF16;
        return true;
    }
    if (s == "q8_0") {
        out = GGML_TYPE_Q8_0;
        return true;
    }
    if (s == "q6_k") {
        out = GGML_TYPE_Q6_K;
        return true;
    }
    if (s == "q5_k") {
        out = GGML_TYPE_Q5_K;
        return true;
    }
    if (s == "q5_1") {
        out = GGML_TYPE_Q5_1;
        return true;
    }
    if (s == "q5_0") {
        out = GGML_TYPE_Q5_0;
        return true;
    }
    if (s == "q4_k") {
        out = GGML_TYPE_Q4_K;
        return true;
    }
    if (s == "q4_1") {
        out = GGML_TYPE_Q4_1;
        return true;
    }
    if (s == "q4_0") {
        out = GGML_TYPE_Q4_0;
        return true;
    }
    if (s == "q3_k") {
        out = GGML_TYPE_Q3_K;
        return true;
    }
    if (s == "q2_k") {
        out = GGML_TYPE_Q2_K;
        return true;
    }
    if (s == "iq4_nl") {
        out = GGML_TYPE_IQ4_NL;
        return true;
    }
    if (s == "iq4_xs") {
        out = GGML_TYPE_IQ4_XS;
        return true;
    }
    if (s == "iq3_s") {
        out = GGML_TYPE_IQ3_S;
        return true;
    }
    if (s == "iq3_xxs") {
        out = GGML_TYPE_IQ3_XXS;
        return true;
    }
    if (s == "iq2_s") {
        out = GGML_TYPE_IQ2_S;
        return true;
    }
    if (s == "iq2_xs") {
        out = GGML_TYPE_IQ2_XS;
        return true;
    }
    if (s == "iq2_xxs") {
        out = GGML_TYPE_IQ2_XXS;
        return true;
    }
    if (s == "iq1_m") {
        out = GGML_TYPE_IQ1_M;
        return true;
    }
    if (s == "iq1_s") {
        out = GGML_TYPE_IQ1_S;
        return true;
    }
    if (s == "tq1_0") {
        out = GGML_TYPE_TQ1_0;
        return true;
    }
    if (s == "tq2_0") {
        out = GGML_TYPE_TQ2_0;
        return true;
    }
    if (s == "q2_0") {
        out = GGML_TYPE_Q2_0;
        return true;
    }
    return false;
}

// Glob matcher supporting '*' (matches any sequence of chars, including empty).
bool wildcard_match(const std::string & pattern, const std::string & text) {
    size_t pi = 0, ti = 0;
    size_t star_p = std::string::npos, star_t = 0;
    while (ti < text.size()) {
        if (pi < pattern.size() && pattern[pi] == text[ti]) {
            ++pi;
            ++ti;
        } else if (pi < pattern.size() && pattern[pi] == '*') {
            star_p = pi++;
            star_t = ti;
        } else if (star_p != std::string::npos) {
            pi = star_p + 1;
            ti = ++star_t;
        } else {
            return false;
        }
    }
    while (pi < pattern.size() && pattern[pi] == '*') {
        ++pi;
    }
    return pi == pattern.size();
}

struct OverrideRule {
    std::string pattern;
    ggml_type   type = kKeepSourceType;
};

bool parse_override_rule(const std::string & spec, OverrideRule & out) {
    const size_t eq = spec.rfind('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        return false;
    }
    const std::string pat  = trim_ascii(spec.substr(0, eq));
    const std::string tstr = trim_ascii(spec.substr(eq + 1));
    if (pat.empty() || !parse_ggml_type_name(tstr, out.type)) {
        return false;
    }
    out.pattern = pat;
    return true;
}

bool load_override_file(const char * path, std::vector<OverrideRule> & rules) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "transcribe-quantize: cannot open override file %s\n", path);
        return false;
    }
    std::string line;
    int         lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        // Strip '#' comments.
        const size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line.erase(hash);
        }
        line = trim_ascii(line);
        if (line.empty()) {
            continue;
        }
        OverrideRule r;
        if (!parse_override_rule(line, r)) {
            std::fprintf(stderr, "transcribe-quantize: invalid override at %s:%d: %s\n", path, lineno, line.c_str());
            return false;
        }
        rules.push_back(std::move(r));
    }
    return true;
}

using ImatrixMap = std::unordered_map<std::string, std::vector<float>>;

bool load_imatrix_file(const char * path, ImatrixMap & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "transcribe-quantize: cannot open imatrix file %s\n", path);
        return false;
    }
    char magic[4] = {};
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "TIMX", 4) != 0) {
        std::fprintf(stderr, "transcribe-quantize: invalid imatrix magic in %s (expected TIMX)\n", path);
        return false;
    }
    uint32_t version = 0, n_tensors = 0;
    f.read(reinterpret_cast<char *>(&version), sizeof(version));
    f.read(reinterpret_cast<char *>(&n_tensors), sizeof(n_tensors));
    if (!f || version != 1) {
        std::fprintf(stderr, "transcribe-quantize: unsupported imatrix version %u in %s\n", version, path);
        return false;
    }
    for (uint32_t i = 0; i < n_tensors; ++i) {
        uint32_t name_len = 0;
        f.read(reinterpret_cast<char *>(&name_len), sizeof(name_len));
        if (!f || name_len == 0 || name_len > 4096) {
            std::fprintf(stderr, "transcribe-quantize: corrupt imatrix tensor name length at entry %u\n", i);
            return false;
        }
        std::string name(name_len, '\0');
        f.read(name.data(), name_len);
        uint32_t n_cols = 0;
        f.read(reinterpret_cast<char *>(&n_cols), sizeof(n_cols));
        if (!f || n_cols == 0 || n_cols > 1048576) {
            std::fprintf(stderr, "transcribe-quantize: corrupt imatrix column count %u for %s\n", n_cols, name.c_str());
            return false;
        }
        std::vector<float> vals(n_cols);
        f.read(reinterpret_cast<char *>(vals.data()), static_cast<std::streamsize>(n_cols * sizeof(float)));
        if (!f) {
            std::fprintf(stderr, "transcribe-quantize: truncated imatrix payload for %s\n", name.c_str());
            return false;
        }
        for (float & v : vals) {
            if (!std::isfinite(v) || v <= 0.0f) {
                v = 1e-8f;
            }
        }
        out.emplace(std::move(name), std::move(vals));
    }
    return true;
}

bool is_2d_quantizable_weight(const ggml_tensor * t) {
    if (ggml_n_dims(t) != 2) {
        return false;
    }
    const std::string name(t->name);
    if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) {
        return false;
    }
    // Never auto-quantize norm weights if they somehow had 2D shape.
    if (name.find("norm") != std::string::npos) {
        return false;
    }
    return true;
}

ggml_type apply_block_divisibility(ggml_type    target,
                                   ggml_type    src_type,
                                   ggml_type    fallback_type,
                                   int64_t      ne0,
                                   const char * tname) {
    if (target == kKeepSourceType) {
        return src_type;
    }
    const int64_t blck = ggml_blck_size(target);
    if (blck <= 1 || (ne0 % blck) == 0) {
        return target;
    }
    if (fallback_type == kKeepSourceType) {
        std::fprintf(stderr, "  [fallback] %s (ne0=%lld %% %lld != 0): keeping %s\n", tname, (long long) ne0,
                     (long long) blck, ggml_type_name(src_type));
        return src_type;
    }
    const int64_t fb_blck = ggml_blck_size(fallback_type);
    if (fb_blck <= 1 || (ne0 % fb_blck) == 0) {
        return fallback_type;
    }
    std::fprintf(stderr, "  [fallback] %s (ne0=%lld incompatible with %s and %s): keeping %s\n", tname, (long long) ne0,
                 ggml_type_name(target), ggml_type_name(fallback_type), ggml_type_name(src_type));
    return src_type;
}

// ---------------------------------------------------------------------------
// Per-tensor requant
// ---------------------------------------------------------------------------

// Walk type traits to dequantize an arbitrary input tensor into fp32.
// Mirrors decoder.cpp's read_tensor_to_f32 (including the F32 fast
// path that exists because the type_traits[F32] entry leaves to_float
// null upstream — F32 dequant is the identity).
bool dequantize_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    const int64_t nelem = ggml_nelements(t);
    if (nelem <= 0) {
        std::fprintf(stderr, "transcribe-quantize: tensor \"%s\" has nelem=%lld\n", t->name, (long long) nelem);
        return false;
    }
    out.resize((size_t) nelem);

    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, (size_t) nelem * sizeof(float));
        return true;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        std::fprintf(stderr, "transcribe-quantize: type %s has no to_float\n", ggml_type_name(t->type));
        return false;
    }
    tt->to_float(t->data, out.data(), nelem);
    return true;
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

struct PerTypeStats {
    int64_t n_tensors = 0;
    int64_t bytes     = 0;
};

const char * type_label(ggml_type t) {
    return ggml_type_name(t);
}

void print_stats(const std::map<ggml_type, PerTypeStats> & stats, const char * label) {
    int64_t total_bytes = 0;
    int64_t total_n     = 0;
    std::printf("  %-12s%-10s%s\n", "type", "tensors", "MB");
    for (const auto & kv : stats) {
        std::printf("  %-12s%-10lld%.1f\n", type_label(kv.first), (long long) kv.second.n_tensors,
                    (double) kv.second.bytes / (1024.0 * 1024.0));
        total_bytes += kv.second.bytes;
        total_n += kv.second.n_tensors;
    }
    std::printf("  %-12s%-10lld%.1f total (%s)\n", "", (long long) total_n, (double) total_bytes / (1024.0 * 1024.0),
                label);
}

// ---------------------------------------------------------------------------
// Bulk-KV trailer
// ---------------------------------------------------------------------------

// Large tokenizer KVs, in canonical trailer order. Mirrors BULK_KV_KEYS in
// scripts/lib/gguf_common.py: the Python converter relocates these to the end
// of the KV section so range-read consumers can fetch the small scalar
// metadata (general.*, stt.*, tokenizer identity) without pulling the multi-MB
// tokenizer tables. We re-assert that layout here because the quantizer's
// general.file_type override appends via ggml's remove-then-append setter,
// which would otherwise strand file_type — a tiny scalar a remote consumer
// wants — *after* the tokenizer trailer.
const char * const kBulkKvKeys[] = {
    "tokenizer.ggml.tokens", "tokenizer.ggml.scores",   "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges", "tokenizer.chat_template",
};

// Byte size of one element for the scalar element types that can appear inside
// a bulk array (strings are handled separately). gguf_type_size is not part of
// the public gguf.h, so we size the handful of types we actually move; 0 means
// "unexpected type, leave the key where it is."
size_t bulk_kv_elem_size(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

// Move the bulk tokenizer KVs to the very end of ctx's KV section, preserving
// each value. Every ggml gguf setter is remove-then-append, so reading a key's
// value into a local copy and re-setting it relocates it to the tail. Keys are
// processed in kBulkKvKeys order, so the trailer ends up canonical regardless
// of how they were interleaved on the way in. Absent keys are skipped. Mirrors
// move_bulk_metadata_last() in scripts/lib/gguf_common.py.
void move_bulk_kv_last(gguf_context * ctx) {
    for (const char * key : kBulkKvKeys) {
        const int64_t kid = gguf_find_key(ctx, key);
        if (kid < 0) {
            continue;  // not present — nothing to move
        }
        const gguf_type kv_type = gguf_get_kv_type(ctx, kid);
        if (kv_type == GGUF_TYPE_ARRAY) {
            const gguf_type elem = gguf_get_arr_type(ctx, kid);
            const size_t    n    = gguf_get_arr_n(ctx, kid);
            if (elem == GGUF_TYPE_STRING) {
                // Copy the strings out before the remove-then-append re-set
                // frees the originals.
                std::vector<std::string>  store(n);
                std::vector<const char *> ptrs(n);
                for (size_t i = 0; i < n; ++i) {
                    store[i] = gguf_get_arr_str(ctx, kid, i);
                }
                for (size_t i = 0; i < n; ++i) {
                    ptrs[i] = store[i].c_str();
                }
                gguf_set_arr_str(ctx, key, ptrs.data(), n);
            } else {
                const size_t esz = bulk_kv_elem_size(elem);
                if (esz == 0) {
                    continue;  // unexpected element type — leave it in place
                }
                // Copy the raw element bytes out before the re-set frees them.
                const void *        data = gguf_get_arr_data(ctx, kid);
                std::vector<int8_t> tmp(n * esz);
                if (!tmp.empty()) {
                    std::memcpy(tmp.data(), data, n * esz);
                }
                gguf_set_arr_data(ctx, key, elem, tmp.data(), n);
            }
        } else if (kv_type == GGUF_TYPE_STRING) {
            const std::string val = gguf_get_val_str(ctx, kid);
            gguf_set_val_str(ctx, key, val.c_str());
        }
        // Other scalar types are not expected among the bulk keys; ignore.
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

void print_usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s INPUT.gguf OUTPUT.gguf (--quant PRESET | --base-type TYPE) [options]\n"
                 "\n"
                 "  --quant PRESET         policy preset, one of:",
                 argv0);
    size_t         n       = 0;
    const Preset * presets = preset_table(n);
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(stderr, " %s", presets[i].name);
    }
    std::fprintf(stderr,
                 "\n"
                 "  --base-type TYPE       custom per-tensor mode default for 2D .weight tensors\n"
                 "                         (f32|f16|bf16|q8_0|q6_k|q5_k|q5_1|q5_0|q4_k|q4_1|q4_0|\n"
                 "                          q3_k|q2_k|iq4_nl|iq4_xs|iq3_s|iq3_xxs|iq2_s|iq2_xs|\n"
                 "                          iq2_xxs|iq1_m|iq1_s|tq1_0|tq2_0|q2_0|keep)\n"
                 "  --fallback-type TYPE   fallback when ne[0] %% blck_size != 0 (default: q8_0)\n"
                 "  --override PAT=TYPE    per-tensor wildcard override (repeatable, first-match-wins)\n"
                 "  --override-file PATH   file with PAT=TYPE lines (# comments allowed)\n"
                 "  --imatrix PATH         binary TIMX importance matrix for quantization\n"
                 "  --threads N            worker thread count (default: hardware concurrency)\n");
}

}  // namespace

int main(int argc, char ** argv) {
    const auto t0 = std::chrono::steady_clock::now();

    const char *              in_path       = nullptr;
    const char *              out_path      = nullptr;
    const char *              quant         = nullptr;
    const char *              base_type_arg = nullptr;
    const char *              fallback_arg  = nullptr;
    const char *              imatrix_path  = nullptr;
    int                       n_threads     = 0;
    std::vector<OverrideRule> override_rules;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quant" || a == "-q") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            quant = argv[++i];
        } else if (a == "--base-type") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            base_type_arg = argv[++i];
        } else if (a == "--fallback-type") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            fallback_arg = argv[++i];
        } else if (a == "--override") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            OverrideRule r;
            if (!parse_override_rule(argv[++i], r)) {
                std::fprintf(stderr, "transcribe-quantize: invalid --override %s\n", argv[i]);
                return 2;
            }
            override_rules.push_back(std::move(r));
        } else if (a == "--override-file") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            if (!load_override_file(argv[++i], override_rules)) {
                return 2;
            }
        } else if (a == "--imatrix") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            imatrix_path = argv[++i];
        } else if (a == "--threads" || a == "-t") {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            n_threads = std::atoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (in_path == nullptr) {
            in_path = argv[i];
        } else if (out_path == nullptr) {
            out_path = argv[i];
        } else {
            std::fprintf(stderr, "transcribe-quantize: unexpected argument %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }
    if (in_path == nullptr || out_path == nullptr || (quant == nullptr && base_type_arg == nullptr)) {
        print_usage(argv[0]);
        return 2;
    }
    if (quant != nullptr && base_type_arg != nullptr) {
        std::fprintf(stderr, "transcribe-quantize: specify either --quant or --base-type, not both\n");
        return 2;
    }

    const Preset * preset        = nullptr;
    ggml_type      base_type     = kKeepSourceType;
    ggml_type      fallback_type = GGML_TYPE_Q8_0;

    if (quant != nullptr) {
        preset = find_preset(quant);
        if (preset == nullptr) {
            std::fprintf(stderr, "transcribe-quantize: unknown preset %s\n", quant);
            print_usage(argv[0]);
            return 2;
        }
    } else {
        if (!parse_ggml_type_name(base_type_arg, base_type)) {
            std::fprintf(stderr, "transcribe-quantize: unknown --base-type %s\n", base_type_arg);
            return 2;
        }
    }
    if (fallback_arg != nullptr) {
        if (!parse_ggml_type_name(fallback_arg, fallback_type)) {
            std::fprintf(stderr, "transcribe-quantize: unknown --fallback-type %s\n", fallback_arg);
            return 2;
        }
    }

    if (n_threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        n_threads         = hc > 0 ? static_cast<int>(hc) : 4;
    }

    ImatrixMap imatrix;
    if (imatrix_path != nullptr) {
        if (!load_imatrix_file(imatrix_path, imatrix)) {
            return 1;
        }
        std::printf("imatrix: loaded %zu tensors from %s\n", imatrix.size(), imatrix_path);
    }

    if (preset != nullptr) {
        std::printf("transcribe-quantize: %s -> %s (preset %s, %zu overrides, %d threads)\n", in_path, out_path,
                    preset->name, override_rules.size(), n_threads);
    } else {
        std::printf("transcribe-quantize: %s -> %s (base %s, fallback %s, %zu overrides, %d threads)\n", in_path,
                    out_path, base_type == kKeepSourceType ? "keep" : ggml_type_name(base_type),
                    fallback_type == kKeepSourceType ? "keep" : ggml_type_name(fallback_type), override_rules.size(),
                    n_threads);
    }

    // Load input gguf with tensor data into a ggml_context.
    ggml_context *   ctx_in = nullptr;
    gguf_init_params in_params{};
    in_params.no_alloc     = false;
    in_params.ctx          = &ctx_in;
    gguf_context * gguf_in = gguf_init_from_file(in_path, in_params);
    if (gguf_in == nullptr) {
        std::fprintf(stderr, "transcribe-quantize: failed to read %s\n", in_path);
        return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(gguf_in);
    std::printf("input: %lld tensors\n", (long long) n_tensors);

    std::string arch;
    if (const int64_t k = gguf_find_key(gguf_in, "general.architecture");
        k >= 0 && gguf_get_kv_type(gguf_in, k) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(gguf_in, k);
    }
    std::printf("architecture: %s\n", arch.empty() ? "(unknown)" : arch.c_str());

    struct PlanEntry {
        ggml_tensor * src;
        ggml_tensor * dst;
        ggml_type     dst_type;
        size_t        dst_nbytes;
        const float * imatrix_ptr;
    };

    std::vector<PlanEntry> plan;
    plan.reserve((size_t) n_tensors);
    size_t                            total_data_bytes = 0;
    std::map<ggml_type, PerTypeStats> in_stats, out_stats;
    int64_t                           imatrix_hits   = 0;
    int64_t                           imatrix_misses = 0;
    int64_t                           override_hits  = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *  tname = gguf_get_tensor_name(gguf_in, i);
        ggml_tensor * t     = ggml_get_tensor(ctx_in, tname);
        if (t == nullptr) {
            std::fprintf(stderr, "transcribe-quantize: tensor %s missing from ctx_in\n", tname);
            ggml_free(ctx_in);
            gguf_free(gguf_in);
            return 1;
        }
        const std::string name(t->name);

        ggml_type dst_type = t->type;
        if (t->type == GGML_TYPE_TQ1_G128) {
            dst_type = GGML_TYPE_TQ1_G128;
        } else {
            bool matched_override = false;
            for (const auto & rule : override_rules) {
                if (wildcard_match(rule.pattern, name)) {
                    dst_type         = apply_block_divisibility(rule.type, t->type, fallback_type, t->ne[0], t->name);
                    matched_override = true;
                    ++override_hits;
                    break;
                }
            }
            if (!matched_override) {
                if (preset != nullptr) {
                    dst_type = resolve_target_type(*preset, name, t->ne[0], arch);
                } else if (is_2d_quantizable_weight(t)) {
                    dst_type = apply_block_divisibility(base_type, t->type, fallback_type, t->ne[0], t->name);
                } else {
                    dst_type = t->type;
                }
            }
        }

        const float * im_ptr = nullptr;
        if (t->type != dst_type && ggml_is_quantized(dst_type)) {
            auto it = imatrix.find(name);
            if (it != imatrix.end() && static_cast<int64_t>(it->second.size()) == t->ne[0]) {
                im_ptr = it->second.data();
                ++imatrix_hits;
            } else if (!imatrix.empty()) {
                ++imatrix_misses;
            }
            if (ggml_quantize_requires_imatrix(dst_type) && im_ptr == nullptr) {
                std::fprintf(stderr,
                             "transcribe-quantize: tensor \"%s\" -> %s requires an imatrix entry (ne[0]=%lld)\n",
                             t->name, ggml_type_name(dst_type), (long long) t->ne[0]);
                ggml_free(ctx_in);
                gguf_free(gguf_in);
                return 1;
            }
        }

        int64_t nrows = 1;
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            nrows *= t->ne[d];
        }
        const size_t row_size = ggml_row_size(dst_type, t->ne[0]);
        const size_t nb       = row_size * (size_t) nrows;

        plan.push_back({ t, nullptr, dst_type, nb, im_ptr });
        total_data_bytes += nb;
        total_data_bytes = (total_data_bytes + 31) & ~size_t{ 31 };

        in_stats[t->type].n_tensors += 1;
        in_stats[t->type].bytes += (int64_t) ggml_nbytes(t);
        out_stats[dst_type].n_tensors += 1;
        out_stats[dst_type].bytes += (int64_t) nb;
    }

    const size_t per_tensor_overhead = ggml_tensor_overhead();
    const size_t mem_size            = total_data_bytes + (size_t) n_tensors * per_tensor_overhead +
                                       16 * 1024 * 1024;  // 16 MB safety pad for alignment + bookkeeping

    std::printf(
        "plan: %.1f MB tensor data, %.1f MB context buffer (overrides matched: %lld, imatrix hits/misses: %lld/%lld)\n",
        (double) total_data_bytes / (1024.0 * 1024.0), (double) mem_size / (1024.0 * 1024.0), (long long) override_hits,
        (long long) imatrix_hits, (long long) imatrix_misses);
    std::printf("\ninput tensor types:\n");
    print_stats(in_stats, "input");
    std::printf("\noutput tensor types:\n");
    print_stats(out_stats, "output");
    std::printf("\n");

    ggml_init_params out_init{};
    out_init.mem_size      = mem_size;
    out_init.mem_buffer    = nullptr;
    out_init.no_alloc      = false;
    ggml_context * ctx_out = ggml_init(out_init);
    if (ctx_out == nullptr) {
        std::fprintf(stderr, "transcribe-quantize: ggml_init(out) failed\n");
        gguf_free(gguf_in);
        return 1;
    }

    gguf_context * gguf_out = gguf_init_empty();
    if (gguf_out == nullptr) {
        std::fprintf(stderr, "transcribe-quantize: gguf_init_empty failed\n");
        ggml_free(ctx_out);
        gguf_free(gguf_in);
        return 1;
    }

    gguf_set_kv(gguf_out, gguf_in);
    if (preset != nullptr) {
        gguf_set_val_u32(gguf_out, "general.file_type", preset->file_type);
    }
    move_bulk_kv_last(gguf_out);

    // Pre-allocate destination tensors and initialize quant lookup tables
    // sequentially on the main thread so worker threads only write to disjoint
    // dst->data buffers and never race on ggml_quantize_init().
    std::set<ggml_type> quant_types_to_init;
    for (PlanEntry & e : plan) {
        ggml_tensor * src    = e.src;
        const int     n_dims = ggml_n_dims(src);
        ggml_tensor * dst    = ggml_new_tensor(ctx_out, e.dst_type, n_dims, src->ne);
        if (dst == nullptr) {
            std::fprintf(stderr,
                         "transcribe-quantize: ggml_new_tensor failed for %s "
                         "(out of context memory?)\n",
                         src->name);
            ggml_free(ctx_out);
            gguf_free(gguf_in);
            gguf_free(gguf_out);
            return 1;
        }
        ggml_set_name(dst, src->name);
        gguf_add_tensor(gguf_out, dst);
        e.dst = dst;
        if (src->type != dst->type && ggml_is_quantized(dst->type)) {
            quant_types_to_init.insert(dst->type);
        }
    }
    for (ggml_type qt : quant_types_to_init) {
        ggml_quantize_init(qt);
    }

    std::atomic<size_t>  next_idx{ 0 };
    std::atomic<int64_t> requantized{ 0 };
    std::atomic<int64_t> copied{ 0 };
    std::atomic<bool>    had_error{ false };

    auto worker = [&]() {
        std::vector<float> fp32_scratch;
        while (!had_error.load(std::memory_order_relaxed)) {
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= plan.size()) {
                break;
            }
            const PlanEntry & e   = plan[idx];
            ggml_tensor *     src = e.src;
            ggml_tensor *     dst = e.dst;
            if (src->type == dst->type) {
                std::memcpy(dst->data, src->data, ggml_nbytes(src));
                copied.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (!dequantize_to_f32(src, fp32_scratch)) {
                    had_error.store(true, std::memory_order_relaxed);
                    break;
                }
                const int64_t n_per_row = src->ne[0];
                int64_t       nrows     = 1;
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    nrows *= src->ne[d];
                }
                ggml_quantize_chunk(dst->type, fp32_scratch.data(), dst->data,
                                    /*start=*/0, nrows, n_per_row, e.imatrix_ptr);
                requantized.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    const int effective_threads = std::max(1, std::min<int>(n_threads, static_cast<int>(plan.size())));
    if (effective_threads == 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(effective_threads);
        for (int t = 0; t < effective_threads; ++t) {
            threads.emplace_back(worker);
        }
        for (auto & th : threads) {
            th.join();
        }
    }

    if (had_error.load()) {
        ggml_free(ctx_out);
        gguf_free(gguf_in);
        gguf_free(gguf_out);
        ggml_quantize_free();
        return 1;
    }

    std::printf("processed: %lld requantized, %lld copied\n", (long long) requantized.load(),
                (long long) copied.load());

    if (!gguf_write_to_file(gguf_out, out_path, /*only_meta=*/false)) {
        std::fprintf(stderr, "transcribe-quantize: gguf_write_to_file failed\n");
        ggml_free(ctx_out);
        gguf_free(gguf_in);
        gguf_free(gguf_out);
        ggml_quantize_free();
        return 1;
    }

    ggml_free(ctx_out);
    gguf_free(gguf_out);
    gguf_free(gguf_in);
    ggml_quantize_free();

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("done in %.2fs. wrote %s\n", secs, out_path);
    return 0;
}
