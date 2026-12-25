// Unit test for the parakeet RNN-T language-allowlist mask: a blocked token
// can never win the argmax, every other score is untouched, and an empty
// mask is exactly the plain argmax (the byte-identical guarantee).
#include "arch/parakeet/decoder.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

using transcribe::parakeet::argmax_range_masked;
using transcribe::parakeet::token_confidence_f32;

float naive_token_confidence(const std::vector<float> & logits) {
    const int n = static_cast<int>(logits.size());
    if (n <= 1) {
        return 1.0f;
    }
    float max_l = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    std::vector<double> exps(static_cast<size_t>(n));
    double              sum = 0.0;
    for (int i = 0; i < n; ++i) {
        exps[static_cast<size_t>(i)] = std::exp(static_cast<double>(logits[i] - max_l));
        sum += exps[static_cast<size_t>(i)];
    }
    double entropy = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p = exps[static_cast<size_t>(i)] / sum;
        entropy -= p * std::log(p + 1e-10);
    }
    const double max_ent = std::log(static_cast<double>(n));
    return max_ent <= 0.0 ? 1.0f : static_cast<float>(1.0 - entropy / max_ent);
}

void test_token_confidence() {
    std::vector<float> scratch;

    // Trivial single-class case.
    {
        const std::vector<float> v = { 42.0f };
        CHECK(token_confidence_f32(v.data(), 1, scratch) == 1.0f);
    }

    // Uniform 8193-class distribution (confidence ~0).
    {
        const std::vector<float> v(8193, -3.5f);
        const float              got = token_confidence_f32(v.data(), static_cast<int>(v.size()), scratch);
        const float              ref = naive_token_confidence(v);
        CHECK(std::fabs(got - ref) < 1e-6f);
    }

    // Peaked ASR-like 8193-class logits (most entries well below -30 cutoff).
    {
        std::vector<float> v(8193, -50.0f);
        v[100]          = 12.5f;
        v[200]          = 9.1f;
        v[300]          = 2.0f;
        v[400]          = -17.4f;  // just above -30 cutoff (-29.9)
        v[500]          = -17.6f;  // just below -30 cutoff (-30.1)
        const float got = token_confidence_f32(v.data(), static_cast<int>(v.size()), scratch);
        const float ref = naive_token_confidence(v);
        CHECK(std::fabs(got - ref) < 1e-6f);
    }

    // Extreme dynamic range (overflow-safe shift + cutoff).
    {
        std::vector<float> v(1025, -1000.0f);
        v[0]            = 1000.0f;
        v[1]            = 998.5f;
        v[2]            = 975.0f;
        const float got = token_confidence_f32(v.data(), static_cast<int>(v.size()), scratch);
        const float ref = naive_token_confidence(v);
        CHECK(std::fabs(got - ref) < 1e-6f);
    }

    // Small mixed vector (n = 2).
    {
        const std::vector<float> v   = { 1.25f, -0.75f };
        const float              got = token_confidence_f32(v.data(), static_cast<int>(v.size()), scratch);
        const float              ref = naive_token_confidence(v);
        CHECK(std::fabs(got - ref) < 1e-6f);
    }

    // Non-finite inputs return 0.0f instead of 1.0f; mixed finite + -inf stays finite.
    {
        const float              nan = std::numeric_limits<float>::quiet_NaN();
        const float              inf = std::numeric_limits<float>::infinity();
        const std::vector<float> v0  = { nan, 1.0f, 2.0f };
        const std::vector<float> v1  = { 1.0f, nan, 2.0f };
        const std::vector<float> v2  = { -inf, -inf, -inf };
        const std::vector<float> v3  = { 1.0f, inf, 2.0f };
        const std::vector<float> v4  = { 1.25f, -inf, -0.75f };
        CHECK(token_confidence_f32(v0.data(), static_cast<int>(v0.size()), scratch) == 0.0f);
        CHECK(token_confidence_f32(v1.data(), static_cast<int>(v1.size()), scratch) == 0.0f);
        CHECK(token_confidence_f32(v2.data(), static_cast<int>(v2.size()), scratch) == 0.0f);
        CHECK(token_confidence_f32(v3.data(), static_cast<int>(v3.size()), scratch) == 0.0f);
        const float got4 = token_confidence_f32(v4.data(), static_cast<int>(v4.size()), scratch);
        const float ref4 = naive_token_confidence(v4);
        CHECK(std::isfinite(got4));
        CHECK(got4 > 0.0f && got4 < 1.0f);
        CHECK(std::fabs(got4 - ref4) < 1e-6f);
    }
}

void test_masked_argmax() {
    // id 2 is a disallowed locale tag with the top score; id 4 is next.
    const std::vector<float> logits = { 0.1f, 0.3f, 9.0f, -1.0f, 5.0f, 0.2f };
    const int                n      = static_cast<int>(logits.size());

    CHECK(argmax_range_masked(logits.data(), n, nullptr) == 2);
    const std::vector<uint8_t> none;
    CHECK(argmax_range_masked(logits.data(), n, &none) == 2);

    std::vector<uint8_t> block_tag = { 0, 0, 1 };  // shorter than n: tail unblocked
    CHECK(argmax_range_masked(logits.data(), n, &block_tag) == 4);

    // Blocking a token that would not win changes nothing.
    std::vector<uint8_t> block_other = { 0, 1, 0, 1, 0, 0 };
    CHECK(argmax_range_masked(logits.data(), n, &block_other) == 2);

    // Ties keep the first occurrence among the unblocked ids.
    const std::vector<float> tie = { 3.0f, 7.0f, 7.0f, 7.0f };
    std::vector<uint8_t>     b1  = { 0, 1, 0, 0 };
    CHECK(argmax_range_masked(tie.data(), 4, &b1) == 2);

    // Everything blocked has a defined answer (the plain argmax).
    std::vector<uint8_t> all = { 1, 1, 1, 1, 1, 1 };
    CHECK(argmax_range_masked(logits.data(), n, &all) == 2);
}

}  // namespace

int main() {
    test_masked_argmax();
    test_token_confidence();
    if (g_failures == 0) {
        std::printf("parakeet_language_mask_unit: OK\n");
    }
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
