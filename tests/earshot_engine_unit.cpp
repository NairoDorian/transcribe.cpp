// Earshot engine (src/transcribe-earshot-engine.* & src/transcribe-earshot2-engine.*):
// parity with upstream Rust crates (2.0.0 bit-exact Q15, 1.2.2 within 2e-4),
// bit-identity across kernel sets, batch vs streaming across multi-block clips
// and thread counts, reset, silence, and optional --bench throughput comparison.
#include "transcribe-earshot-engine.h"
#include "wav.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_EARSHOT_FIXTURES
#    error "TRANSCRIBE_EARSHOT_FIXTURES must point at tests/fixtures/earshot"
#endif

namespace {

namespace es = transcribe::earshot;

int g_failures = 0;

#define CHECK(cond, ...)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct Clip {
    std::string          name;
    std::vector<float>   pcm;
    std::vector<float>   reference_v1;
    std::vector<int32_t> reference_v2_q15;
};

bool load_clip(const std::string & name, Clip & clip) {
    const std::string base = std::string(TRANSCRIBE_EARSHOT_FIXTURES) + "/" + name;
    std::string       err;
    if (!transcribe_cli::load_wav_mono_16k(base + ".wav", clip.pcm, err)) {
        std::fprintf(stderr, "cannot load %s.wav: %s\n", name.c_str(), err.c_str());
        return false;
    }
    {
        std::ifstream in(base + ".scores.txt");
        std::string   line;
        while (std::getline(in, line)) {
            if (!line.empty() && line[0] != '#') {
                clip.reference_v1.push_back(std::stof(line));
            }
        }
    }
    {
        std::ifstream in(base + ".v2.scores_q15.txt");
        std::string   line;
        while (std::getline(in, line)) {
            if (!line.empty() && line[0] != '#') {
                clip.reference_v2_q15.push_back(std::stoi(line));
            }
        }
    }
    clip.name = name;
    return !clip.reference_v1.empty();
}

std::vector<float> stream_scores(const std::vector<float> & pcm, es::Isa isa, es::Version version) {
    es::Detector       det(isa, version);
    std::vector<float> out;
    out.reserve(pcm.size() / static_cast<size_t>(es::k_frame_samples));
    for (size_t i = 0; i + static_cast<size_t>(es::k_frame_samples) <= pcm.size();
         i += static_cast<size_t>(es::k_frame_samples)) {
        out.push_back(det.predict(pcm.data() + i));
    }
    return out;
}

std::vector<es::Isa> supported_sets() {
    std::vector<es::Isa> sets = { es::Isa::Baseline };
    for (es::Isa isa : { es::Isa::Avx2, es::Isa::Avx512 }) {
        if (es::isa_supported(isa)) {
            sets.push_back(isa);
        }
    }
    return sets;
}

void test_v1_reference_parity(const std::vector<Clip> & clips) {
    for (es::Isa isa : supported_sets()) {
        for (const Clip & clip : clips) {
            const std::vector<float> got = stream_scores(clip.pcm, isa, es::Version::V1);
            CHECK(got.size() == clip.reference_v1.size(), "v1 %s/%s: %zu frames vs %zu", es::isa_name(isa),
                  clip.name.c_str(), got.size(), clip.reference_v1.size());
            float worst = 0.0f;
            for (size_t i = 0; i < std::min(got.size(), clip.reference_v1.size()); ++i) {
                worst = std::max(worst, std::fabs(got[i] - clip.reference_v1[i]));
            }
            CHECK(worst <= 2e-4f, "v1 %s/%s: max |score - upstream| = %g", es::isa_name(isa), clip.name.c_str(),
                  static_cast<double>(worst));
            std::printf("  v1 %-8s %-20s max diff vs upstream %.2e\n", es::isa_name(isa), clip.name.c_str(),
                        static_cast<double>(worst));
        }
    }
}

void test_v2_reference_parity(const std::vector<Clip> & clips) {
    int checked = 0;
    for (const Clip & clip : clips) {
        if (clip.reference_v2_q15.empty()) {
            continue;
        }
        ++checked;
        for (es::Isa isa : supported_sets()) {
            const std::vector<float> got = stream_scores(clip.pcm, isa, es::Version::V2);
            CHECK(got.size() == clip.reference_v2_q15.size(), "v2 %s/%s: %zu frames vs %zu", es::isa_name(isa),
                  clip.name.c_str(), got.size(), clip.reference_v2_q15.size());
            int32_t max_q15_diff = 0;
            size_t  first_bad    = 0;
            for (size_t i = 0; i < std::min(got.size(), clip.reference_v2_q15.size()); ++i) {
                const int32_t q15 = static_cast<int32_t>(std::lround(got[i] * 32768.0f));
                const int32_t d   = std::abs(q15 - clip.reference_v2_q15[i]);
                if (d > max_q15_diff) {
                    max_q15_diff = d;
                    first_bad    = i;
                }
            }
            CHECK(max_q15_diff == 0, "v2 %s/%s: max Q15 diff = %d (first at frame %zu)", es::isa_name(isa),
                  clip.name.c_str(), max_q15_diff, first_bad);
            std::printf("  v2 %-8s %-20s max Q15 diff vs upstream %d (exact)\n", es::isa_name(isa), clip.name.c_str(),
                        max_q15_diff);
        }
    }
    CHECK(checked > 0, "expected at least one Earshot 2.0.0 Q15 reference fixture");
}

void test_kernel_sets_identical(const std::vector<Clip> & clips, es::Version version) {
    for (const Clip & clip : clips) {
        const std::vector<float> base = stream_scores(clip.pcm, es::Isa::Baseline, version);
        for (es::Isa isa : supported_sets()) {
            const std::vector<float> got = stream_scores(clip.pcm, isa, version);
            CHECK(got.size() == base.size() && std::memcmp(got.data(), base.data(), got.size() * sizeof(float)) == 0,
                  "%s %s differs from baseline on %s", es::version_name(version), es::isa_name(isa), clip.name.c_str());
        }
    }
}

// Several 4096-frame blocks, so the block carry-over and persistent worker
// team / contiguous slices are exercised.
void test_batch_matches_stream(const std::vector<Clip> & clips, es::Version version) {
    std::vector<float> long_pcm;
    while (long_pcm.size() < 3 * 4096 * static_cast<size_t>(es::k_frame_samples) + 1000) {
        for (const Clip & clip : clips) {
            long_pcm.insert(long_pcm.end(), clip.pcm.begin(), clip.pcm.end());
        }
    }
    const int64_t n_frames = static_cast<int64_t>(long_pcm.size()) / es::k_frame_samples;
    for (es::Isa isa : supported_sets()) {
        const std::vector<float> stream = stream_scores(long_pcm, isa, version);
        for (int threads : { 1, 2, 3, 4, 8 }) {
            std::vector<float> batch(static_cast<size_t>(n_frames), -1.0f);
            es::score_frames(long_pcm.data(), static_cast<int64_t>(long_pcm.size()), threads, batch.data(), isa,
                             version);
            CHECK(std::memcmp(batch.data(), stream.data(), batch.size() * sizeof(float)) == 0,
                  "%s %s batch with %d threads differs from streaming", es::version_name(version), es::isa_name(isa),
                  threads);
        }
    }
}

void test_reset_and_silence(const Clip & clip, es::Version version) {
    std::vector<float> silence(static_cast<size_t>(es::k_frame_samples) * 40, 0.0f);
    es::Detector       det(es::Isa::Auto, version);
    CHECK(det.version() == version, "expected version %s, got %s", es::version_name(version),
          es::version_name(det.version()));
    float last = 1.0f;
    for (size_t i = 0; i < silence.size(); i += static_cast<size_t>(es::k_frame_samples)) {
        last = det.predict(silence.data() + i);
    }
    CHECK(last < 0.5f, "%s silence scored %g", es::version_name(version), static_cast<double>(last));

    const std::vector<float> fresh = stream_scores(clip.pcm, es::Isa::Auto, version);
    for (size_t i = 0; i + static_cast<size_t>(es::k_frame_samples) <= clip.pcm.size();
         i += static_cast<size_t>(es::k_frame_samples)) {
        det.predict(clip.pcm.data() + i);
    }
    det.reset();
    std::vector<float> again;
    for (size_t i = 0; i + static_cast<size_t>(es::k_frame_samples) <= clip.pcm.size();
         i += static_cast<size_t>(es::k_frame_samples)) {
        again.push_back(det.predict(clip.pcm.data() + i));
    }
    CHECK(again == fresh, "%s reset does not return the detector to its initial state", es::version_name(version));
}

void run_benchmark(const std::vector<Clip> & clips) {
    // 60 minutes of 16 kHz audio = 225,000 frames (same benchmark size as audio.cpp).
    constexpr int64_t  kFrames = 225000;
    std::vector<float> pcm;
    pcm.reserve(static_cast<size_t>(kFrames * es::k_frame_samples));
    while (static_cast<int64_t>(pcm.size()) < kFrames * es::k_frame_samples) {
        for (const Clip & c : clips) {
            pcm.insert(pcm.end(), c.pcm.begin(), c.pcm.end());
            if (static_cast<int64_t>(pcm.size()) >= kFrames * es::k_frame_samples) {
                break;
            }
        }
    }
    pcm.resize(static_cast<size_t>(kFrames * es::k_frame_samples));
    std::vector<float> out(static_cast<size_t>(kFrames), 0.0f);

    auto best_ms = [](auto && fn, int reps = 3) {
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best            = std::min(best, ms);
        }
        return best;
    };

    std::printf("\nBenchmark: 60 min of 16 kHz audio (%lld frames, best of 3)\n", static_cast<long long>(kFrames));
    std::printf("%-4s %-9s %10s %10s %10s %10s\n", "ver", "isa", "stream_ms", "batch_1t", "batch_4t", "batch_8t");
    for (es::Version ver : { es::Version::V1, es::Version::V2 }) {
        for (es::Isa isa : supported_sets()) {
            const double stream_ms = best_ms([&] {
                es::Detector det(isa, ver);
                for (int64_t f = 0; f < kFrames; ++f) {
                    out[static_cast<size_t>(f)] = det.predict(pcm.data() + f * es::k_frame_samples);
                }
            });
            const double b1        = best_ms(
                [&] { es::score_frames(pcm.data(), static_cast<int64_t>(pcm.size()), 1, out.data(), isa, ver); });
            const double b4 = best_ms(
                [&] { es::score_frames(pcm.data(), static_cast<int64_t>(pcm.size()), 4, out.data(), isa, ver); });
            const double b8 = best_ms(
                [&] { es::score_frames(pcm.data(), static_cast<int64_t>(pcm.size()), 8, out.data(), isa, ver); });
            std::printf("%-4s %-9s %10.2f %10.2f %10.2f %10.2f\n", es::version_name(ver), es::isa_name(isa), stream_ms,
                        b1, b4, b8);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }
    std::vector<Clip> clips(2);
    if (!load_clip("ls-6930-75918-0000", clips[0]) || !load_clip("2086-149220-0033", clips[1])) {
        return EXIT_FAILURE;
    }
    std::printf("earshot kernel sets on this CPU:");
    for (es::Isa isa : supported_sets()) {
        std::printf(" %s", es::isa_name(isa));
    }
    std::printf(" (auto = %s, default version = %s)\n", es::isa_name(es::resolve_isa(es::Isa::Auto)),
                es::version_name(es::resolve_version(es::Version::Auto)));
    test_v2_reference_parity(clips);
    test_v1_reference_parity(clips);
    for (es::Version ver : { es::Version::V2, es::Version::V1 }) {
        test_kernel_sets_identical(clips, ver);
        test_batch_matches_stream(clips, ver);
        test_reset_and_silence(clips[0], ver);
    }
    if (do_bench) {
        run_benchmark(clips);
    }
    if (g_failures == 0) {
        std::printf("earshot_engine_unit: OK\n");
    }
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
