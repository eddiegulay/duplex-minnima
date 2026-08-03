#include "check.h"

#include <cmath>
#include <random>
#include <vector>

#include "vt/core/config.h"
#include "vt/engine.h"

using namespace vt;

static std::vector<float> synth_session() {
    // deterministic "conversation": noise floor, an utterance with a mid pause,
    // then silence for the policy to end the turn in
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 3e-4);
    std::vector<float> out;
    auto silence = [&](double s) {
        for (int i = 0; i < int(s * SR); ++i) out.push_back(float(noise(rng)));
    };
    double phase = 0.0;
    auto voiced = [&](double s, double amp) {
        int n = int(s * SR);
        for (int i = 0; i < n; ++i) {
            double env = 0.7 + 0.3 * std::sin(2.0 * M_PI * 3.0 * i / SR);
            double v = amp * env *
                       (0.6 * std::sin(phase) + 0.3 * std::sin(2 * phase) +
                        0.1 * std::sin(3 * phase));
            phase += 2.0 * M_PI * 150.0 / SR;
            out.push_back(float(v + noise(rng)));
        }
    };
    silence(1.0);
    voiced(1.2, 0.05);
    silence(0.35);          // a hesitation-length pause
    voiced(0.8, 0.05);
    silence(2.5);           // long enough for any prior to grab
    return out;
}

TEST_SUITE(engine, "engine chunk-size invariance (PLAN §4 #3)") {
    auto wav = synth_session();

    auto run = [&](size_t chunk) {
        Cfg cfg;
        TurnEngine eng(cfg, [] { return std::optional<double>(1.0); },
                       [](double) {});
        std::vector<Event> log;
        for (size_t p = 0; p < wav.size(); p += chunk) {
            size_t n = std::min(chunk, wav.size() - p);
            auto evs = eng.push(wav.data() + p, n);
            log.insert(log.end(), evs.begin(), evs.end());
        }
        return log;
    };

    auto a = run(160);       // live block size
    auto b = run(4096);      // replay block size
    bool same = a.size() == b.size();
    if (same)
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].kind != b[i].kind || std::abs(a[i].t - b[i].t) > 1e-9)
                same = false;
    CHECK(!a.empty(), "the synthetic session produces events");
    CHECK(same, "event log identical at 160- and 4096-sample pushes");

    bool grabbed = false, hesit = false;
    for (const auto& e : a) {
        if (e.kind == "floor_grab") grabbed = true;
        if (e.kind == "avoided_cutin") hesit = true;
    }
    CHECK(hesit, "the 350 ms mid-sentence pause was waited through");
    CHECK(grabbed, "the turn was eventually grabbed");
}

// ---------------------------------------------------------------------------
