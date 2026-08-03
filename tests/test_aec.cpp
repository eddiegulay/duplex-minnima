#include "check.h"

#include <cmath>
#include <random>
#include <vector>

#include "vt/sense/aec.h"

using namespace vt;

TEST_SUITE(aec, "MDF AEC (PLAN §4 #4-8, deviations D1, D6-D8)") {
    // White-noise far end, like the reference test ("white = fast"); real-
    // speech convergence was verified by measurement against the recorded
    // Python sessions (tail ERLE 11.9 dB at the default step — the ceiling
    // the reference build measured batch-optimal at 11-15 dB).
    AecCfg ac;
    Aec aec(ac);

    std::mt19937 rng(23);
    std::normal_distribution<double> n01(0.0, 1.0);
    const int total = 5 * SR;
    std::vector<float> far(total), near(total);
    for (int i = 0; i < total; ++i) far[i] = float(0.1 * n01(rng));
    // echo path: 5 ms delay, a few decaying reflections (within the tap span)
    const int d0 = 80;
    for (int i = 0; i < total; ++i) {
        double e = 0.0;
        if (i >= d0) e += 0.50 * far[i - d0];
        if (i >= d0 + 37) e += 0.20 * far[i - d0 - 37];
        if (i >= d0 + 150) e += 0.10 * far[i - d0 - 150];
        near[i] = float(e);
    }

    double en = 0, er = 0;
    const int tail = total - SR;
    for (int p = 0; p + HOP_N <= total; p += HOP_N) {
        auto res = aec.process(near.data() + p, far.data() + p, HOP_N);
        if (p >= tail)
            for (size_t i = 0; i < res.size(); ++i) {
                en += double(near[p + i]) * near[p + i];
                er += double(res[i]) * res[i];
            }
    }
    double erle = 10.0 * std::log10(en / std::max(er, 1e-12));
    ::vt::test::note("tail-1s erle after 5 s: %.1f dB", erle);
    CHECK(erle > 12.0, "converges past 12 dB on white-noise echo");
    CHECK(aec.converged(), "converged latch set");
    CHECK(aec.coupling_db() < 0.0, "coupling estimate is negative (echo quieter)");

    // double-talk: a loud near burst freezes adaptation (the Geigel test:
    // mic level above coupling + margin cannot be echo)
    bool froze = false;
    std::vector<float> burst(HOP_N);
    for (int p = 0; p + HOP_N <= SR / 2; p += HOP_N) {
        for (int i = 0; i < HOP_N; ++i)
            burst[i] = near[p + i] + float(0.3 * n01(rng));
        aec.process(burst.data(), far.data() + p, HOP_N);
        if (!aec.adapting()) froze = true;
    }
    CHECK(froze, "near-end burst freezes adaptation (double-talk hold)");

    // delay estimation: a chirp cross-correlates to the right lag with high
    // confidence, and uncorrelated noise reports LOW confidence, not a
    // confident wrong answer
    auto c = chirp(0.4);
    std::vector<float> rec(c.size() + 1600, 0.0f);
    for (size_t i = 0; i < c.size(); ++i) rec[i + 800] = 0.4f * c[i];  // 50 ms
    auto [ms, conf] = estimate_delay(c, rec);
    CHECK(std::abs(ms - 50.0) < 2.0, "chirp delay measured at 50 ms");
    CHECK(conf > 0.5, "chirp delay confidence is high");

    std::vector<float> junk(8000);
    std::mt19937 rng2(5);
    for (auto& v : junk) v = float(0.01 * n01(rng2));
    auto [ms2, conf2] = estimate_delay(c, junk);
    (void)ms2;
    CHECK(conf2 < 0.3, "uncorrelated noise reports low confidence");
}

// ---------------------------------------------------------------------------
