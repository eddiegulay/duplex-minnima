#include "check.h"

#include <cmath>
#include <random>
#include <vector>

#include "vt/core/config.h"
#include "vt/engine.h"
#include "vt/io/device.h"
#include "vt/sense/bargein.h"
#include "vt/sense/echo_bands.h"

using namespace vt;

namespace {

// A tone at `hz` with amplitude `amp`, appended in HOP_N blocks.
struct Tone {
    double hz, amp, phase = 0.0;
    double step() {
        double v = amp * std::sin(phase);
        phase += 2.0 * M_PI * hz / SR;
        return v;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// B3: the central claim. Broadband, the near end is buried; in a band where the
// echo cancels, it is not. If this fails, the whole plan rests on nothing.
// ---------------------------------------------------------------------------
TEST_SUITE(echo_bands, "band-selective barge-in evidence (B3)") {
    AecCfg cfg;
    cfg.res_enabled = false;          // suppression tested separately
    EchoBands eb(cfg);

    // Our own output: equal power at 150 Hz (a band the measurement says barely
    // cancels) and 1000 Hz (a band it cancels well).
    // The residual reproduces that asymmetry: all of the 150 Hz survives, only
    // a tenth of the amplitude at 1000 Hz does.
    double out[HOP_N];
    auto feed = [&](bool with_user, int hops) {
        Tone y_lo{150.0, 1.0}, y_hi{1000.0, 1.0};
        Tone e_lo{150.0, 1.0}, e_hi{1000.0, 0.1};
        Tone user{1100.0, 0.3};
        double y[HOP_N], e[HOP_N];
        for (int h = 0; h < hops; ++h) {
            for (int i = 0; i < HOP_N; ++i) {
                y[i] = y_lo.step() + y_hi.step();
                e[i] = e_lo.step() + e_hi.step();
                if (with_user) e[i] += user.step();
            }
            eb.push(e, y, true, out);   // residual first, then the echo estimate
        }
    };

    feed(false, 120);                 // learn the room
    CHECK(eb.ready(), "baseline learned after ~1.2 s of our own speech");

    double lo_erle = eb.achievable_erle_db(0);      // 80-300 Hz
    double hi_erle = eb.achievable_erle_db(2);      // 800-1500 Hz
    vt::test::note("learned cancellability: 80-300Hz %.1f dB   800-1500Hz %.1f dB",
                   lo_erle, hi_erle);
    CHECK(lo_erle < 3.0, "band that does not cancel is learned as such");
    CHECK(hi_erle > 15.0, "band that cancels well is learned as such");
    CHECK(eb.weight(2) > eb.weight(0),
          "the cancellable band gets the vote, and the other one does not");

    double quiet = eb.evidence_db();
    CHECK(std::abs(quiet) < 1.5, "our own echo alone scores ~0 dB of evidence");

    // Now the near end. Its power is 0.045 against a total residual of 0.505 --
    // 10.5 dB BELOW the echo we failed to cancel, which is the situation
    // measured on real hardware and the one no level test survives. But it
    // lands at 1100 Hz, inside the band that cancels.
    feed(true, 40);
    double loud = eb.evidence_db();
    vt::test::note("near end 10.5 dB BELOW the total residual -> evidence %.1f dB",
                   loud);
    CHECK(loud > 6.0, "a near end below the residual is still detected");
    CHECK(eb.excess_db(2) > eb.excess_db(0),
          "detected in the band it landed in, not smeared across the spectrum");

    // The comparison that matters: broadband, the same signal raises total
    // power by a fraction of a dB. That is what the old bar was looking at.
    double broadband_excess_db = 10.0 * std::log10((0.505 + 0.045) / 0.505);
    vt::test::note("the same event, measured broadband: %.2f dB",
                   broadband_excess_db);
    CHECK(broadband_excess_db < 1.0 && loud > 6.0,
          "band selection is what makes it visible at all");
}

// ---------------------------------------------------------------------------
// B5: the suppressor must remove the echo it predicted and leave the excess.
// A suppressor that also removed the near end would be self-defeating -- it
// runs on the same prediction the detector scores against precisely so it
// cannot.
// ---------------------------------------------------------------------------
TEST_SUITE(res, "residual echo suppressor (B5)") {
    auto run = [](bool enabled, bool with_user) {
        AecCfg cfg;
        cfg.res_enabled = enabled;
        EchoBands eb(cfg);
        Tone y_hi{1000.0, 1.0}, e_hi{1000.0, 0.1}, user{1100.0, 0.3};
        double y[HOP_N], e[HOP_N], out[HOP_N];
        double pow_out = 0.0;
        int counted = 0;
        // The agent speaks alone for 1.3 s, then (maybe) the user starts. That
        // ordering is not incidental: the baseline is learned from echo-only
        // audio, which is what the real path gives it too.
        for (int h = 0; h < 160; ++h) {
            bool user_now = with_user && h >= 130;
            for (int i = 0; i < HOP_N; ++i) {
                y[i] = y_hi.step();
                e[i] = e_hi.step() + (user_now ? user.step() : 0.0);
            }
            eb.push(e, y, true, out);   // residual first, then the echo estimate
            if (h >= 140) {                     // measure once settled
                for (int i = 0; i < HOP_N; ++i) pow_out += out[i] * out[i];
                counted += HOP_N;
            }
        }
        return 10.0 * std::log10(std::max(pow_out / counted, 1e-30));
    };

    double echo_off = run(false, false);
    double echo_on = run(true, false);
    double user_off = run(false, true);
    double user_on = run(true, true);
    vt::test::note("echo-only %.1f -> %.1f dB (%.1f dB suppressed); "
                   "with near end %.1f -> %.1f dB (%.1f dB lost)",
                   echo_off, echo_on, echo_off - echo_on, user_off, user_on,
                   user_off - user_on);

    CHECK(echo_off - echo_on > 6.0, "predicted residual echo is suppressed");
    CHECK(user_off - user_on < echo_off - echo_on,
          "the near end is suppressed LESS than the echo -- the point of it");
}

// ---------------------------------------------------------------------------
// B4: fusing two estimators by measured reliability, including the case where
// the room tells us nothing and the honest answer is to say so.
// ---------------------------------------------------------------------------
TEST_SUITE(bargein_fuse, "evidence fusion (B4)") {
    BargeInFuser f;

    auto both = f.fuse(10.0, 20.0, 6.0, 0.95);
    CHECK(both.usable, "a room with cancellation and a converged filter is usable");
    CHECK(both.db > 6.0 && both.db < 10.0, "the fused estimate lies between them");

    // A room where nothing cancels and the filter explains nothing: no basis
    // for an opinion. Reporting zero evidence is right; inventing one is not.
    auto dead = f.fuse(12.0, 0.0, 12.0, 0.0);
    CHECK(!dead.usable && dead.db == 0.0,
          "no cancellation anywhere -> no evidence, not a confident guess");

    // Weighting follows the measurement, not a constant.
    auto band_only = f.fuse(10.0, 20.0, 0.0, 0.0);
    auto ncc_only = f.fuse(0.0, 0.0, 10.0, 1.0);
    CHECK(std::abs(band_only.db - 10.0) < 1e-6,
          "when only the band estimate is reliable, it decides");
    CHECK(std::abs(ncc_only.db - 10.0) < 1e-6,
          "when only the correlation estimate is reliable, it decides");
}

// ---------------------------------------------------------------------------
// B1: the counter is a burst length. It used to be a cumulative count of
// speech hops since the utterance began, which is a different thing that
// happens to agree with it exactly when there are no dropouts.
// ---------------------------------------------------------------------------
TEST_SUITE(bargein_burst, "barge-in counter is a burst length (B1)") {
    // Drive the sensor with the evidence path forced on, so this tests the
    // accumulate/decay rule rather than the acoustics.
    auto run = [](const std::vector<bool>& speech_hops) {
        Cfg cfg;
        Sensor s(cfg);
        s.set_system_speaking(true);
        s.vad.bargein_usable = true;
        s.vad.bargein_bar_db = 3.0;
        std::vector<float> block(HOP_N, 0.0f);
        std::vector<Event> got;
        for (bool sp : speech_hops) {
            // way above / way below the evidence bar
            s.vad.bargein_evidence_db = sp ? 30.0 : -30.0;
            s.frames(block.data(), block.size(),
                     [&](double, std::vector<Event>& evs) {
                         for (auto& e : evs) got.push_back(e);
                     });
        }
        int confirms = 0;
        for (auto& e : got) if (e.kind == "barge_in") ++confirms;
        return confirms;
    };

    // 20 isolated single-hop blips spread over 3 s: 200 ms of speech in total,
    // and no burst anywhere. Under the old rule this confirmed a barge-in.
    std::vector<bool> scattered(300, false);
    for (int i = 0; i < 20; ++i) scattered[i * 15] = true;
    CHECK(run(scattered) == 0, "scattered blips never confirm a burst");

    // One contiguous burst, comfortably past the 200 ms bar.
    std::vector<bool> burst(300, false);
    for (int i = 50; i < 130; ++i) burst[i] = true;
    CHECK(run(burst) >= 1, "a real 800 ms burst does confirm");

    // A burst with a single dropped hop in the middle still confirms: the
    // counter decays rather than resetting, so one bad frame costs 20 ms of
    // latency instead of the whole detection.
    std::vector<bool> dropout(300, false);
    for (int i = 50; i < 130; ++i) dropout[i] = true;
    dropout[70] = false;
    CHECK(run(dropout) >= 1, "one dropped hop does not restart the burst");
}

// ---------------------------------------------------------------------------
// B2: the duck. Reversible by construction, ramped, and -- the detail that is
// easy to get wrong and expensive to debug -- applied where the AEC reference
// picks it up.
// ---------------------------------------------------------------------------
TEST_SUITE(duck, "duck, don't stop (B2)") {
    PlaybackBuffer pb;
    pb.set(std::vector<float>(SR, 1.0f));          // 1 s of DC, easy to measure

    double buf[HOP_N];
    float out[HOP_N];
    auto pull_rms = [&](int hops) {
        double p = 0;
        int n = 0;
        for (int h = 0; h < hops; ++h) {
            pb.pull(out, HOP_N);
            for (int i = 0; i < HOP_N; ++i) { p += out[i] * out[i]; ++n; }
        }
        (void)buf;
        return std::sqrt(p / n);
    };

    CHECK(std::abs(pull_rms(5) - 1.0) < 1e-6, "un-ducked playback is untouched");

    pb.set_duck(0.25, 0.020);                       // -12 dB over 20 ms
    pull_rms(5);                                    // let the ramp complete
    double ducked = pull_rms(5);
    CHECK(std::abs(20 * std::log10(ducked) + 12.0) < 0.5,
          "ducks by the requested 12 dB");

    // ...and comes back. A false positive costs a dip, not an utterance.
    pb.set_duck(1.0, 0.020);
    pull_rms(5);
    CHECK(std::abs(pull_rms(5) - 1.0) < 1e-3, "restores to full volume");

    // The ramp is a ramp: a step would click, and a click is broadband energy
    // straight into the detector the duck exists to help.
    PlaybackBuffer p2;
    p2.set(std::vector<float>(SR, 1.0f));
    p2.set_duck(0.25, 0.020);
    p2.pull(out, HOP_N);
    double biggest = 0;
    for (int i = 1; i < HOP_N; ++i)
        biggest = std::max(biggest, std::abs(double(out[i] - out[i - 1])));
    CHECK(biggest < 0.05, "gain moves smoothly, no step discontinuity");

    // A new utterance starts un-ducked, so a duck can never leak across turns.
    p2.set(std::vector<float>(SR, 1.0f));
    p2.pull(out, HOP_N);
    CHECK(std::abs(out[0] - 1.0f) < 1e-6, "a new utterance starts at full gain");
}

// ---------------------------------------------------------------------------
// B2 continued: the ladder, at the FSTTM level.
// ---------------------------------------------------------------------------
TEST_SUITE(duck_ladder, "the three-rung ladder (B2)") {
    PolicyCfg pc;
    CostPolicy pol(pc);
    std::vector<double> gains;
    int stops = 0;
    Fsttm f(pol, [] { return std::optional<double>(10.0); },
            [&](double) { ++stops; }, [&](double g) { gains.push_back(g); });
    f.set_duck_depth(0.25);

    std::vector<Event> out;
    double t = 1.0;
    f.on_event({"speech_start", t, {{"turn", 1}}}, t, out);
    t = 2.0;
    f.on_event({"ipu_end", t, {{"cues", 6}}}, t, out);
    while (f.state == Floor::FREE_U && t < 5.0) { t += HOP_S; f.tick(t, false, out); }
    CHECK(f.state == Floor::SYSTEM, "floor taken");

    // rung one: suspicion ducks, and does not take the floor from us
    out.clear();
    f.on_event({"barge_suspect", t, {{"evidence_db", 8.0}}}, t, out);
    CHECK(gains.size() == 1 && gains[0] == 0.25,
          "suspicion attenuates the output");
    CHECK(f.state == Floor::SYSTEM && stops == 0,
          "...and nothing else: the floor is still ours, still speaking");

    // Strom & Seneff's 1000 ms: unconfirmed suspicion restores the volume.
    for (int i = 0; i < 120; ++i) { t += HOP_S; f.tick(t, false, out); }
    bool restored = false;
    for (auto& e : out)
        if (e.kind == "unduck" && e.text == "timeout") restored = true;
    CHECK(restored && gains.back() == 1.0,
          "an unconfirmed suspicion restores the volume after 1 s");
    CHECK(stops == 0, "a false alarm costs a dip, never an utterance");
}
