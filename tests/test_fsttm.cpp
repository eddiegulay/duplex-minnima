#include "check.h"

#include <vector>

#include "vt/core/config.h"
#include "vt/decide/fsttm.h"

using namespace vt;

TEST_SUITE(fsttm, "FSTTM barge-in ladder (note 04 §2.3)") {
    PolicyCfg pc;
    CostPolicy pol(pc);
    int stops = 0;
    Fsttm f(pol, [] { return std::optional<double>(10.0); },
            [&](double) { ++stops; });
    std::vector<Event> out;
    double t = 1.0;

    f.on_event({"speech_start", t, {{"turn", 1}}}, t, out);
    t = 2.0;
    f.on_event({"ipu_end", t, {{"cues", 6}}}, t, out);
    while (f.state == Floor::FREE_U && t < 5.0) {
        t += HOP_S;
        f.tick(t, false, out);
    }
    bool grabbed = false;
    for (auto& e : out) if (e.kind == "floor_grab") grabbed = true;
    CHECK(grabbed && f.state == Floor::SYSTEM, "yield prosody -> floor grabbed");

    // burst that dies at 300 ms: backchannel, floor kept
    out.clear();
    f.on_event({"barge_in", t, {{"onset_t", t - 0.2}}}, t, out);
    CHECK(f.state == Floor::BOTH_S, "barge_in -> BOTH_S");
    t += 0.10;                                     // 300 ms after onset
    f.tick(t, false, out);                         // burst died
    bool bch = false;
    for (auto& e : out) if (e.kind == "backchannel_heard") bch = true;
    CHECK(bch && f.state == Floor::SYSTEM && stops == 0,
          "short burst -> backchannel_heard, floor kept");

    // sustained overlap: interruption with the truncation payload. The bar is
    // no longer a constant -- it is where the cost curves cross, so the burst
    // has to carry the evidence that sets the prior.
    out.clear();
    double onset = t;
    f.on_event({"barge_in", t, {{"onset_t", onset}, {"evidence_db", 12.0}}}, t,
               out);
    for (int i = 0; i < 100 && f.state == Floor::BOTH_S; ++i) {
        t += HOP_S;
        f.evidence_db = 12.0;
        f.tick(t, true, out);
    }
    bool inter = false;
    double spoken = -1, waited = -1;
    for (auto& e : out)
        if (e.kind == "interruption") {
            inter = true;
            spoken = e.get("spoken_ms");
            waited = e.get("waited_ms");
        }
    CHECK(inter && stops == 1 && f.state == Floor::USER,
          "sustained overlap -> interruption, floor released");
    CHECK(spoken > 0, "interruption carries spoken_ms for truncation");
    CHECK(waited >= 400 && waited < 480,
          "confident detection releases at the backchannel-derived ~450ms");
}

// The constant that used to be `interrupt_ms = 450` is now one point on a
// curve. This pins the curve: the release time must fall as the evidence
// strengthens, and must pass through the published constant at a neutral
// prior. Losing that monotonicity would mean the costs are miswired.
TEST_SUITE(fsttm_stop_policy, "release time follows the evidence (B6)") {
    PolicyCfg pc;
    CostPolicy pol(pc);

    double weak = pol.stop_latency(pol.interrupt_prior(0.0));
    double mid = pol.stop_latency(pol.interrupt_prior(7.5));
    double strong = pol.stop_latency(pol.interrupt_prior(12.0));
    vt::test::note("release: weak %.2fs  mid %.2fs  strong %.2fs", weak, mid,
                   strong);

    CHECK(strong < mid && mid < weak, "more evidence -> faster release");
    CHECK(strong >= pc.min_stop_s,
          "never releases inside the backchannel duration range");
    CHECK(weak < 1.2, "even with no evidence at all it does eventually release");

    // The old constant recovered: at a neutral prior the crossing is ~0.43 s.
    double neutral = pol.stop_latency(0.5);
    CHECK(neutral > 0.38 && neutral < 0.48,
          "neutral prior reproduces the published 450ms bar");

    // ...and confidence buys you that and no more. Evidence says "someone IS
    // speaking", never "they mean to take the floor", so it can only ever
    // remove a penalty, not earn a bonus. Letting it earn one released at
    // 170 ms and cut the agent off on loud backchannels.
    CHECK(strong >= neutral - 0.02,
          "certainty never releases faster than the neutral prior does");

    // and the mechanism is the same one the grab decision uses
    CHECK(pol.p_star_stop(0.1) > pol.p_star_stop(1.0),
          "the bar for stopping falls as talk-over time accrues");
    CHECK(pol.p_interrupt(0.5, 1.0) > pol.p_interrupt(0.5, 0.1),
          "a burst that survives is more likely to be an interruption");
}

// ---------------------------------------------------------------------------
