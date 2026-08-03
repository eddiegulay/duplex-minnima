#include "check.h"

#include <cmath>
#include <vector>

#include "vt/analysis.h"
#include "vt/decide/policy.h"
#include "vt/timeline.h"

using namespace vt;

namespace {

// build a tick stream from a compact script: each entry is (hops, user, system)
Timeline build(const std::vector<std::tuple<int, bool, bool>>& script,
               Floor floor = Floor::IDLE) {
    Timeline tl;
    for (const auto& [hops, u, s] : script)
        for (int i = 0; i < hops; ++i) {
            Tick t;
            t.hop = uint32_t(tl.size());
            t.user.speech = u;
            t.user.p_speech = u ? 1.0f : 0.0f;
            t.sys.playing = s;
            t.sys.emitted = s ? t.hop * HOP_N : 0;
            t.floor = floor;
            t.joint = joint_of(u, s);
            tl.push(t);
        }
    return tl;
}

}  // namespace

TEST_SUITE(timeline, "voice activity timeline (T0)") {
    // the P.59 derivation truth table
    CHECK(joint_of(false, false) == Joint::MutualSilence, "neither -> mutual silence");
    CHECK(joint_of(true, false) == Joint::UserOnly, "user only -> single talk");
    CHECK(joint_of(false, true) == Joint::SystemOnly, "system only -> single talk");
    CHECK(joint_of(true, true) == Joint::DoubleTalk, "both -> double talk");

    // ring keeps the tail, all() keeps everything
    Timeline tl(50);
    for (int i = 0; i < 200; ++i) {
        Tick t;
        t.hop = uint32_t(i);
        tl.push(t);
    }
    CHECK(tl.size() == 200, "all() retains the whole session");
    CHECK(tl.recent().size() == 50, "ring is capped");
    CHECK(tl.recent().front().hop == 150, "ring holds the most recent hops");
}

TEST_SUITE(timeline_invariants, "timeline invariants (T2)") {
    // The bug this exists to catch: the floor says we hold it, but nothing is
    // playing. A hop or two is normal (the audio is queued just after the grab);
    // a sustained run is the _resync_speak_until defect.
    Timeline brief = build({{5, false, false}}, Floor::SYSTEM);
    CHECK(brief.check().empty(), "a few hops of floor-without-audio is not flagged");

    Timeline stuck = build({{300, false, false}}, Floor::SYSTEM);
    auto v = stuck.check();
    bool found = false;
    for (const auto& x : v)
        if (x.kind.find("nothing playing") != std::string::npos) found = true;
    CHECK(found, "sustained floor-without-audio IS flagged");

    // healthy: floor SYSTEM with audio actually flowing
    Timeline ok = build({{300, false, true}}, Floor::SYSTEM);
    CHECK(ok.check().empty(), "floor SYSTEM with playback is clean");
}

TEST_SUITE(timeline_segmentation, "segmentation: gaps vs pauses (T3)") {
    // user speaks, pauses, resumes  -> a PAUSE (same speaker either side)
    // then user stops, system replies -> a GAP (speaker changed)
    Timeline tl = build({
        {100, false, false},   // lead-in silence
        {100, true, false},    // user speaks 1.0 s
        {40, false, false},    // 400 ms silence, user resumes  -> pause
        {100, true, false},    // user again
        {50, false, false},    // 500 ms silence, system replies -> gap
        {150, false, true},    // system speaks 1.5 s
        {100, false, false},   // trailing silence
    });
    TimelineStats st = analyse(tl.all());

    auto gaps = st.durations(SilenceKind::Gap);
    auto pauses = st.durations(SilenceKind::Pause);
    CHECK(pauses.size() == 1, "one within-speaker pause found");
    CHECK(gaps.size() == 1, "one between-speaker gap found");
    CHECK(std::abs(pauses[0] - 0.40) < 0.03, "pause measured at ~400 ms");
    CHECK(std::abs(gaps[0] - 0.50) < 0.03, "gap measured at ~500 ms");
    // An IPU is delimited by 200 ms of silence, so a 400 ms pause separates
    // TWO user IPUs — which is exactly what makes the silence between them a
    // within-speaker pause rather than one continuous unit. (VAD hygiene
    // bridges only up to 180 ms, so it does not swallow it either.)
    CHECK(st.user_ipus.size() == 2, "a 400 ms pause separates two user IPUs");
    CHECK(st.system_ipus.size() == 1, "one system IPU");
    CHECK(st.t_double_talk == 0.0, "no overlap in a clean exchange");

    // occupancy adds up
    double sum = st.t_mutual_silence + st.t_user_only + st.t_system_only +
                 st.t_double_talk;
    CHECK(std::abs(sum - st.total_s) < 1e-6, "occupancy partitions the session");
}

TEST_SUITE(timeline_overlap, "overlap detection (T3)") {
    Timeline tl = build({
        {50, false, false},
        {100, false, true},    // system talking
        {40, true, true},      // user barges in over it -> double talk
        {60, true, false},     // system stops, user continues
        {50, false, false},
    });
    TimelineStats st = analyse(tl.all());
    CHECK(st.overlaps.size() == 1, "one overlap region");
    CHECK(std::abs(st.overlaps[0].dur() - 0.40) < 0.03, "overlap ~400 ms");
    CHECK(st.t_double_talk > 0.3, "double-talk time accounted");
}

TEST_SUITE(timeline_hygiene, "VAD hygiene before segmenting (T3)") {
    // a 50 ms blip must not become an IPU; a 100 ms hole must not split one
    Timeline tl = build({
        {100, false, false},
        {5, true, false},      // 50 ms blip  -> dropped (<90 ms)
        {100, false, false},
        {50, true, false},
        {10, false, false},    // 100 ms hole -> bridged (<180 ms)
        {50, true, false},
        {100, false, false},
    });
    TimelineStats st = analyse(tl.all());
    CHECK(st.user_ipus.size() == 1, "blip dropped, hole bridged: one IPU");
}

TEST_SUITE(timeline_calibration, "cost policy calibration from the timeline (T4)") {
    // Silences drawn with a known within-speaker mean; calibrate must recover
    // it. This is the routine that could not be ported before, for want of a
    // labelled corpus (PLAN.md D2).
    std::vector<std::pair<double, bool>> pairs;
    double want = 0.30;
    for (int i = 0; i < 40; ++i) {
        pairs.emplace_back(want, false);   // pauses: the user resumed
        pairs.emplace_back(0.15, true);    // gaps: the turn really ended
    }
    PolicyCfg fit = CostPolicy::calibrate(pairs);
    CHECK(std::abs(fit.mu_pause_s - want) < 0.02,
          "mu_pause fitted from the pause distribution");
    CHECK(fit.c_deadair_per_s > 0, "a dead-air cost was chosen");

    // budget honoured: at the fitted policy, few pauses should be cut into
    CostPolicy pol(fit);
    double tau_star = pol.grab_latency(0.5);
    int cutins = 0;
    for (const auto& [d, was_end] : pairs)
        if (!was_end && d > tau_star) ++cutins;
    CHECK(cutins == 0, "fitted policy cuts into none of the known pauses");

    // no labelled pauses -> defaults returned untouched
    PolicyCfg none = CostPolicy::calibrate({});
    CHECK(std::abs(none.mu_pause_s - PolicyCfg{}.mu_pause_s) < 1e-9,
          "empty corpus leaves the defaults alone");
}
