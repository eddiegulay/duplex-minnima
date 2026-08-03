#include "check.h"

#include <vector>

#include "vt/core/config.h"
#include "vt/sense/segmenter.h"

using namespace vt;

TEST_SUITE(segmenter, "segmenter (PLAN §4 #1)") {
    VadCfg vc;
    Segmenter seg(vc);
    double t = 0.0;
    bool discarded = false, ipu_ended = false;

    auto run = [&](bool speech, int hops) {
        for (int i = 0; i < hops; ++i) {
            t += HOP_S;
            for (const auto& e : seg.step(t, speech)) {
                if (e.kind == SegEvent::Discarded) discarded = true;
                if (e.kind == SegEvent::IpuEnd) ipu_ended = true;
            }
        }
    };

    // a click: 4 hops (40 ms) of "speech" — with the pre-roll bug this
    // measures as 300+40 ms and survives the 150 ms minimum
    run(false, 50);
    run(true, 4);
    run(false, 40);
    CHECK(discarded && !ipu_ended, "40 ms click discarded by min-utterance");

    // a real utterance ends normally, and a resume during PENDING is a
    // hesitation continuing the same turn
    discarded = ipu_ended = false;
    run(true, 60);                    // 600 ms speech
    run(false, 40);                   // 400 ms silence -> hangover -> pending
    CHECK(ipu_ended && !discarded, "600 ms utterance produces ipu_end");
    int turn_before = seg.turn_index;
    bool hesitated = false;
    t += HOP_S;
    for (const auto& e : seg.step(t, true))
        if (e.kind == SegEvent::Hesitation) hesitated = true;
    CHECK(hesitated && seg.turn_index == turn_before,
          "resume during PENDING is a hesitation, same turn");
}

// ---------------------------------------------------------------------------
