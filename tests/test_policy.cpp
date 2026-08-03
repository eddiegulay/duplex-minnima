#include "check.h"

#include <cmath>

#include "vt/decide/policy.h"

using namespace vt;

TEST_SUITE(policy, "cost policy (note 04 §2.1 table)") {
    PolicyCfg pc;
    CostPolicy pol(pc);

    double lo = pol.grab_latency(pol.prior(0));    // 0 cues: hold
    double hi = pol.grab_latency(pol.prior(6));    // 6 cues: yield
    CHECK(std::abs(lo - 1.16) < 0.05, "0 cues grabs at ~1160 ms");
    CHECK(std::abs(hi - 0.21) < 0.03, "6 cues grabs at ~210 ms (human modal gap)");

    // hesitation-proof by construction: a 400 ms pause with hold prosody does
    // NOT grab, while yield prosody at 250 ms does — no single threshold can
    // express both (Heldner & Edlund: pauses are LONGER than gaps)
    CHECK(!pol.should_grab(pol.prior(0), 0.40), "hold prosody survives 400 ms pause");
    CHECK(pol.should_grab(pol.prior(6), 0.25), "yield prosody grabs at 250 ms");
}
