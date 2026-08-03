#include "check.h"

#include <cmath>

#include "vt/sense/noise_floor.h"

using namespace vt;

TEST_SUITE(noise_floor, "noise floor cold start (PLAN §4 #2)") {
    NoiseFloor nf;
    // the measured CoreAudio open sequence: decaying transient, digital
    // silence, then the true room tone at -57 dB
    for (int i = 0; i < 10; ++i)
        nf.update(-37.0 - 6.0 * i, false, true);       // -37 .. -91
    for (int i = 0; i < 6; ++i)
        nf.update(-120.0, false, true);                // exact zeros: dropped
    for (int i = 0; i < 16; ++i)
        nf.update(-57.0, false, true);                 // room tone
    double after = nf.update(-57.0, false, false);
    CHECK(std::abs(after + 57.0) < 5.0,
          "floor lands at the room tone, not the transient");
    CHECK(after > -80.0, "floor is nowhere near the -120 dB latch");

    // the mirror clamp: a floor stuck far too low recovers even though every
    // frame reads as speech (the death the original had no path out of)
    NoiseFloor nf2;
    for (int i = 0; i < 32; ++i) nf2.update(-57.0, false, true);
    // force it low, then feed loud frames flagged as speech
    for (int i = 0; i < 400; ++i) nf2.update(-20.0, true, false);
    double rec = nf2.update(-20.0, true, false);
    CHECK(rec > -57.0 - 26.0, "downward clamp keeps the floor recoverable");
}
