#include "check.h"

#include <cmath>
#include <random>
#include <vector>

#include "vt/core/config.h"
#include "vt/sense/frame_vad.h"

using namespace vt;

static void frame_of_sine(std::vector<double>& f, double amp, double hz,
                          double& phase) {
    f.resize(FRAME_N);
    for (int i = 0; i < FRAME_N; ++i) {
        f[i] = amp * std::sin(phase);
        phase += 2.0 * M_PI * hz / SR;
    }
}

static void test_vad_cold_start_and_detection() {
    VadCfg vc;
    FrameVad vad(vc);
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 3e-4);   // ~-70 dB room

    bool prev = false;
    bool speech_in_warmup = false;
    // quiet warmup
    std::vector<double> f(FRAME_N);
    for (int k = 0; k < 40; ++k) {
        for (int i = 0; i < FRAME_N; ++i) f[i] = noise(rng);
        auto d = vad(f.data(), prev);
        prev = d.speech;
        if (k < 32 && d.speech) speech_in_warmup = true;
    }
    CHECK(!speech_in_warmup, "first 320 ms never reads as speech");

    // a voiced tone well above the floor: detected within a few frames
    double phase = 0.0;
    int detected_at = -1;
    for (int k = 0; k < 30; ++k) {
        frame_of_sine(f, 0.05, 150.0, phase);
        for (int i = 0; i < FRAME_N; ++i) f[i] += noise(rng);
        auto d = vad(f.data(), prev);
        prev = d.speech;
        if (d.speech && detected_at < 0) detected_at = k;
    }
    CHECK(detected_at >= 0 && detected_at < 10, "voiced tone detected promptly");
}

static void test_echo_floor_bar() {
    VadCfg vc;
    FrameVad vad(vc);
    std::mt19937 rng(9);
    std::normal_distribution<double> noise(0.0, 3e-4);
    std::vector<double> f(FRAME_N);
    bool prev = false;
    for (int k = 0; k < 40; ++k) {                    // calibrate on the room
        for (int i = 0; i < FRAME_N; ++i) f[i] = noise(rng);
        prev = vad(f.data(), prev).speech;
    }

    vad.set_system_speaking(true);
    vad.echo_floor_db = -30.0;                        // predicted echo level
    vad.echo_guard_db = 18.0;                         // must NOT stack on top

    // The effective bar must be echo_floor + margin = -24 dB, NOT the +7.6 dBFS
    // the stacked version measured out at. A -20 dB voiced signal (a real
    // barge-in on open speakers) must clear it...
    double phase = 0.0;
    bool heard = false;
    for (int k = 0; k < 30; ++k) {
        frame_of_sine(f, 0.1414, 150.0, phase);       // ~-20 dBFS
        auto d = vad(f.data(), prev);
        prev = d.speech;
        if (k == 0)
            CHECK(std::abs(d.noise_floor_db + d.thr_db - (-24.0)) < 0.5,
                  "bar sits at predicted echo + margin (achievable)");
        if (d.speech) heard = true;
    }
    CHECK(heard, "-20 dB voiced barge-in clears the bar");

    // ...while echo-level periodic sound (our own voice at the mic) must not:
    // the periodicity rule is held to the same margin (it fired at 2 dB and
    // was the weak link that let the system hear itself)
    FrameVad vad2(vc);
    prev = false;
    for (int k = 0; k < 40; ++k) {
        for (int i = 0; i < FRAME_N; ++i) f[i] = noise(rng);
        prev = vad2(f.data(), prev).speech;
    }
    vad2.set_system_speaking(true);
    vad2.echo_floor_db = -30.0;
    phase = 0.0;
    bool self_heard = false;
    for (int k = 0; k < 50; ++k) {
        frame_of_sine(f, 0.0316, 150.0, phase);       // ~-33 dBFS: echo level
        auto d = vad2(f.data(), prev);
        prev = d.speech;
        if (d.speech) self_heard = true;
    }
    CHECK(!self_heard, "echo-level periodic sound does not self-trigger");
}

// ---------------------------------------------------------------------------

TEST_SUITE(frame_vad, "frame VAD + barge-in bar (PLAN §4 #10-11)") {
    test_vad_cold_start_and_detection();
    test_echo_floor_bar();
}

