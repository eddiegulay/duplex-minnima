#include "check.h"

#include <cmath>
#include <random>
#include <vector>

#include "vt/echo_diag.h"

using namespace vt;

namespace {

// A synthetic echo path: pure delay, then a short decaying tail.
struct Room {
    int delay_n;
    std::vector<double> tail{1.0, -0.4, 0.25, -0.1, 0.05};

    std::vector<float> apply(const std::vector<float>& far) const {
        std::vector<float> out(far.size(), 0.0f);
        for (size_t i = 0; i < far.size(); ++i)
            for (size_t k = 0; k < tail.size(); ++k) {
                size_t j = i + size_t(delay_n) + k * 8;
                if (j < out.size()) out[j] += float(tail[k] * far[i]);
            }
        return out;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// B0. The diagnostic exists to answer one question the adaptive filter cannot:
// is the filter underperforming, or is the echo simply not linearly
// predictable? A wrong answer here sends you tuning a filter that is already
// optimal -- which is exactly what the measurement stopped us doing.
// ---------------------------------------------------------------------------
TEST_SUITE(echo_diag_ceiling, "batch-optimal Wiener ceiling (B0)") {
    std::mt19937 rng(7);
    std::normal_distribution<double> n01(0.0, 0.25);
    const size_t N = 3 * SR;
    std::vector<float> far(N);
    for (size_t i = 0; i < N; ++i) far[i] = float(n01(rng));

    Room room{int(0.050 * SR)};             // 50 ms
    std::vector<float> near = room.apply(far);

    // A perfectly linear path with enough taps: the ceiling must be high.
    WienerCeiling wide = batch_optimal_erle(near.data(), far.data(), N,
                                            100 * SR / 1000);
    vt::test::note("linear path, 100 ms of taps: %.1f dB (peak at %.1f ms)",
                   wide.erle_db, wide.peak_tap_ms);
    CHECK(wide.erle_db > 30.0, "a linear echo path is cancellable, and says so");
    CHECK(std::abs(wide.peak_tap_ms - 50.0) < 2.0,
          "the impulse peak lands at the true delay");

    // Too few taps to reach the echo at all: near zero, which is the signature
    // that sent us looking at filter length in the first place.
    WienerCeiling narrow = batch_optimal_erle(near.data(), far.data(), N,
                                              20 * SR / 1000);
    vt::test::note("same path, 20 ms of taps: %.1f dB", narrow.erle_db);
    CHECK(narrow.erle_db < 3.0, "a filter that cannot reach the echo says so");

    // Now the case that actually matters: add something the reference cannot
    // explain -- speaker nonlinearity, in effect. The ceiling must fall even
    // with unlimited taps, because no linear filter can remove it. This is the
    // measurement that says "stop improving the adaptive filter".
    std::normal_distribution<double> nl(0.0, 0.20);
    std::vector<float> messy = near;
    for (size_t i = 0; i < N; ++i) messy[i] += float(nl(rng));
    WienerCeiling capped = batch_optimal_erle(messy.data(), far.data(), N,
                                              100 * SR / 1000);
    vt::test::note("path with an uncancellable component: %.1f dB", capped.erle_db);
    CHECK(capped.erle_db < 10.0,
          "an echo the reference cannot explain caps the ceiling, taps or not");
    CHECK(capped.erle_db > 1.0, "...but the linear part is still removed");
}

// ---------------------------------------------------------------------------
// Note 03 §2.1: below 10 dB ERLE, check the delay estimate FIRST. So the
// delay estimate had better be trustworthy.
// ---------------------------------------------------------------------------
TEST_SUITE(echo_diag_delay, "GCC-PHAT delay estimate (B0)") {
    std::mt19937 rng(3);
    std::normal_distribution<double> n01(0.0, 0.25);
    const size_t N = 2 * SR;
    std::vector<float> far(N);
    for (size_t i = 0; i < N; ++i) far[i] = float(n01(rng));

    for (double ms : {12.5, 50.0, 75.4, 120.0}) {
        Room room{int(ms * SR / 1000.0)};
        std::vector<float> near = room.apply(far);
        // a little independent noise, as a real microphone has
        for (size_t i = 0; i < N; ++i) near[i] += float(n01(rng) * 0.05);
        DelayEstimate d = gcc_phat(near.data(), far.data(), N);
        CHECK(std::abs(d.ms - ms) < 1.0, "delay recovered within 1 ms");
        CHECK(d.sharpness > 10.0, "and the peak is sharp enough to trust");
    }

    // Uncorrelated inputs must NOT produce a confident answer. Reporting a
    // sharp delay for two unrelated signals is how you end up compensating a
    // delay that does not exist.
    std::vector<float> other(N);
    for (size_t i = 0; i < N; ++i) other[i] = float(n01(rng));
    DelayEstimate junk = gcc_phat(other.data(), far.data(), N);
    vt::test::note("uncorrelated inputs: sharpness %.1f sigma", junk.sharpness);
    CHECK(junk.sharpness < 10.0, "no confident delay between unrelated signals");
}

// ---------------------------------------------------------------------------
// The Toeplitz solver underneath, checked against a case with a known answer.
// ---------------------------------------------------------------------------
TEST_SUITE(echo_diag_toeplitz, "Levinson-Durbin solver (B0)") {
    // T = toeplitz([4,1,0]) ; b chosen so that h = [1,2,3]
    std::vector<double> r{4, 1, 0};
    std::vector<double> h_true{1, 2, 3};
    std::vector<double> b(3, 0.0);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 3; ++j) {
            size_t d = i > j ? i - j : j - i;
            b[i] += r[d] * h_true[j];
        }
    auto h = solve_toeplitz_sym(r, b);
    double err = 0;
    for (size_t i = 0; i < 3; ++i) err = std::max(err, std::abs(h[i] - h_true[i]));
    CHECK(err < 1e-9, "solves a Toeplitz system exactly");
}
