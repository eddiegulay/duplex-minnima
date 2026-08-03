#include "check.h"

#include <cmath>
#include <vector>

#include "vt/core/fft.h"

using namespace vt;

TEST_SUITE(fft, "fft") {
    // impulse -> flat spectrum -> impulse
    std::vector<double> x(256, 0.0);
    x[3] = 1.0;
    auto X = rfft(x, 256);
    auto y = irfft(X, 256);
    double err = 0;
    for (size_t i = 0; i < 256; ++i) err = std::max(err, std::abs(y[i] - x[i]));
    CHECK(err < 1e-12, "impulse round-trips");

    // sine at bin 8 of 512: energy lands in exactly that bin
    std::vector<double> s(512);
    for (int i = 0; i < 512; ++i) s[i] = std::sin(2.0 * M_PI * 8.0 * i / 512.0);
    auto S = rfft(s, 512);
    size_t kmax = 0;
    for (size_t k = 1; k < S.size(); ++k)
        if (std::abs(S[k]) > std::abs(S[kmax])) kmax = k;
    CHECK(kmax == 8, "sine lands in its bin");
}
