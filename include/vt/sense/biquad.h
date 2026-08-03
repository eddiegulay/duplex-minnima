// The mandatory 80 Hz high-pass — the first stage of SENSE.
//
// This filter is not optional. DC offset and room rumble wreck the
// zero-crossing rate: a signal riding a DC pedestal crosses zero rarely
// regardless of its content, so the unvoiced-onset rule (which is a ZCR test)
// goes blind. Every classical VAD spec puts a high-pass in front for this
// reason.
//
// State carries across blocks. Filtering each block independently produces a
// click at every boundary and a discontinuity in the energy trace that the
// noise floor is tracking.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "vt/core/config.h"

namespace vt {

inline double db(double x) { return 10.0 * std::log10(std::max(x, 1e-12)); }

class Biquad {
public:
    // 2nd-order Butterworth high-pass, RBJ cookbook coefficients.
    static Biquad highpass(double fc, double sr = SR, double q = 0.7071) {
        double w0 = 2.0 * M_PI * fc / sr;
        double a = std::sin(w0) / (2.0 * q);
        double c = std::cos(w0);
        double a0 = 1.0 + a;
        Biquad f;
        f.b0 = (1.0 + c) / 2.0 / a0;
        f.b1 = -(1.0 + c) / a0;
        f.b2 = (1.0 + c) / 2.0 / a0;
        f.a1 = -2.0 * c / a0;
        f.a2 = (1.0 - a) / a0;
        return f;
    }

    // Direct-form-II transposed; state (z1, z2) persists across calls.
    void process(const float* x, double* y, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            double xn = double(x[i]);
            double yn = b0 * xn + z1;
            z1 = b1 * xn - a1 * yn + z2;
            z2 = b2 * xn - a2 * yn;
            y[i] = yn;
        }
    }

    void reset() { z1 = z2 = 0.0; }

private:
    double b0 = 0, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    double z1 = 0, z2 = 0;
};

}  // namespace vt
