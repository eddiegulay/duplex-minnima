// Per-frame feature extraction: one 320-sample (20 ms) frame in, one Features
// out. Four numbers do all the work in the frame decision, plus F0 for the
// prosody and backchannel layers:
//
//   e_full_db   full-band log energy
//   e_high_db   3-7.5 kHz log energy   (unvoiced onsets: /s/, /f/, stop bursts)
//   zcr         zero-crossing rate     (same target, cheaper, noisier)
//   acf_peak    normalised autocorrelation peak — periodicity. In real noise
//               this is the single strongest classical feature; energy alone
//               collapses well before it does.
//   f0          YIN-lite pitch, 0.0 when the frame is not confidently voiced
//
// One 1024-point spectrum is shared between the band energy and the
// autocorrelation (Wiener-Khinchin), so the transform is paid for once.

#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/fft.h"
#include "vt/sense/biquad.h"

namespace vt {

struct Features {
    double e_full_db = -120.0;
    double e_high_db = -120.0;
    double zcr = 0.0;
    double acf_peak = 0.0;
    double f0 = 0.0;
};

class FeatureExtractor {
public:
    FeatureExtractor(const VadCfg& cfg, int frame_n = FRAME_N, int sr = SR)
        : cfg_(cfg), sr_(sr), n_(frame_n),
          nfft_(next_pow2(size_t(2 * frame_n - 1))) {
        window_.resize(n_);
        for (int i = 0; i < n_; ++i)
            window_[i] = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / (n_ - 1)));
    }

    Features operator()(const double* frame) {
        Features f;

        double e = 0.0;
        for (int i = 0; i < n_; ++i) e += frame[i] * frame[i];
        f.e_full_db = db(e / n_);

        // shared 1024-point spectrum: band energy from the windowed frame
        std::vector<double> w(n_);
        for (int i = 0; i < n_; ++i) w[i] = frame[i] * window_[i];
        auto spec = rfft(w, nfft_);
        size_t i0 = size_t(3000.0 * nfft_ / sr_);
        size_t i1 = std::min(size_t(7500.0 * nfft_ / sr_), spec.size() - 1);
        double hi = 0.0;
        for (size_t i = i0; i <= i1; ++i) hi += std::norm(spec[i]);
        f.e_high_db = db(hi / double(nfft_));

        int crossings = 0;
        for (int i = 1; i < n_; ++i)
            if (std::signbit(frame[i]) != std::signbit(frame[i - 1])) ++crossings;
        f.zcr = double(crossings) / double(n_ - 1);

        acf_and_f0(frame, f);
        return f;
    }

private:
    // Normalised ACF peak + YIN-lite F0 (de Cheveigné & Kawahara 2002: the
    // cumulative-mean-normalised difference function with an absolute
    // threshold, derived from the ACF so the pitch tracker costs one cumsum).
    void acf_and_f0(const double* frame, Features& f) {
        std::vector<double> x(n_);
        double mean = 0.0;
        for (int i = 0; i < n_; ++i) mean += frame[i];
        mean /= n_;
        for (int i = 0; i < n_; ++i) x[i] = frame[i] - mean;

        auto spec = rfft(x, nfft_);
        for (auto& c : spec) c = cd(std::norm(c), 0.0);
        auto acf = irfft(spec, nfft_);          // first n_ lags are valid
        if (acf[0] <= 1e-12) return;

        int lag_min = std::max(int(sr_ / cfg_.f0_max), 2);
        int lag_max = std::min(int(sr_ / cfg_.f0_min), n_ - 1);
        if (lag_max <= lag_min) return;

        double peak = 0.0;
        for (int k = lag_min; k <= lag_max; ++k)
            peak = std::max(peak, acf[k] / acf[0]);
        f.acf_peak = peak;

        // d(tau) = r(0) + power(tau) - 2 r(tau), power(tau) = r(0) - sum x^2
        std::vector<double> d(lag_max + 1), dprime(lag_max + 1, 1.0);
        double cum = 0.0;
        d[0] = 0.0;
        for (int tau = 1; tau <= lag_max; ++tau) {
            cum += x[tau - 1] * x[tau - 1];
            double power = acf[0] - cum;
            d[tau] = std::max(acf[0] + power - 2.0 * acf[tau], 0.0);
        }
        double csum = 0.0;
        for (int tau = 1; tau <= lag_max; ++tau) {
            csum += d[tau];
            dprime[tau] = csum > 1e-12 ? d[tau] * tau / csum : 1.0;
        }

        int tau = -1;
        for (int k = lag_min; k <= lag_max; ++k)
            if (dprime[k] < cfg_.yin_thresh) { tau = k; break; }
        if (tau < 0) {
            tau = lag_min;
            for (int k = lag_min; k <= lag_max; ++k)
                if (dprime[k] < dprime[tau]) tau = k;
        }
        if (dprime[tau] < 0.5) {                // only trust periodic-ish frames
            double t = tau;
            if (tau > 0 && tau < lag_max) {     // parabolic interpolation
                double a = dprime[tau - 1], b = dprime[tau], c = dprime[tau + 1];
                double denom = a - 2.0 * b + c;
                if (std::abs(denom) > 1e-12) t = tau + 0.5 * (a - c) / denom;
            }
            if (t > 0) {
                double f0 = sr_ / t;
                if (f0 >= cfg_.f0_min && f0 <= cfg_.f0_max) f.f0 = f0;
            }
        }
    }

    const VadCfg& cfg_;
    int sr_, n_;
    size_t nfft_;
    std::vector<double> window_;
};

}  // namespace vt
