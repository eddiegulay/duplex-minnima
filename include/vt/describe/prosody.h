// Prosodic turn-yielding cues (Gravano & Hirschberg 2011).
//
// Cue count predicts P(turn-taking attempt) almost linearly (r² = 0.969), which
// is what makes a simple count defensible instead of a weighted model. The
// strongest ACOUSTIC cue is voice quality (terminal creak, β=0.698) — not
// intonation, which is not even significant once the others are present. The
// strongest cue overall is textual completion (β=0.988), which needs ASR: that
// gap is the honest ceiling on any DSP-only endpointer (G&H's curve tops out
// ~48%).
//
// Every cue fires on a running per-speaker z-score, never an absolute value;
// the normalisers self-calibrate within ~10 IPUs of a new voice.

#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>

#include "vt/core/config.h"

namespace vt {

// G&H measured cue-count -> P(turn-taking attempt), textual cue removed.
inline constexpr double PYIELD[7] = {0.02, 0.07, 0.12, 0.20, 0.27, 0.32, 0.40};

inline double p_yield(int cues) {
    return PYIELD[std::clamp(cues, 0, 6)];
}

// Welford running mean/variance -> z-score. Per-speaker, online.
class RunningZ {
public:
    explicit RunningZ(int warmup = 2) : warmup_(warmup) {}

    void push(double x) {
        ++n_;
        double d = x - mean_;
        mean_ += d / n_;
        m2_ += d * (x - mean_);
    }

    double z(double x) const {
        if (n_ < warmup_) return 0.0;
        double sd = std::sqrt(m2_ / std::max(n_ - 1, 1L));
        return sd > 1e-9 ? (x - mean_) / sd : 0.0;
    }

private:
    long n_ = 0;
    double mean_ = 0.0, m2_ = 0.0;
    int warmup_;
};

struct CueReport {
    int count = 0;
    double p_yield = 0.0;
};

// Accumulates per-frame F0 / intensity / periodicity, scores at IPU end.
class ProsodyTracker {
public:
    ProsodyTracker(const VadCfg& cfg, size_t history_frames = 400)
        : cfg_(cfg), cap_(history_frames) {}

    void push_frame(double t, double f0, double e_db, double acf_peak) {
        push_(f0_hist_, t, f0);
        push_(int_hist_, t, e_db);
        push_(per_hist_, t, acf_peak);
    }

    CueReport score(double ipu_start, double ipu_end) {
        const double zt = cfg_.cue_z;
        CueReport rep;

        // (1) final F0 slope over the last 200 ms — steeper = yield
        auto f0w = window_(f0_hist_, ipu_end - 0.20, ipu_end, true);
        double slope = 0.0;
        if (f0w.size() >= 3) slope = lin_slope_(f0w);
        double z = z_slope_.z(std::abs(slope));
        z_slope_.push(std::abs(slope));
        if (z > zt) ++rep.count;

        // (2) final lowering: mean F0 over the last 500 ms, lower = yield
        auto f0w5 = window_(f0_hist_, ipu_end - 0.50, ipu_end, true);
        if (!f0w5.empty()) {
            double m = mean_(f0w5);
            z = z_meanf0_.z(m);
            z_meanf0_.push(m);
            if (z < -zt) ++rep.count;
        }

        // (3) intensity decline over the last 500 ms
        auto iw = window_(int_hist_, ipu_end - 0.50, ipu_end, false);
        if (!iw.empty()) {
            double m = mean_(iw);
            z = z_meanint_.z(m);
            z_meanint_.push(m);
            if (z < -zt) ++rep.count;
        }

        // (4) speaking rate over the whole IPU — faster = yield. Proxy:
        //     energy-envelope peak rate standing in for a syllable-nucleus
        //     counter (honest weakness; a real nucleus detector would be better)
        auto env = window_(int_hist_, ipu_start, ipu_end, false);
        double rate = 0.0;
        if (env.size() > 4) {
            double m = mean_(env);
            int pk = 0;
            for (size_t i = 1; i + 1 < env.size(); ++i) {
                double e = env[i] - m;
                if (e > env[i - 1] - m && e > env[i + 1] - m && e > 0) ++pk;
            }
            rate = double(pk) / std::max(ipu_end - ipu_start, 1e-3);
        }
        z = z_rate_.z(rate);
        z_rate_.push(rate);
        if (z > zt) ++rep.count;

        // (5) IPU duration — turn-final IPUs are longer
        double dur = ipu_end - ipu_start;
        z = z_dur_.z(dur);
        z_dur_.push(dur);
        if (z > zt) ++rep.count;

        // (6) voice quality: terminal creak over the final 500 ms. Proxy for
        //     jitter/shimmer/NHR = a drop in the normalised ACF peak, i.e.
        //     loss of periodicity while still voiced. Strongest acoustic cue.
        auto pw = window_(per_hist_, ipu_end - 0.50, ipu_end, false);
        if (!pw.empty()) {
            double m = mean_(pw);
            z = z_vq_.z(m);
            z_vq_.push(m);
            if (z < -zt) ++rep.count;
        }

        rep.p_yield = p_yield(rep.count);
        return rep;
    }

private:
    using Hist = std::deque<std::pair<double, double>>;

    void push_(Hist& h, double t, double v) {
        h.emplace_back(t, v);
        if (h.size() > cap_) h.pop_front();
    }

    static std::vector<double> window_(const Hist& h, double t0, double t1,
                                       bool nonzero) {
        std::vector<double> out;
        for (const auto& [t, x] : h)
            if (t >= t0 && t <= t1 && (!nonzero || x > 0)) out.push_back(x);
        return out;
    }

    static double mean_(const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / double(v.size());
    }

    // least-squares slope of v against its index
    static double lin_slope_(const std::vector<double>& v) {
        const double n = double(v.size());
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            sx += double(i);
            sy += v[i];
            sxx += double(i) * double(i);
            sxy += double(i) * v[i];
        }
        double denom = n * sxx - sx * sx;
        return std::abs(denom) > 1e-12 ? (n * sxy - sx * sy) / denom : 0.0;
    }

    const VadCfg& cfg_;
    size_t cap_;
    Hist f0_hist_, int_hist_, per_hist_;
    RunningZ z_slope_, z_meanf0_, z_meanint_, z_rate_, z_dur_, z_vq_;
};

}  // namespace vt
