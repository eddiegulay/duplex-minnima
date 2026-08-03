// Ward & Tsukahara (2000): when to say "mm-hm". The whole rule from the paper:
// on detecting a region of pitch below this speaker's 26th percentile lasting
// >= 110 ms, after >= 700 ms of speech, with no backchannel in the last 800 ms
// and while not already speaking, produce a backchannel 700 ms after the low
// region began. 48% coverage at 18% precision on English against a 22%/13%
// chance baseline; ported to Japanese with two parameter changes, so the shape
// is universal and only the constants are language-specific.
//
// The percentile is computed over a rolling pool of this speaker's own voiced
// frames, so it self-calibrates like the prosodic cues do.

#pragma once

#include <algorithm>
#include <deque>
#include <vector>

#include "vt/core/config.h"

namespace vt {

class BackchannelRule {
public:
    BackchannelRule(const VadCfg& cfg, double hop_s = HOP_S, size_t pool = 3000)
        : cfg_(cfg), hop_s_(hop_s), pool_cap_(pool) {}

    // returns true on the frame a backchannel should be produced
    bool step(double t, double f0, bool speaking, double speech_run_s) {
        const VadCfg& cfg = cfg_;
        bool fired = false;

        if (pending_ >= 0.0 && t >= pending_) {
            fired = true;
            last_fire_t_ = t;
            pending_ = -1.0;
        }

        if (f0 > 0) {
            pool_.push_back(f0);
            if (pool_.size() > pool_cap_) pool_.pop_front();
        }
        if (pool_.size() < 40 || !speaking) {
            low_run_ = 0.0;
            return fired;
        }

        double p = percentile_(cfg.bc_pitch_pct);
        if (f0 > 0 && f0 <= p) low_run_ += hop_s_;
        else low_run_ = 0.0;

        if (low_run_ >= cfg.bc_low_pitch_ms / 1000.0 &&
            speech_run_s >= cfg.bc_after_speech_ms / 1000.0 &&
            t - last_fire_t_ >= cfg.bc_refractory_ms / 1000.0 &&
            pending_ < 0.0) {
            pending_ = t + cfg.bc_delay_ms / 1000.0;
            low_run_ = 0.0;
        }
        return fired;
    }

private:
    double percentile_(double pct) const {
        std::vector<double> v(pool_.begin(), pool_.end());
        size_t k = size_t(pct / 100.0 * double(v.size() - 1));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return v[k];
    }

    const VadCfg& cfg_;
    double hop_s_;
    size_t pool_cap_;
    std::deque<double> pool_;
    double low_run_ = 0.0;
    double last_fire_t_ = -1e9;
    double pending_ = -1.0;
};

}  // namespace vt
