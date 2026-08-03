// Adaptive noise floor: WebRTC running-minimum + G.729B drift clamp, plus the
// three fixes found on real hardware (PLAN.md §4 #2).
//
// Steady state: ring of the last 150 frame energies -> 3rd-smallest of the 16
// smallest -> asymmetric smoothing (0.20 falling / 0.995 rising) -> the G.729B
// MinE clamp (mean > min + 10 dB => reset to min; prevents the latch-off death
// spiral) -> the mirror clamp (mean < long_min - 25 dB => reset; prevents the
// symmetric stuck-ON death, which the original has no recovery path for).
//
// Cold start: the first 32 frames are assumed background (VAD forced off), but
// a real CoreAudio input opens with a decaying transient and several blocks of
// exact digital silence. Measured on the reference build: calibrating a running
// minimum on that window pinned the floor at -120 dB, every real frame then
// read +60 dB SNR, and speech latched ON forever (the floor only updates on
// non-speech). Fixes: the calibration estimator is the MEDIAN (the window is
// assumed background, so the robust centre is wanted, not the quietest device
// artefact), digital-silence frames are dropped outright, and calibration
// frames are excluded from the steady-state minimum window so the transient
// cannot re-poison it after calibration got the right answer.

#pragma once

#include <algorithm>
#include <deque>
#include <vector>

namespace vt {

class NoiseFloor {
public:
    static constexpr double DIGITAL_SILENCE_DB = -100.0;

    NoiseFloor(int window = 150, double init_db = -70.0, double clamp_db = 10.0,
               double deaf_clamp_db = 25.0, double leak_db_per_frame = 0.02)
        : window_(window), mean_(init_db), clamp_db_(clamp_db),
          deaf_clamp_db_(deaf_clamp_db), long_min_(init_db),
          leak_db_(leak_db_per_frame) {}

    double update(double e_db, bool is_speech, bool warmup) {
        const bool real = e_db > DIGITAL_SILENCE_DB;
        if (real && !warmup) {
            hist_.push_back(e_db);
            if (int(hist_.size()) > window_) hist_.pop_front();
            // quietest recent frame with a slow upward leak: sustained speech
            // raises it eventually, a genuine pause resets it instantly
            long_min_ = std::min(e_db, long_min_ + leak_db_);
        }

        if (warmup) {
            if (real) {
                warm_.push_back(e_db);
                mean_ = median_(warm_);
                long_min_ = mean_;
                calibrated_ = true;
            }
            return mean_;
        }

        if (hist_.empty()) return mean_;

        std::vector<double> s(hist_.begin(), hist_.end());
        size_t k = std::min<size_t>(16, s.size());
        std::partial_sort(s.begin(), s.begin() + k, s.end());
        double med = s[std::min<size_t>(2, k - 1)];

        if (!calibrated_) {                       // warmup was all silence
            mean_ = med;
            long_min_ = med;
            calibrated_ = true;
            return mean_;
        }

        double alpha = med < mean_ ? 0.20 : 0.995;   // fall fast, rise slow
        if (!is_speech) mean_ = alpha * mean_ + (1.0 - alpha) * med;
        if (mean_ > med + clamp_db_) mean_ = med;              // deaf clamp
        if (mean_ < long_min_ - deaf_clamp_db_) mean_ = long_min_;  // stuck-ON clamp
        return mean_;
    }

    double mean() const { return mean_; }

private:
    static double median_(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }

    int window_;
    std::deque<double> hist_;
    double mean_, clamp_db_, deaf_clamp_db_, long_min_, leak_db_;
    bool calibrated_ = false;
    std::vector<double> warm_;
};

}  // namespace vt
