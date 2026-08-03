// Per-band echo analysis: the barge-in evidence statistic, and the residual
// echo suppressor. One STFT serves both, plus all the echo telemetry.
//
// WHY THIS EXISTS. Measured on a live session (docs/BARGE-IN.md §1): the user's
// voice arrives at the microphone 6.5 dB BELOW the agent's own residual echo,
// and a batch-optimal Wiener filter on the same recording tops out at 4.1 dB
// ERLE — so the adaptive filter is already at its ceiling and no level
// threshold can separate the two. But the ceiling is not a scalar. Coherence
// between the microphone and the filter's own echo estimate, per band:
//
//     80-300 Hz  0.27      1.4 dB cancellable    (driver + enclosure resonance)
//   1500-3000 Hz  0.99     19.6 dB cancellable    (almost perfectly linear)
//
// A broadband ERLE number averages those together and describes neither. So:
// decide in the bands where the echo is actually cancellable, and weight each
// band by how cancellable it has been measured to be.
//
// THE STATISTIC. For each band, learn the residual-to-echo power ratio
//
//     kappa_k = |E_k|^2 / |Y_k|^2        (E = residual, Y = echo estimate)
//
// as a RUNNING MINIMUM. Near-end speech can only ever push that ratio up, so
// the minimum over a window is echo-only by construction and needs no labels —
// the same argument, and the same mechanism, that noise_floor.h already uses
// for the room floor. kappa is then the fraction of our own echo this room
// leaves behind in that band, and the predicted residual at any instant is
//
//     kappa_k * |Y_k|^2 + room_floor_k
//
// Barge-in evidence is the excess of the observed residual over that
// prediction, averaged with weights proportional to each band's measured
// cancellability. Bands where nothing cancels get weight zero and stop voting.
//
// Three properties fall out, all of which the level bar lacked:
//   * level-invariant — a ratio, so ducking the output does not move it, and
//     neither does the user speaking more quietly;
//   * instantaneous — |Y_k|^2 is this block's echo, so the prediction collapses
//     in the agent's inter-syllable valleys instead of holding at the syllable
//     peak (the old rolling max cost >10 dB on 21% of playback hops, which are
//     exactly the hops a human starts talking in);
//   * self-calibrating — kappa is learned per room, per speaker, per TTS voice,
//     so the band table above is reproduced rather than hard-coded. One session
//     in one room does not license shipping its band edges as constants.
//
// SUPPRESSION. The same prediction drives a per-band Wiener gain: subtract the
// residual echo we expect and keep the excess, which is the near-end speech.
// This is the fourth of note 03 §2.1's five AEC stages and the only one this
// project had not built. It is deliberately the same quantity that drives
// detection, so the suppressor cannot fight the detector.
//
// Latency: 10 ms. Overlap-add with a 320-sample Hann window at a 160-sample hop
// costs one hop, unconditionally, whether or not suppression is enabled — a
// path whose timing changes with a config flag is not worth the 10 ms it saves.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/fft.h"

namespace vt {

// Edges bracket the measured coherence transitions (docs/BARGE-IN.md §1.3).
// They are where the ANALYSIS is reported, not where the decision is made: the
// decision weights come from kappa, which is learned.
constexpr int NBANDS = 6;
inline constexpr double BAND_EDGE_HZ[NBANDS + 1] = {80,   300,  800, 1500,
                                                    3000, 6000, 8000};

class EchoBands {
public:
    static constexpr int WIN = 2 * HOP_N;   // 320 samples, 20 ms
    static constexpr int NFFT = 512;
    static constexpr int BINS = NFFT / 2 + 1;

    // Power smoothing: ~20 ms time constant. Fast enough that a 60 ms
    // suspicion is not smeared away, slow enough to survive one bad block.
    static constexpr double P_ALPHA = 0.6;
    // Upward leak on the learned kappa, in dB per hop. 0.005 dB/hop = 0.5 dB/s:
    // slow enough that a 3 s utterance of continuous double-talk cannot drag
    // the baseline up to meet it, fast enough to follow a real change in the
    // room within a few seconds.
    static constexpr double KAPPA_LEAK_DB = 0.005;
    static constexpr double KAPPA_MIN_DB = -40.0;   // 4 dB better than the best
                                                    // band ever measured
    static constexpr double FLOOR_LEAK_DB = 0.02;

    explicit EchoBands(const AecCfg& cfg, int sr = SR) : cfg_(cfg), sr_(sr) {
        hann_.resize(WIN);
        for (int i = 0; i < WIN; ++i)
            hann_[i] = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / double(WIN));
        for (int b = 0; b < BINS; ++b) bin_band_[b] = band_of_bin_(b);
        we_.assign(WIN, 0.0);
        wy_.assign(WIN, 0.0);
        ola_.assign(NFFT, 0.0);
        pe_.fill(0.0);
        py_.fill(0.0);
        kappa_db_.fill(0.0);
        floor_db_.fill(-120.0);
        gain_.fill(1.0);
        excess_db_.fill(0.0);
    }

    // Feed one hop of residual and echo estimate; returns one hop of (possibly
    // suppressed) audio, delayed by one hop. n must be HOP_N.
    void push(const double* e, const double* y, bool far_active,
              double* out) {
        std::copy(we_.begin() + HOP_N, we_.end(), we_.begin());
        std::copy(e, e + HOP_N, we_.begin() + HOP_N);
        std::copy(wy_.begin() + HOP_N, wy_.end(), wy_.begin());
        std::copy(y, y + HOP_N, wy_.begin() + HOP_N);

        std::vector<double> se(WIN), sy(WIN);
        for (int i = 0; i < WIN; ++i) {
            se[i] = we_[i] * hann_[i];
            sy[i] = wy_[i] * hann_[i];
        }
        auto E = rfft(se, NFFT);
        auto Y = rfft(sy, NFFT);

        std::array<double, NBANDS> ie{}, iy{};
        ie.fill(0.0);
        iy.fill(0.0);
        for (int b = 1; b < BINS; ++b) {
            int k = bin_band_[b];
            if (k < 0) continue;
            ie[k] += std::norm(E[b]);
            iy[k] += std::norm(Y[b]);
        }
        for (int k = 0; k < NBANDS; ++k) {
            pe_[k] = P_ALPHA * pe_[k] + (1 - P_ALPHA) * ie[k];
            py_[k] = P_ALPHA * py_[k] + (1 - P_ALPHA) * iy[k];
        }

        update_baselines_(far_active);
        score_(far_active);
        synthesise_(E, far_active, out);
        ++hops_;
    }

    // -- the statistic -------------------------------------------------------

    // Weighted excess of observed residual over predicted residual, in dB.
    // Zero means "exactly the echo this room always leaves behind". Positive
    // means something is in the microphone that our own output does not
    // explain. THE barge-in evidence.
    double evidence_db() const { return evidence_db_; }
    double excess_db(int k) const { return excess_db_[k]; }

    // -- learned description of the echo path (telemetry, and B0's tables) ---

    double kappa_db(int k) const { return kappa_db_[k]; }
    // Cancellability, as an ERLE. Equivalent to the magnitude-squared coherence
    // measurement in docs/BARGE-IN.md §1.3 via MSC = 1/(1+kappa).
    double achievable_erle_db(int k) const { return -kappa_db_[k]; }
    double coherence(int k) const {
        double kap = std::pow(10.0, kappa_db_[k] / 10.0);
        return 1.0 / (1.0 + kap);
    }
    double weight(int k) const { return weight_[k]; }
    // Aggregate cancellable dB across the spectrum: how much this room lets us
    // see at all, and therefore how far the band estimate should be trusted.
    double total_weight() const {
        double s = 0.0;
        for (int k = 0; k < NBANDS; ++k) s += weight_[k];
        return s;
    }
    double res_gain(int k) const { return gain_[k]; }
    bool ready() const { return hops_ > 50; }

    static double band_lo_hz(int k) { return BAND_EDGE_HZ[k]; }
    static double band_hi_hz(int k) { return BAND_EDGE_HZ[k + 1]; }

private:
    static double db_(double p) { return 10.0 * std::log10(std::max(p, 1e-30)); }

    int band_of_bin_(int b) const {
        double hz = double(b) * sr_ / double(NFFT);
        for (int k = 0; k < NBANDS; ++k)
            if (hz >= BAND_EDGE_HZ[k] && hz < BAND_EDGE_HZ[k + 1]) return k;
        return -1;
    }

    // kappa: running minimum of the residual-to-echo ratio while we are
    // playing. room floor: running minimum of the residual while we are not.
    // Both leak slowly upward so a genuine change in the room is followed.
    void update_baselines_(bool far_active) {
        for (int k = 0; k < NBANDS; ++k) {
            if (far_active && py_[k] > 1e-16) {
                double r = db_(pe_[k]) - db_(py_[k]);
                r = std::clamp(r, KAPPA_MIN_DB, 0.0);
                // Never seeded from the current block, always the running
                // minimum from a starting assumption of 0 dB ("nothing
                // cancels"). Seeding would let a user who is already speaking
                // when we start talking write their own voice into the
                // baseline -- after which the suppressor removes them and the
                // detector scores them as ordinary echo. Taking the minimum
                // from a conservative start cannot: near-end speech only ever
                // pushes the ratio UP, so it can never pull the baseline down.
                // The cost of being wrong this way is a few seconds of reduced
                // sensitivity; the cost of the other way is being deaf to the
                // one person we are listening for.
                kappa_db_[k] = std::min(r, kappa_db_[k] + KAPPA_LEAK_DB);
            } else if (!far_active) {
                double r = db_(pe_[k]);
                floor_db_[k] = floor_seeded_
                                   ? std::min(r, floor_db_[k] + FLOOR_LEAK_DB)
                                   : r;
            }
        }
        if (!far_active) floor_seeded_ = true;
    }

    void score_(bool far_active) {
        double wsum = 0.0, acc = 0.0;
        for (int k = 0; k < NBANDS; ++k) {
            // predicted residual = the echo this room leaves behind, plus the
            // room itself. Instantaneous in |Y|^2, which is the point.
            double pred = std::pow(10.0, (kappa_db_[k] + db_(py_[k])) / 10.0) +
                          std::pow(10.0, floor_db_[k] / 10.0);
            excess_db_[k] = db_(pe_[k]) - db_(pred);
            // a band votes in proportion to how much of our echo it can cancel
            weight_[k] = std::max(0.0, -kappa_db_[k]);
            wsum += weight_[k];
            acc += weight_[k] * excess_db_[k];
        }
        if (wsum < 1e-6) {          // nothing cancels anywhere: no basis to
            evidence_db_ = 0.0;     // prefer one band, and saying so is honest
            for (int k = 0; k < NBANDS; ++k) weight_[k] = 0.0;
            return;
        }
        evidence_db_ = far_active ? acc / wsum : 0.0;
    }

    // Per-band Wiener gain against the SAME predicted residual the detector
    // scores against, so suppression can never remove what detection is
    // looking for. Comfort noise keeps the gaps from sounding dead (note 03).
    void synthesise_(const std::vector<cd>& E, bool far_active, double* out) {
        for (int k = 0; k < NBANDS; ++k) {
            double g = 1.0;
            if (cfg_.res_enabled && far_active) {
                double pred =
                    std::pow(10.0, (kappa_db_[k] + db_(py_[k])) / 10.0);
                double snr = 1.0 - cfg_.res_overshoot * pred /
                                       std::max(pe_[k], 1e-30);
                g = std::sqrt(std::max(0.0, snr));
                g = std::clamp(g, cfg_.res_min_gain, 1.0);
            }
            gain_[k] = 0.5 * gain_[k] + 0.5 * g;   // no musical noise
        }

        std::vector<cd> G(BINS);
        for (int b = 0; b < BINS; ++b) {
            int k = bin_band_[b];
            G[b] = E[b] * (k < 0 ? 1.0 : gain_[k]);
        }
        auto t = irfft(G, NFFT);

        for (int i = 0; i < NFFT; ++i) ola_[i] += t[i];
        for (int i = 0; i < HOP_N; ++i) out[i] = ola_[i];
        std::copy(ola_.begin() + HOP_N, ola_.end(), ola_.begin());
        std::fill(ola_.end() - HOP_N, ola_.end(), 0.0);
    }

    const AecCfg& cfg_;
    int sr_;
    std::vector<double> hann_, we_, wy_, ola_;
    std::array<int, BINS> bin_band_{};
    std::array<double, NBANDS> pe_{}, py_{}, kappa_db_{}, floor_db_{}, gain_{},
        excess_db_{}, weight_{};
    double evidence_db_ = 0.0;
    long hops_ = 0;
    bool floor_seeded_ = false;
};

}  // namespace vt
