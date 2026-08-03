// Acoustic echo cancellation — multi-delay block frequency-domain filter (MDF)
// with a converged-gated double-talk hold and an online coupling estimate.
//
// This is cancellation, not suppression, and the distinction is the whole
// reason the file exists. Suppression mutes the microphone while the far end
// is active, which makes barge-in structurally impossible — the user
// physically cannot be heard while the system talks. This system is strictly
// full duplex: the mic is never muted, so the echo has to be actually removed.
//
// Why MDF and not time-domain NLMS: NLMS normalises by TOTAL reference power,
// so convergence is set by the input's eigenvalue spread — and speech has 40+
// dB of it between formants and valleys. Measured on the reference build: the
// batch-optimal filter reached 15 dB ERLE while sample-wise NLMS was still at
// −0.7 dB after 8.8 s. MDF normalises per frequency bin, removing the spread
// from the convergence rate entirely.
//
// Per block of B samples, with the filter partitioned into K B-tap blocks:
//   X_k   spectra of the last K reference blocks (a spectrum delay line)
//   Y   = Σ_k W_k · X_k          echo estimate
//   e   = d − y                  residual: near-end speech, if any
//   W_k += μ' · conj(X_k) · E / (P + floor)     per-bin normalised update
// with the gradient constrained (irfft, zero the tail, rfft) so each partition
// stays a genuine B-tap block.
//
// Findings carried in from measurement (PLAN.md §4): the regulariser must be
// RELATIVE to mean bin power (a fixed 1e-6 diverged at −39 dB on real speech);
// the raw step scale is measured, not derived (MU_SCALE); the double-talk
// detector must be gated on a converged-once latch (from W=0 the residual IS
// the mic signal, so an ungated detector freezes adaptation forever); the
// coupling estimate must move slowly with jump rejection (chasing the mic
// during a barge-in raises the very bar the user's voice must clear); and the
// echo prediction uses a rolling max of the reference level (~150 ms), because
// speech is peaky and the measured delay jitters by tens of milliseconds.
//
// Deviation D1: FFT size N = 512 for B = 160 (the in-tree FFT is radix-2
// only; the Python reference used N = 2B = 320). Overlap-save stays valid
// (N ≥ taps-per-partition + B − 1 = 319); convergence is re-verified by test.

#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/fft.h"

namespace vt {

class Aec {
public:
    // ERLE at which the filter is considered converged (telemetry + the
    // session's barge-in guard scaling).
    static constexpr double CONVERGED_ERLE_DB = 6.0;
    // Measured on THIS implementation (N=512, K partitions, bounded per-bin
    // denominator), driving a synthetic linear echo with real recorded speech:
    // the raw step peaks near 0.15 and diverges past ~0.3. MU_SCALE = 1 with
    // the default cfg.mu = 0.1 sits at ~2/3 of the peak with a 3x margin from
    // divergence (tail ERLE 12-15 dB, matching the batch-optimal ceiling the
    // reference build measured). The Python constants do not transfer: the FFT
    // size, normalisation and regulariser all differ, so this was re-measured
    // rather than assumed (PLAN.md D1).
    static constexpr double MU_SCALE = 1.0;
    // A mic level this far above the current coupling estimate is treated as
    // near-end speech, not a louder room, and is not adapted on.
    static constexpr double COUPLING_JUMP_DB = 8.0;

    static constexpr int B = HOP_N;          // one 10 ms hop
    static constexpr int N = 512;            // first pow2 >= 2B (deviation D1)
    static constexpr int BINS = N / 2 + 1;

    explicit Aec(const AecCfg& cfg, int sr = SR) : cfg(cfg), sr_(sr) {
        K_ = std::max(1, (cfg.taps + B - 1) / B);
        W_.assign(K_, std::vector<cd>(BINS, cd(0, 0)));
        X_.assign(K_, std::vector<cd>(BINS, cd(0, 0)));
        P_.assign(BINS, 1e-6);
        Pinst_.assign(BINS, 0.0);
        xhist_.assign(N, 0.0);
        set_delay_ms(cfg.calibrated_delay_ms);
    }

    AecCfg cfg;   // mutable copy: delay is written at calibration time

    // -- telemetry -----------------------------------------------------------

    // 10 log10(mic power / residual power); 0 dB means nothing cancelled.
    double erle_db() const {
        if (d_pow_ <= 1e-12) return 0.0;
        return 10.0 * std::log10(std::max(d_pow_, 1e-12) /
                                 std::max(e_pow_, 1e-12));
    }

    bool adapting() const { return adapting_; }
    bool converged() const { return converged_; }
    bool far_active() const { return far_active_; }
    double coupling_db() const { return coupling_db_; }
    double delay_ms() const { return delay_n_ * 1000.0 / sr_; }

    // -- normalized cross-correlation double-talk statistic --------------------
    //
    // Gaensler et al. (1996) "A double-talk detector based on coherence";
    // Benesty, Morgan & Cho (2000); Gaensler & Benesty (2006) fast NCC. The
    // point of it is that it measures STRUCTURE, not level, and structure is
    // the only thing left when the near end is quieter than the echo.
    //
    // With d = y + v and v uncorrelated with our output,
    //
    //     rho = <d,y> / (||d|| ||y||) = 1 / sqrt(1 + P_v/P_y)
    //
    // so rho -> 1 on pure echo and falls as anything else enters the mic.
    // Inverting gives a near-to-far ratio directly. The reason this beats the
    // Geigel test living below is arithmetic, not taste: Geigel needs the near
    // end 8 dB ABOVE the echo, and at the measured -6.5 dB it sees the total
    // mic power rise by 0.9 dB. rho at that ratio is 0.905, which a
    // conventional 0.95 threshold separates comfortably (docs/BARGE-IN.md
    // §3.1).
    //
    // Its one weakness is that a MISCONVERGED filter also depresses rho, so the
    // absolute value cannot be trusted. Hence rho_ref: a running maximum over
    // recent echo-only blocks, which is what we actually compare against —
    // near-end speech only ever pushes rho down, so the maximum is echo-only by
    // construction. Same argument as noise_floor.h's running minimum.
    double rho() const { return rho_; }
    double rho_ref() const { return rho_ref_; }

    // Near-to-far ratio implied by rho, minus the ratio this room shows on pure
    // echo. Zero = business as usual; positive = something is in the mic that
    // our own output does not explain.
    double ncc_excess_db() const {
        return nfr_db_(rho_) - nfr_db_(rho_ref_);
    }

    // Level our own output is expected to reach at the microphone. Rolling MAX
    // of the recent reference level + coupling: speech is peaky (syllable
    // onsets land 10–15 dB above the local average) and the measured delay is
    // not stable across runs, so the loudest recent reference covers both,
    // plus the reverb tail.
    double echo_pred_db() const {
        double peak = far_db_;
        for (double v : far_hist_) peak = std::max(peak, v);
        return peak + coupling_db_;
    }

    void set_delay_ms(double ms) {
        delay_n_ = int(ms * sr_ / 1000.0);
        delay_line_.assign(std::max(delay_n_, 1), 0.0);
        reset();
    }

    void reset() {
        for (auto& w : W_) std::fill(w.begin(), w.end(), cd(0, 0));
        for (auto& x : X_) std::fill(x.begin(), x.end(), cd(0, 0));
        std::fill(P_.begin(), P_.end(), 1e-6);
        std::fill(xhist_.begin(), xhist_.end(), 0.0);
        pending_d_.clear();
        pending_x_.clear();
        converged_ = false;
    }

    // -- main ----------------------------------------------------------------

    // near = microphone, far = exactly what was played. Returns the residual.
    // Chunk-size invariant: sub-block remainders pend, so the output length is
    // the number of whole B-sample blocks available (callers buffer anyway —
    // the engine consumes arbitrary lengths). With the session's exact 160-
    // sample hops the output length always equals the input length.
    std::vector<float> process(const float* near, const float* far, size_t n,
                               std::vector<float>* echo_out = nullptr) {
        if (echo_out) echo_out->assign(n, 0.0f);
        if (!cfg.enabled || far == nullptr || n == 0)
            return std::vector<float>(near, near + n);

        std::vector<double> d(near, near + n), x(far, far + n);

        // apply the measured speaker->mic delay to the reference
        if (delay_n_ > 0) {
            std::vector<double> joined(delay_line_);
            joined.insert(joined.end(), x.begin(), x.end());
            std::copy(joined.end() - delay_n_, joined.end(), delay_line_.begin());
            x.assign(joined.begin(), joined.begin() + n);
        }

        double far_pow = 0.0;
        for (double v : x) far_pow += v * v;
        far_pow /= double(n);
        far_active_ = far_pow > 1e-8;
        if (!far_active_) {
            // nothing playing: no echo to cancel, and adapting on silence
            // only injects noise into the filter
            adapting_ = false;
            double dp = 0.0;
            for (double v : d) dp += v * v;
            dp /= double(n);
            d_pow_ = 0.99 * d_pow_ + 0.01 * dp;
            e_pow_ = 0.99 * e_pow_ + 0.01 * dp;
        }

        // exact B-sample blocks; remainders pend so any push size works
        pending_d_.insert(pending_d_.end(), d.begin(), d.end());
        pending_x_.insert(pending_x_.end(), x.begin(), x.end());
        size_t nb = pending_d_.size() / B;
        std::vector<double> res(nb * B), ech(nb * B);
        for (size_t i = 0; i < nb; ++i)
            block_(pending_d_.data() + i * B, pending_x_.data() + i * B,
                   far_active_, res.data() + i * B, ech.data() + i * B);
        pending_d_.erase(pending_d_.begin(), pending_d_.begin() + nb * B);
        pending_x_.erase(pending_x_.begin(), pending_x_.begin() + nb * B);

        if (echo_out) echo_out->assign(ech.begin(), ech.end());
        return std::vector<float>(res.begin(), res.end());
    }

private:
    // P_v/P_y in dB, from rho. Clamped: rho can graze 1 numerically, and the
    // log of zero helps nobody.
    static double nfr_db_(double r) {
        r = std::clamp(r, 1e-3, 0.999);
        return 10.0 * std::log10(1.0 / (r * r) - 1.0);
    }

    // Downward leak on the reference, mirroring EchoBands' upward leak on
    // kappa: 0.001/hop, so a genuine loss of convergence is followed within a
    // few seconds but a burst of double-talk cannot drag the baseline down to
    // meet it.
    void update_rho_(double d_pow, double y_pow, double dy) {
        if (y_pow < 1e-12 || d_pow < 1e-12) return;
        double r = dy / std::sqrt(d_pow * y_pow);
        r = std::clamp(r, 0.0, 1.0);
        rho_ = 0.6 * rho_ + 0.4 * r;
        ++rho_n_;
        rho_ref_ = rho_n_ < 20 ? rho_
                               : std::max(rho_, rho_ref_ - 0.001);
    }

    void block_(const double* d, const double* x, bool active, double* eout,
                double* yout) {
        // slide the N-sample reference history by B and transform
        std::copy(xhist_.begin() + B, xhist_.end(), xhist_.begin());
        std::copy(x, x + B, xhist_.end() - B);
        auto Xf = rfft(xhist_.data(), N, N);

        // spectrum delay line
        for (int k = K_ - 1; k > 0; --k) X_[k] = X_[k - 1];
        X_[0] = Xf;

        // per-bin reference power, summed over partitions. Pinst_ is kept
        // separately: the smoothed estimate lags a rising envelope, and
        // normalising by the lagged value alone over-steps the loud bins on
        // every syllable onset (measured here: the AM-modulated test signal
        // oscillated at step sizes white noise was perfectly stable at). The
        // update divides by max(smoothed, instantaneous) per bin.
        for (int b = 0; b < BINS; ++b) {
            double s = 0.0;
            for (int k = 0; k < K_; ++k) s += std::norm(X_[k][b]);
            Pinst_[b] = s;
            P_[b] = 0.9 * P_[b] + 0.1 * s;
        }

        std::vector<cd> Y(BINS, cd(0, 0));
        for (int k = 0; k < K_; ++k)
            for (int b = 0; b < BINS; ++b) Y[b] += W_[k][b] * X_[k][b];
        auto y = irfft(Y, N);                     // keep the last B (valid) samples

        double d_pow = 0.0, e_pow = 0.0, y_pow = 0.0, dy = 0.0;
        std::vector<double> e(B);
        for (int i = 0; i < B; ++i) {
            double yi = y[N - B + i];
            e[i] = d[i] - yi;
            eout[i] = e[i];
            yout[i] = yi;
            d_pow += d[i] * d[i];
            e_pow += e[i] * e[i];
            y_pow += yi * yi;
            dy += d[i] * yi;
        }
        d_pow /= B;
        e_pow /= B;
        y_pow /= B;
        dy /= B;

        if (!active) {
            adapting_ = false;
            return;
        }

        update_rho_(d_pow, y_pow, dy);

        // coupling estimate: how loud our own output arrives at the mic. The
        // mic contains the near end too, so a sudden jump is far more likely
        // to BE the user interrupting than a genuine coupling change; chasing
        // it would raise the very bar their voice must clear. Implausible
        // jumps are ignored; the estimate moves slowly in both directions.
        double fp = 0.0;
        for (int i = 0; i < B; ++i) fp += x[i] * x[i];
        fp /= B;
        far_db_ = 10.0 * std::log10(std::max(fp, 1e-12));
        far_hist_.push_back(far_db_);
        if (far_hist_.size() > 15) far_hist_.pop_front();   // ~150 ms
        double inst = 10.0 * std::log10(std::max(d_pow, 1e-12)) - far_db_;
        if (inst < coupling_db_ + COUPLING_JUMP_DB) {
            double a = inst > coupling_db_ ? 0.05 : 0.01;
            coupling_db_ = (1 - a) * coupling_db_ + a * inst;
        }

        // Double-talk detection: the true Geigel criterion. Echo-only mic
        // level sits at far level + coupling; the near end talking pushes it
        // ABOVE that, so "mic > coupling + margin" detects double-talk in a
        // way that is level-invariant and — crucially — independent of how
        // well the filter is currently doing. Two residual-based detectors
        // were tried first and both stalled convergence: an instantaneous-ERLE
        // latch fired on one lucky block and froze the duty cycle to 5%, and a
        // smoothed variant still cost 4 dB of tail ERLE, because with a pure
        // echo a poor residual means "keep adapting", not "freeze". Measured
        // with this detector: pure-echo convergence is untouched, and a near
        // burst 8 dB over the echo freezes adaptation within a block.
        d_pow_ = 0.9 * d_pow_ + 0.1 * d_pow;
        e_pow_ = 0.9 * e_pow_ + 0.1 * e_pow;
        if (erle_db() > CONVERGED_ERLE_DB) converged_ = true;
        if (inst > coupling_db_ + COUPLING_JUMP_DB)
            hold_left_ = int(cfg.dt_hold_ms * sr_ / 1000.0);
        else
            hold_left_ = std::max(0, hold_left_ - B);
        adapting_ = hold_left_ <= 0;

        if (adapting_) {
            std::vector<double> epad(N, 0.0);
            std::copy(e.begin(), e.end(), epad.end() - B);
            auto E = rfft(epad, N);

            // regularise RELATIVE to the block's own average bin power: speech
            // has 40+ dB between formants and valleys, and a fixed epsilon
            // makes the step explode in the near-empty high bins (measured:
            // −39 dB ERLE — the filter was generating echo)
            double pmean = 0.0;
            for (double p : P_) pmean += p;
            pmean /= BINS;
            double floor = std::max(1e-12, 1e-3 * pmean);
            const double mu = cfg.mu * MU_SCALE;

            for (int k = 0; k < K_; ++k) {
                std::vector<cd> G(BINS);
                for (int b = 0; b < BINS; ++b)
                    G[b] = std::conj(X_[k][b]) * E[b] /
                           (std::max(P_[b], Pinst_[b]) + floor + cfg.delta);
                // constrain each partition to B real taps: without this the
                // update is a circular convolution and the tail wraps around
                auto g = irfft(G, N);
                std::fill(g.begin() + B, g.end(), 0.0);
                auto Gc = rfft(g, N);
                for (int b = 0; b < BINS; ++b) W_[k][b] += mu * Gc[b];
            }
        }
    }

    int sr_;
    int K_ = 1;
    std::vector<std::vector<cd>> W_, X_;
    std::vector<double> P_, Pinst_;
    std::vector<double> xhist_;               // last N reference samples
    std::vector<double> delay_line_;
    std::vector<double> pending_d_, pending_x_;
    int delay_n_ = 0;
    double d_pow_ = 1e-9, e_pow_ = 1e-9;
    int hold_left_ = 0;
    bool adapting_ = false, far_active_ = false, converged_ = false;
    double coupling_db_ = -6.0;
    double far_db_ = -120.0;
    double rho_ = 0.0, rho_ref_ = 0.0;
    long rho_n_ = 0;
    std::deque<double> far_hist_;
};

// -- delay calibration --------------------------------------------------------

// Cross-correlate to find the speaker->mic round trip. Returns {delay_ms,
// confidence 0–1}. Confidence is the peak height in standard deviations of the
// correlation itself: on uncorrelated noise the tallest of a few thousand
// samples sits around 4σ; a genuinely heard chirp lands well past 20σ. A muted
// output therefore reports low confidence instead of a confident wrong answer.
inline std::pair<double, double> estimate_delay(const std::vector<float>& played,
                                                const std::vector<float>& recorded,
                                                int sr = SR,
                                                double max_ms = 500.0) {
    if (played.size() < 64 || recorded.size() < 64) return {0.0, 0.0};
    std::vector<double> a(played.begin(), played.end());
    std::vector<double> b(recorded.begin(), recorded.end());
    double ma = 0, mb = 0;
    for (double v : a) ma += v;
    for (double v : b) mb += v;
    ma /= double(a.size());
    mb /= double(b.size());
    for (double& v : a) v -= ma;
    for (double& v : b) v -= mb;

    size_t L = next_pow2(a.size() + b.size());
    auto A = rfft(a, L);
    auto Bs = rfft(b, L);
    for (size_t i = 0; i < A.size(); ++i) A[i] = Bs[i] * std::conj(A[i]);
    auto xc = irfft(A, L);
    size_t nlag = std::min<size_t>(size_t(max_ms * sr / 1000.0), xc.size());
    if (nlag == 0) return {0.0, 0.0};

    size_t kbest = 0;
    double peak = xc[0], mean = 0.0;
    for (size_t k = 0; k < nlag; ++k) {
        if (xc[k] > peak) { peak = xc[k]; kbest = k; }
        mean += xc[k];
    }
    mean /= double(nlag);
    double var = 0.0;
    for (size_t k = 0; k < nlag; ++k) var += (xc[k] - mean) * (xc[k] - mean);
    double sigma = std::sqrt(var / double(nlag));
    if (sigma <= 0) return {0.0, 0.0};
    double z = (peak - mean) / sigma;
    double conf = std::clamp((z - 4.0) / 16.0, 0.0, 1.0);   // 4σ noise, 20σ solid
    return {double(kbest) * 1000.0 / sr, conf};
}

// Linear sweep: broadband so the correlation peak is sharp.
inline std::vector<float> chirp(double dur_s = 0.5, int sr = SR,
                                double f0 = 200.0, double f1 = 4000.0,
                                double amp = 0.3) {
    int n = int(dur_s * sr);
    std::vector<float> out(n);
    double k = (f1 - f0) / dur_s;
    int ramp = int(0.01 * sr);
    for (int i = 0; i < n; ++i) {
        double t = double(i) / sr;
        double s = std::sin(2.0 * M_PI * (f0 * t + 0.5 * k * t * t));
        double w = 1.0;
        if (i < ramp) w = double(i) / ramp;
        else if (i >= n - ramp) w = double(n - 1 - i) / ramp;
        out[i] = float(amp * s * w);
    }
    return out;
}

}  // namespace vt
