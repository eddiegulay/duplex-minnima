// Frame decision: OR of three rules, smoothed by Sohn's HMM hangover.
//
//   r_energy    loud relative to the floor            -> most voiced speech
//   r_period    periodic and slightly above the floor -> voiced speech buried in
//                                                        noise where energy failed
//   r_unvoiced  high-band energy + unusually high ZCR -> /s/ /f/ stop bursts,
//                                                        invisible to both above
//
// The SNR threshold is level-dependent (AMR VAD1's VAD_SLOPE): 8 dB in a quiet
// room, relaxing to 4 dB in a noisy one. The HMM hangover (Sohn, Kim & Sung
// 1999) makes the effective hangover a function of evidence strength for three
// flops per frame. Honest note: for very large gamma the recursion saturates
// (gamma_new -> (a11/a10)*lr), so the evidence-dependence is real but bounded
// — the smooth, evidence-weighted decay carries the practical win.
//
// Barge-in gating (PLAN.md §4 #10–#12): while the system holds the floor, the
// competing signal is its own echo, not the room. The predicted echo level
// REPLACES the floor, and a small margin REPLACES the base threshold + bump +
// guard — stacking them measured out at a +7.6 dBFS bar on the reference
// build, above digital full scale, so barge-in was not merely insensitive but
// impossible. Echo is periodic speech, so the periodicity rule is held to the
// same margin while the system talks.

#pragma once

#include <cmath>

#include "vt/core/config.h"
#include "vt/sense/features.h"
#include "vt/sense/noise_floor.h"

namespace vt {

class HmmHangover {
public:
    HmmHangover(double hop_s, double mean_sil_s, double mean_talk_s) {
        a01 = std::min(hop_s / mean_sil_s, 0.9);
        a10 = std::min(hop_s / mean_talk_s, 0.9);
        a00 = 1.0 - a01;
        a11 = 1.0 - a10;
    }

    double step(double lr) {
        double num = a01 + a11 * gamma;
        double den = a00 + a10 * gamma;
        gamma = (num / std::max(den, 1e-9)) * lr;
        gamma = std::min(gamma, 1e6);
        return gamma / (1.0 + gamma);
    }

    void reset() { gamma = 1.0; }

private:
    double a01, a10, a00, a11;
    double gamma = 1.0;
};

struct FrameDecision {
    bool speech = false;
    double p = 0.0;                // P(H1) from the HMM
    bool raw = false;              // pre-smoothing OR of the three rules
    double e_full_db = -120.0;
    double snr_db = 0.0;
    double snr_high_db = 0.0;
    double zcr = 0.0;
    double acf_peak = 0.0;
    double f0 = 0.0;
    double noise_floor_db = -70.0; // the EFFECTIVE floor (echo floor when active)
    double thr_db = 0.0;
    bool r_energy = false, r_period = false, r_unvoiced = false;
    bool warmup = true;
    // Barge-in path (docs/BARGE-IN.md B3): while we hold the floor the decision
    // is made on echo evidence, not on level. Recorded separately because it is
    // a different quantity in different units, and collapsing the two into one
    // "SNR" column is how the old bar hid 20 dB of deafness.
    double bargein_db = 0.0;       // dB above the residual echo this room leaves
    double bargein_bar_db = 0.0;
    bool bargein_path = false;     // true = this frame was decided on evidence
};

class FrameVad {
public:
    FrameVad(const VadCfg& cfg, int frame_n = FRAME_N, int hop_n = HOP_N,
             int sr = SR)
        : cfg_(cfg), hop_s_(double(hop_n) / sr), feat_(cfg, frame_n, sr),
          floor_full_(cfg.floor_window, cfg.floor_init_db, cfg.floor_clamp_db,
                      cfg.deaf_clamp_db),
          floor_high_(cfg.floor_window, cfg.floor_init_db, cfg.floor_clamp_db,
                      cfg.deaf_clamp_db),
          hmm_(hop_s_, cfg.mean_silence_s, cfg.mean_talkspurt_s) {}

    // set by the session each hop
    double echo_guard_db = 0.0;     // extra dB while the canceller is cold
    double echo_floor_db = -300.0;  // predicted level of our own echo at the mic
    // Barge-in evidence (sense/bargein.h): dB above the residual echo this room
    // has been measured to leave behind. Replaces the level test entirely while
    // we hold the floor -- measured on real hardware, the user's voice arrives
    // 6.5 dB BELOW that residual, so no level test can work there and a level
    // test that appears to work is one that has been silently disabled.
    double bargein_evidence_db = 0.0;
    double bargein_bar_db = 3.0;
    bool bargein_usable = false;

    FrameDecision operator()(const double* frame, bool prev_speech) {
        const VadCfg& cfg = cfg_;
        Features f = feat_(frame);

        ++frame_i_;
        const bool warmup = frame_i_ <= cfg.warmup_frames;

        double nf_full = floor_full_.update(f.e_full_db, prev_speech, warmup);
        double nf_high = floor_high_.update(f.e_high_db, prev_speech, warmup);

        // While we hold the floor the competing signal is our own echo:
        // measured 37 dB above the room floor on open speakers, so no fixed
        // bump that still permits real barge-in can separate them. The
        // predicted echo level can, and tracks playback volume automatically.
        double eff_floor = nf_full;
        if (system_speaking_ && echo_floor_db > nf_full) eff_floor = echo_floor_db;
        const bool using_echo_floor = system_speaking_ && eff_floor > nf_full;

        double snr = f.e_full_db - eff_floor;
        double snr_high = f.e_high_db - nf_high;

        // level-dependent SNR threshold (AMR VAD1 VAD_SLOPE, in dB)
        double span = cfg.noisy_floor_db - cfg.quiet_floor_db;
        double frac = span != 0.0 ? (nf_full - cfg.quiet_floor_db) / span : 0.0;
        frac = std::clamp(frac, 0.0, 1.0);
        double thr = cfg.snr_thresh_quiet_db +
                     frac * (cfg.snr_thresh_noisy_db - cfg.snr_thresh_quiet_db);
        if (using_echo_floor) {
            // The floor IS the predicted echo level; only a small margin above
            // it is needed. The base threshold is calibrated against room
            // noise and does not belong on top of an echo floor, nor do the
            // bump and the guard.
            thr = cfg.echo_margin_db;
        } else if (system_speaking_) {
            // No usable prediction (AEC off / nothing playing): note-04 ladder
            // plus the convergence guard.
            thr += cfg.bargein_snr_bump_db + echo_guard_db;
        }

        // ZCR running stats update on non-speech only, else speech poisons them
        if (!prev_speech) {
            ++zcr_n_;
            double d = f.zcr - zcr_mean_;
            zcr_mean_ += d / zcr_n_;
            zcr_var_ += (d * (f.zcr - zcr_mean_) - zcr_var_) / zcr_n_;
        }
        double zcr_thr = zcr_mean_ + cfg.zcr_sigma * std::sqrt(std::max(zcr_var_, 1e-8));

        // echo is periodic speech: hold the periodicity rule to the echo margin
        double period_snr = using_echo_floor
                                ? std::max(cfg.periodicity_snr_db, cfg.echo_margin_db)
                                : cfg.periodicity_snr_db;

        FrameDecision d;
        double lr;
        const bool evidence_path = system_speaking_ && bargein_usable;
        if (evidence_path) {
            // The three room rules all measure a level against a floor, and
            // there is no usable floor here: our own residual echo is louder
            // than the thing we are trying to hear. The evidence statistic is
            // a ratio against a LEARNED residual instead, so it survives the
            // inversion. One rule, one bar, same HMM smoothing after it -- the
            // hangover behaviour that protects stop closures is worth keeping.
            d.r_energy = bargein_evidence_db > bargein_bar_db;
            d.raw = d.r_energy;
            lr = std::exp(std::clamp(
                (bargein_evidence_db - bargein_bar_db) * 0.5, -8.0, 8.0));
        } else {
            d.r_energy = snr > thr;
            d.r_period = f.acf_peak > cfg.periodicity_thresh && snr > period_snr;
            d.r_unvoiced = snr_high > cfg.highband_snr_db && f.zcr > zcr_thr;
            d.raw = d.r_energy || d.r_period || d.r_unvoiced;

            lr = std::exp(std::clamp((snr - thr) * 0.5, -8.0, 8.0));
            if (d.r_period) lr *= 3.0;
            if (d.r_unvoiced) lr *= 2.0;
        }
        d.p = hmm_.step(lr);
        // Whichever path decided this frame, report the same quantity: dB above
        // whatever bar applied. The release policy reads it as a prior, and a
        // headset -- where there is no echo, so no evidence path, and barge-in
        // is EASIEST -- must not end up with the weakest prior and therefore
        // the slowest release. Margin above the bar is the common currency.
        d.bargein_db = evidence_path ? bargein_evidence_db
                                     : (snr - thr) + bargein_bar_db;
        d.bargein_bar_db = bargein_bar_db;
        d.bargein_path = evidence_path;

        if (warmup) { d.raw = false; d.p = 0.0; }
        d.speech = d.p > cfg.hmm_p_thresh || (d.raw && d.p > 0.5);

        d.e_full_db = f.e_full_db;
        d.snr_db = snr;
        d.snr_high_db = snr_high;
        d.zcr = f.zcr;
        d.acf_peak = f.acf_peak;
        d.f0 = f.f0;
        d.noise_floor_db = eff_floor;
        d.thr_db = thr;
        d.warmup = warmup;
        return d;
    }

    void set_system_speaking(bool s) { system_speaking_ = s; }

private:
    const VadCfg& cfg_;
    double hop_s_;
    FeatureExtractor feat_;
    NoiseFloor floor_full_, floor_high_;
    HmmHangover hmm_;
    double zcr_mean_ = 0.0, zcr_var_ = 1e-4;
    long zcr_n_ = 0;
    long frame_i_ = 0;
    bool system_speaking_ = false;
};

}  // namespace vt
