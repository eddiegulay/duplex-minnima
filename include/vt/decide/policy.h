// The cost policy — the actual brain (Raux & Eskenazi, NAACL-HLT 2009).
//
// Every other endpointer asks "has silence exceeded a threshold?". This asks
// "has the expected cost of waiting exceeded the expected cost of cutting in?"
// Why no threshold can work, from Heldner & Edlund (2010) across three
// languages: between-speaker GAPS median 110–318 ms, within-speaker PAUSES
// median 470–640 ms — inverted relative to intuition, so any θ that catches
// most real endpoints also fires inside most hesitations.
//
//   prior      p0      = f(cue count)                 Gravano & Hirschberg
//   survival   S(τ)    = exp(−τ / μ_pause)            Heldner & Edlund
//   posterior  P(free) = p0 / (p0 + (1−p0)·S(τ))      Bayes
//   threshold  P*(τ)   = C_cutin / (C_cutin + c_deadair·τ)
//   GRAB when  τ ≥ min_grab  and  P(free) > P*(τ)
//
// Evidence for "done" rises with silence while the bar for acting falls as
// dead air accrues; the crossing point IS the endpoint. Corpus calibration
// (Raux's budget method, note 04 §3) is at the bottom of this file; it is fed
// by the voice activity timeline, which supplies the labelled pauses the app
// previously had no way to produce.

#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "vt/core/config.h"
#include "vt/describe/prosody.h"

namespace vt {

class CostPolicy {
public:
    explicit CostPolicy(const PolicyCfg& cfg) : cfg(cfg) {}

    PolicyCfg cfg;   // mutable copy: live-adjustable without touching Cfg

    // Map the 0–6 acoustic cue count onto a prior P(user is done). Clamped to
    // [p0_lo, p0_hi]: prosody alone is never certain (G&H ceiling ~48%).
    double prior(int cues) const {
        double py = p_yield(cues);
        double span = (py - PYIELD[0]) / (PYIELD[6] - PYIELD[0]);
        return cfg.p0_lo + span * (cfg.p0_hi - cfg.p0_lo);
    }

    // Bayesian hazard update: silence is evidence, scaled by prosody.
    double p_free(double p0, double tau) const {
        double s = std::exp(-std::max(tau, 0.0) / cfg.mu_pause_s);
        return p0 / (p0 + (1.0 - p0) * s);
    }

    // Grab threshold implied by the cost ratio; falls as dead air accrues.
    double p_star(double tau) const {
        return cfg.C_cutin /
               (cfg.C_cutin + cfg.c_deadair_per_s * std::max(tau, 1e-3));
    }

    bool should_grab(double p0, double tau) const {
        return tau >= cfg.min_grab_s && p_free(p0, tau) > p_star(tau);
    }

    // Predicted grab time for a given prior. Published on every ipu_end so a
    // downstream TTS can speculatively pre-render and cancel on resume.
    double grab_latency(double p0, double horizon = 5.0,
                        double step = 0.005) const {
        for (double tau = cfg.min_grab_s; tau < horizon; tau += step)
            if (p_free(p0, tau) > p_star(tau)) return tau;
        return horizon;
    }

    // -- releasing the floor: the same decision, with the costs swapped -------
    //
    // The barge-in ladder used to promote a burst to an interruption at a
    // declared 450 ms (note 04 §2.3). That constant had the same defect the
    // silence threshold had: it is a single number standing in for a decision
    // whose right answer depends on how good the evidence is. Here it is the
    // crossing of the same two curves, with C_falsestop playing the role of
    // C_cutin and c_talkover the role of c_deadair. See docs/BARGE-IN.md §2.2.
    //
    // Map the detector's evidence onto the prior that this burst is an
    // interruption.
    //
    // A caution that cost a wrong first implementation. Evidence answers "is
    // someone really speaking?", NOT "do they mean to take the floor" -- a loud
    // "mm-hm" scores exactly as highly as "no, wait". Feeding it in as an
    // intent prior let strong evidence release at 170 ms, cutting the agent off
    // mid-word on an emphatic backchannel, and on the level-path fallback
    // (headphones, no echo) ordinary loud speech saturated it immediately. That
    // is the observation/intention conflation this codebase exists to avoid,
    // committed in the DECIDE layer (see timeline.h's header).
    //
    // So the range runs from p_int_lo up to a NEUTRAL prior, never past it.
    // Certainty that a burst is real earns you the release time the backchannel
    // duration distributions imply -- the published 450 ms -- and no more.
    // Uncertainty earns you a longer wait. Nothing about loudness can buy a
    // faster release, because nothing about loudness bears on intent. Duration
    // remains the only discriminator, exactly as note 04 §2.3 says.
    double interrupt_prior(double evidence_db) const {
        double span = cfg.evidence_hi_db - cfg.evidence_bar_db;
        double f = span > 1e-9 ? (evidence_db - cfg.evidence_bar_db) / span : 0.0;
        f = std::clamp(f, 0.0, 1.0);
        return cfg.p_int_lo + f * (cfg.p_int_hi - cfg.p_int_lo);
    }

    // A burst that is only a backchannel is short and dies; surviving is
    // evidence of intent, exactly as silence is evidence of completion.
    double p_interrupt(double p0, double tau) const {
        double s = std::exp(-std::max(tau, 0.0) / cfg.mu_backchannel_s);
        return p0 / (p0 + (1.0 - p0) * s);
    }

    // Falls as the cost of talking over someone accrues.
    double p_star_stop(double tau) const {
        return cfg.C_falsestop /
               (cfg.C_falsestop + cfg.c_talkover_per_s * std::max(tau, 1e-3));
    }

    bool should_stop(double p0, double tau) const {
        return tau >= cfg.min_stop_s && p_interrupt(p0, tau) > p_star_stop(tau);
    }

    // Predicted release time for a given prior; published on the duck so the UI
    // can show what the system is waiting for.
    double stop_latency(double p0, double horizon = 5.0,
                        double step = 0.005) const {
        for (double tau = cfg.min_stop_s; tau < horizon; tau += step)
            if (p_interrupt(p0, tau) > p_star_stop(tau)) return tau;
        return horizon;
    }

    // Raux's budget method. Do this; do not hand-tune.
    //
    // Given labelled silences (duration_s, was_turn_end) from YOUR OWN users
    // and a tolerated cut-in rate, fit mu_pause from the non-final pauses and
    // pick the largest dead-air cost whose simulated cut-in rate stays inside
    // budget. Larger c_deadair = more impatient = lower latency, so taking the
    // largest one inside budget buys the most speed the budget allows.
    //
    // This was previously unportable: it needs a labelled pause corpus, and the
    // app had no way to produce one. The voice activity timeline is that
    // ingestion path -- `analysis.h::calibration_pairs` derives the labels from
    // the gap/pause distinction, so ordinary use builds the corpus. That
    // matters because mu_pause = 0.55 s is a Heldner & Edlund median from
    // Swedish and English, and note 04 is explicit that it is the number most
    // likely to differ for other languages. A few hundred labelled silences
    // beat any amount of parameter fiddling.
    static PolicyCfg calibrate(const std::vector<std::pair<double, bool>>& pauses,
                               double cutin_budget = 0.05,
                               PolicyCfg base = PolicyCfg{}) {
        std::vector<double> holds;
        for (const auto& [d, was_end] : pauses)
            if (!was_end) holds.push_back(d);
        if (holds.empty()) return base;

        double sum = 0;
        for (double d : holds) sum += d;
        base.mu_pause_s = std::max(sum / double(holds.size()), 0.15);

        double best = base.c_deadair_per_s;
        for (int i = 0; i < 47; ++i) {
            double rate = 500.0 + i * (12000.0 - 500.0) / 46.0;
            PolicyCfg trial = base;
            trial.c_deadair_per_s = rate;
            double tau_star = CostPolicy(trial).grab_latency(0.5);  // neutral prior
            size_t cutins = 0;
            for (double d : holds)
                if (d > tau_star) ++cutins;
            if (double(cutins) / double(holds.size()) <= cutin_budget) best = rate;
        }
        base.c_deadair_per_s = best;
        return base;
    }
};

}  // namespace vt
