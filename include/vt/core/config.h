// Configuration tree. Every constant traces to a citation in the research
// notes (PLAN.md §3/§6) or to a measurement made on the Python reference build
// (PLAN.md §4). Nothing is hand-tuned without provenance; a changed value
// belongs in PLAN.md §6 with a reason.

#pragma once

#include <string>

namespace vt {

// -- audio framing: matches every constant in the research notes -------------
constexpr int SR = 16000;
constexpr int FRAME_N = 320;   // 20 ms
constexpr int HOP_N = 160;     // 10 ms
constexpr double HOP_S = double(HOP_N) / SR;

struct AudioCfg {
    int input_device = -1;      // -1 = system default
    int output_device = -1;
    double ring_seconds = 30.0;
};

// Port of the Python VadCfg (itself a port of dsp_turntaker.Config).
// Do not retune without a labelled corpus.
struct VadCfg {
    // frame decision
    double snr_thresh_quiet_db = 8.0;   // AMR-style level-dependent threshold
    double snr_thresh_noisy_db = 4.0;
    double noisy_floor_db = -45.0;
    double quiet_floor_db = -70.0;
    double periodicity_thresh = 0.40;   // normalised autocorrelation peak
    double periodicity_snr_db = 2.0;
    double highband_snr_db = 6.0;       // unvoiced-onset rule
    double zcr_sigma = 2.0;

    // Sohn HMM hangover
    double mean_silence_s = 0.05;
    double mean_talkspurt_s = 0.15;
    double hmm_p_thresh = 0.90;

    // noise floor
    int floor_window = 150;
    double floor_init_db = -70.0;
    int warmup_frames = 32;             // G.729B cold-start calibration (320 ms)
    double floor_clamp_db = 10.0;       // G.729B MinE drift clamp (deaf)
    double deaf_clamp_db = 25.0;        // mirror clamp (stuck ON)

    // segment state machine
    double preroll_ms = 300.0;          // retroactive start; fixes front-end clipping
    int arm_frames = 3;
    double min_utterance_ms = 150.0;    // kills clicks, coughs, door slams
    double hangover_ms = 150.0;         // protects stop closures & fricatives
    double ipu_gap_ms = 50.0;

    // barge-in
    double bargein_snr_bump_db = 8.0;   // fallback ladder when no echo prediction
    double bargein_confirm_ms = 200.0;
    double echo_margin_db = 6.0;        // bar above the predicted echo level
    // First rung of the ladder (docs/BARGE-IN.md §2.1): enough evidence to duck,
    // which is reversible, not enough to stop, which is not. Deliberately far
    // below bargein_confirm_ms -- the whole point of ducking on suspicion is
    // that it buys the SNR the confirmation needs.
    double bargein_suspect_ms = 60.0;

    // Ward & Tsukahara backchannel rule (English parameters)
    double bc_pitch_pct = 26.0;
    double bc_low_pitch_ms = 110.0;
    double bc_after_speech_ms = 700.0;
    double bc_refractory_ms = 800.0;
    double bc_delay_ms = 700.0;

    // F0
    double f0_min = 70.0;
    double f0_max = 400.0;
    double yin_thresh = 0.15;

    // prosodic cue firing threshold (z-score)
    double cue_z = 0.25;
};

// Raux & Eskenazi 2009 cost policy, note 04 §6 defaults.
struct PolicyCfg {
    double C_cutin = 5000.0;
    double c_deadair_per_s = 3000.0;
    double mu_pause_s = 0.55;           // Heldner & Edlund 2010; refit per language
    double p0_lo = 0.15;
    double p0_hi = 0.85;
    double min_grab_s = 0.20;           // human reaction floor
    double reprompt_s = 8.0;

    // -- releasing the floor: the same cost decision, mirrored ---------------
    //
    // The promotion bar used to be a declared 450 ms (note 04 §2.3). It is now
    // the crossing point of the same two curves the grab decision uses, with
    // the roles of the costs swapped (docs/BARGE-IN.md §2.2):
    //
    //   survival   S(tau)      = exp(-tau / mu_backchannel)   a burst that is
    //                            merely a backchannel is short and dies
    //   posterior  P(interrupt)= p0 / (p0 + (1-p0)*S(tau))
    //   threshold  P*(tau)     = C_falsestop / (C_falsestop + c_talkover*tau)
    //   STOP when  tau >= min_stop_s  and  P(interrupt) > P*(tau)
    //
    // At a neutral prior these defaults cross at 0.43 s, so the published
    // 450 ms constant is RECOVERED rather than replaced -- and it now moves
    // with the evidence: ~0.25 s when the detector is confident, ~0.7 s when it
    // is not. That gradation is the whole reason for making it a policy.
    double C_falsestop = 5000.0;        // stopping when they were not interrupting
    double c_talkover_per_s = 3000.0;   // per second of talking over someone who is
    double mu_backchannel_s = 0.30;     // burst-duration scale; refit from the timeline
    // Evidence, in dB above the residual echo this room has been observed to
    // leave behind (sense/bargein.h). Not a level. The bar is also what the
    // frame VAD uses to call speech while we are talking -- one source of
    // truth, so the detector and the policy cannot disagree about what counts.
    double evidence_bar_db = 3.0;
    double evidence_hi_db = 12.0;       // evidence at which the prior saturates
    double p_int_lo = 0.15;             // prior at the bar: wait longer
    double p_int_hi = 0.50;             // NEUTRAL, not confident. See
                                        // CostPolicy::interrupt_prior.
    // Never release on less than this, whatever the evidence says. The
    // evidence statistic measures how much of what is in the microphone our own
    // output cannot explain -- which is loudness relative to the echo, not
    // intent. A loud "mm-hm" scores as highly as "no, wait", so letting a
    // confident prior release at 170 ms would cut the agent off mid-word on an
    // emphatic backchannel. Note 04 §2.3 already states the limitation this
    // guards: duration is the only discriminator available without semantics,
    // so the floor has to sit inside the duration range where backchannels
    // live, not below it. Mirrors min_grab_s, which exists for the same reason
    // on the other side of the conversation.
    double min_stop_s = 0.25;
    // Strom & Seneff (ICSLP 2000) Strategy I: if a suspected barge-in has not
    // been confirmed within this long, restore the volume. Their number.
    double duck_restore_s = 1.0;
};

struct AecCfg {
    bool enabled = true;
    // 1120 taps (K=7 partitions x 160) = 70 ms of tail AFTER the measured delay
    // is compensated. Without compensation the echo arrives outside the filter's
    // reach entirely (measured: 117 ms round trip on a MacBook).
    int taps = 1120;
    // Measured for THIS implementation on real recorded speech: the raw step
    // peaks near 0.15 and diverges past ~0.3 (see Aec::MU_SCALE). 0.1 sits at
    // 2/3 of the peak with a 3x margin from divergence.
    double mu = 0.1;
    double delta = 1e-6;
    double dt_hold_ms = 200.0;          // adaptation freeze after double-talk
    double calibrated_delay_ms = 0.0;   // measured by the startup chirp
    // Undershoot the measured delay: a causal FIR can only look backwards, so
    // over-compensating puts the echo before its reach. Measured: 100 ms
    // compensation gave 15 dB ERLE, 117 ms (the true lag) gave 4 dB.
    double delay_margin_ms = 10.0;
    // There is no half-duplex option. The microphone stays open while the
    // system speaks, always; overlap is resolved by cancelling the echo, never
    // by muting the mic. See the callback in audio.h.
    // Extra dB demanded of a barge-in while the canceller is cold, scaled away
    // as ERLE improves. Sized for open laptop speakers; 0 on a headset.
    double guard_max_db = 18.0;

    // -- residual echo suppressor (docs/BARGE-IN.md B5) ----------------------
    // The fourth stage of note 03 §2.1's five, and the one this hardware most
    // needs: measured coherence says the echo is 98.9% linear at 1.5-3 kHz and
    // 27% linear below 300 Hz, so the linear filter alone tops out around 6 dB
    // broadband no matter how good it gets.
    bool res_enabled = true;
    double res_min_gain = 0.1;          // -20 dB, the deepest cut allowed
    double res_overshoot = 1.0;         // scale on the subtracted residual estimate
    double res_comfort_db = -6.0;       // comfort noise, relative to the room floor
                                        // (note 03: full suppression sounds dead)

    // -- ducking (docs/BARGE-IN.md B2) ---------------------------------------
    double duck_db = 12.0;              // attenuation applied on suspicion
    double duck_ramp_ms = 20.0;         // a step would click, and a click is
                                        // broadband energy into our own detector
};

struct AgentCfg {
    std::string voice = "Samantha";
    int rate_wpm = 180;
    bool enabled = true;                // false = listen only, never take the floor
    // Output gain, applied exactly once to everything the agent says. The echo
    // a barge-in must beat scales with this dB-for-dB: turning the agent down
    // is the single most effective barge-in win without headphones.
    double playback_gain = 0.5;
};

struct Cfg {
    AudioCfg audio;
    VadCfg vad;
    PolicyCfg policy;
    AecCfg aec;
    AgentCfg agent;
};

}  // namespace vt
