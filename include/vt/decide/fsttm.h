// FSTTM floor management — the six-state conversational floor.
//
//   IDLE     nobody has spoken yet
//   USER     the user holds the floor
//   FREE_U   silence after a user IPU   <- the grab decision runs here
//   SYSTEM   the system holds the floor (TTS playing)
//   BOTH_S   overlap while the system held the floor — classify and resolve
//   FREE_S   the system finished; waiting for the user
//
// The barge-in ladder has three rungs, ordered by what it costs to be wrong
// (Ström & Seneff, ICSLP 2000, Strategy I; docs/BARGE-IN.md §2.1):
//
//   60 ms   barge_suspect -> DUCK 12 dB. Cheap and reversible, and it RAISES
//           the near-end SNR by 12 dB, which is how the next rung gets the
//           evidence it needs. Restored after 1000 ms if nothing confirms.
//   200 ms  barge_in      -> BOTH_S. Classification begins.
//   cost    interruption  -> stop, truncate at spoken_ms. Expensive, final.
//
// That last rung used to be a declared 450 ms. It is now the crossing of the
// cost curves in policy.h: ~0.25 s when the detector is confident, ~0.43 s at a
// neutral prior (which is where the old constant came from), ~0.7 s when the
// evidence is weak. The constant was not wrong -- it was one point on a curve.
//
// The reason for ducking rather than waiting is circular otherwise: confirming
// a barge-in needs SNR, and the only knob that produces SNR is the output we
// were trying to decide whether to stop. Ducking breaks the circle by making
// the first move reversible.
//
// Honest limitation, unchanged: "no— wait— stop" looks exactly like a
// backchannel for its first few hundred ms; duration and acoustic evidence are
// the only discriminators available without semantics. What has changed is that
// the agent is 12 dB quieter while that plays out.
//
// The truncation payload matters more than the classification: a system that
// mis-remembers what it said degrades every later turn. spoken_ms is emitted
// on every release so the dialogue layer can cut its own transcript there.

#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

#include "vt/core/event.h"
#include "vt/decide/policy.h"

namespace vt {

enum class Floor { IDLE, USER, FREE_U, SYSTEM, BOTH_S, FREE_S };

inline const char* floor_name(Floor f) {
    switch (f) {
        case Floor::IDLE: return "IDLE";
        case Floor::USER: return "USER";
        case Floor::FREE_U: return "FREE_U";
        case Floor::SYSTEM: return "SYSTEM";
        case Floor::BOTH_S: return "BOTH_S";
        case Floor::FREE_S: return "FREE_S";
    }
    return "?";
}

class Fsttm {
public:
    // on_speak: () -> duration the system intends to speak, or nullopt to
    // decline the floor. on_stop: (spoken_s) -> void, released mid-utterance.
    using OnSpeak = std::function<std::optional<double>()>;
    using OnStop = std::function<void(double)>;
    // Attenuate our own output to `gain` (1.0 = normal). Nothing else about the
    // utterance changes: it keeps playing, and it can be restored.
    using OnDuck = std::function<void(double)>;

    Fsttm(CostPolicy& policy, OnSpeak on_speak = nullptr, OnStop on_stop = nullptr,
          OnDuck on_duck = nullptr)
        : policy_(policy), on_speak_(std::move(on_speak)),
          on_stop_(std::move(on_stop)), on_duck_(std::move(on_duck)) {}

    Floor state = Floor::IDLE;
    double p0 = 0.0;
    int cues = 0;
    double speak_started = 0.0;
    double speak_until = 0.0;      // resynced from the playback buffer each hop
    double last_pred_grab_s = 0.0;
    int turn_index = 0;

    // Written by the engine each hop: the barge-in detector's evidence, in dB
    // above the residual echo this room leaves behind (sense/bargein.h).
    double evidence_db = 0.0;
    double duck_gain = 1.0;        // what our output is currently scaled by
    double p_int = 0.0;            // prior that the burst in progress is an
                                   // interruption; telemetry for the UI
    double last_pred_stop_s = 0.0;

    // -- event-driven half ---------------------------------------------------

    void on_event(const Event& e, double now, std::vector<Event>& out) {
        if (e.kind == "speech_start") {
            if (state == Floor::IDLE || state == Floor::FREE_S) {
                state = Floor::USER;
                turn_index = int(e.get("turn", turn_index + 1));
            } else if (state == Floor::FREE_U) {
                out.push_back({"avoided_cutin", now,
                               {{"waited_ms", ms_(now - free_since_)}}});
                state = Floor::USER;
            }

        } else if (e.kind == "hesitation" && state == Floor::FREE_U) {
            out.push_back({"avoided_cutin", now,
                           {{"waited_ms", e.get("waited_ms")}}});
            state = Floor::USER;

        } else if (e.kind == "ipu_end" && state == Floor::USER) {
            cues = int(e.get("cues"));
            p0 = policy_.prior(cues);
            free_since_ = e.t;               // silence began at the IPU end
            state = Floor::FREE_U;
            last_pred_grab_s = policy_.grab_latency(p0);
            out.push_back({"ipu_end", e.t,
                           {{"cues", double(cues)},
                            {"p0", p0},
                            {"pred_grab_ms", ms_(last_pred_grab_s)}}});

        } else if (e.kind == "barge_suspect" &&
                   (state == Floor::SYSTEM || state == Floor::BOTH_S)) {
            // Rung one. Cheap enough to pull on suspicion, and the SNR it buys
            // is what makes rung two decidable at all.
            if (!ducked_) {
                ducked_ = true;
                duck_since_ = now;
                duck_gain = duck_target_;
                if (on_duck_) on_duck_(duck_gain);
                out.push_back({"duck", now,
                               {{"gain", duck_gain},
                                {"evidence_db", e.get("evidence_db")}}});
            }

        } else if (e.kind == "barge_in" && state == Floor::SYSTEM) {
            state = Floor::BOTH_S;
            barge_onset_ = e.get("onset_t", e.t);
            evidence_peak_ = e.get("evidence_db");
            last_pred_stop_s =
                policy_.stop_latency(policy_.interrupt_prior(evidence_peak_));

        } else if (e.kind == "backchannel" && state == Floor::USER) {
            // a backchannel is NOT a floor transfer: we stay in USER
            out.push_back({"backchannel_given", e.t, {}});
        }
    }

    // -- continuous half (must run once per hop, never per audio block) ------

    void tick(double now, bool talking, std::vector<Event>& out) {
        const PolicyCfg& pc = policy_.cfg;

        if (state == Floor::FREE_U) {
            double tau = now - free_since_;
            if (talking) {
                out.push_back({"avoided_cutin", now, {{"waited_ms", ms_(tau)}}});
                state = Floor::USER;
            } else if (policy_.should_grab(p0, tau)) {
                grab_(now, tau, out);
            }

        } else if (state == Floor::SYSTEM) {
            restore_if_stale_(now, pc, out);
            if (now >= speak_until) {
                state = Floor::FREE_S;
                free_s_since_ = now;
                unduck_(now, "done", out);
                out.push_back({"system_done", now,
                               {{"spoken_ms", ms_(now - speak_started)}}});
            }

        } else if (state == Floor::BOTH_S) {
            double total = now - barge_onset_;
            // The prior tracks the strongest evidence seen during the burst,
            // not the instantaneous value: an interruption is not less real
            // because the speaker drew breath, and the peak is what the whole
            // burst has to say about intent.
            evidence_peak_ = std::max(evidence_peak_, evidence_db);
            p_int = policy_.interrupt_prior(evidence_peak_);
            restore_if_stale_(now, pc, out);
            if (talking && policy_.should_stop(p_int, total)) {
                release_(now, out);            // the costs crossed
            } else if (!talking && evidence_db <= pc.evidence_bar_db) {
                // The burst died AND the evidence fell back to the room's own
                // residual echo. Requiring both is hysteresis: `talking` alone
                // flips on the segmenter's hangover boundary, and a decision
                // that chatters would chatter the output gain with it.
                out.push_back({"backchannel_heard", now,
                               {{"burst_ms", ms_(total)},
                                {"p_int", p_int}}});
                unduck_(now, "burst_ended", out);
                state = Floor::SYSTEM;
            } else if (now >= speak_until) {
                // we finished speaking while they were still going
                state = Floor::USER;
                unduck_(now, "done", out);
                out.push_back({"system_done", now,
                               {{"spoken_ms", ms_(now - speak_started)}}});
            }

        } else if (state == Floor::FREE_S) {
            if (talking) {
                state = Floor::USER;
            } else if (pc.reprompt_s > 0 && now - free_s_since_ >= pc.reprompt_s) {
                free_s_since_ = now;
                out.push_back({"reprompt", now, {}});
            }
        }
    }

    bool system_holds_floor() const {
        return state == Floor::SYSTEM || state == Floor::BOTH_S;
    }

    double tau(double now) const {
        return state == Floor::FREE_U ? now - free_since_ : 0.0;
    }

    // Set by the session from cfg.aec.duck_db. Kept here rather than reached
    // for, so the FSTTM stays a pure function of its inputs.
    void set_duck_depth(double gain) { duck_target_ = gain; }

private:
    static double ms_(double s) { return double(int(s * 1000.0)); }

    void unduck_(double now, const char* why, std::vector<Event>& out) {
        if (!ducked_) return;
        ducked_ = false;
        duck_gain = 1.0;
        if (on_duck_) on_duck_(1.0);
        out.push_back({"unduck", now, {{"held_s", now - duck_since_}}, why});
    }

    // Ström & Seneff Strategy I: a suspicion that has not been confirmed within
    // duck_restore_s is a false alarm, and a false alarm should cost a dip, not
    // an utterance. Their timeout, their number.
    void restore_if_stale_(double now, const PolicyCfg& pc,
                           std::vector<Event>& out) {
        if (ducked_ && now - duck_since_ >= pc.duck_restore_s)
            unduck_(now, "timeout", out);
    }

    void grab_(double now, double latency, std::vector<Event>& out) {
        std::optional<double> dur = on_speak_ ? on_speak_() : std::optional<double>(2.0);
        if (!dur) {                            // the agent declined to respond
            state = Floor::FREE_S;
            free_s_since_ = now;
            return;
        }
        state = Floor::SYSTEM;
        speak_started = now;
        speak_until = now + *dur;
        out.push_back({"floor_grab", now,
                       {{"latency_ms", ms_(latency)},
                        {"cues", double(cues)},
                        {"p0", p0},
                        {"tts_s", *dur},
                        {"turn", double(turn_index)}}});
    }

    void release_(double now, std::vector<Event>& out) {
        double spoken = now - speak_started;
        ducked_ = false;                       // cancel() resets the gain
        duck_gain = 1.0;
        if (on_stop_) on_stop_(spoken);
        state = Floor::USER;
        out.push_back({"interruption", now,
                       {{"spoken_ms", ms_(spoken)},
                        {"truncate_at_ms", ms_(spoken)},
                        {"waited_ms", ms_(now - barge_onset_)},
                        {"p_int", p_int},
                        {"evidence_db", evidence_peak_}}});
    }

    CostPolicy& policy_;
    OnSpeak on_speak_;
    OnStop on_stop_;
    OnDuck on_duck_;
    double free_since_ = 0.0;
    double barge_onset_ = 0.0;
    double free_s_since_ = 0.0;
    double duck_since_ = 0.0;
    double duck_target_ = 0.25;            // -12 dB; overwritten from AecCfg
    double evidence_peak_ = 0.0;
    bool ducked_ = false;
};

}  // namespace vt
