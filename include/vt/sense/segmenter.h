// Segment state machine: frames -> IPUs.
//
//   SILENCE --arm(3)--> SPEECH --no speech--> HANGOVER --150 ms--> PENDING
//       ^                  ^                     |                    |
//       |                  +---- speech ---------+     speech resumed |
//       +---------- end of turn / too short --------- (a hesitation) -+
//
// Four constants, four distinct jobs: arm (3 frames) keeps keyboard clicks
// from starting turns; pre-roll (300 ms, retroactive) fixes front-end clipping
// of the word-initial /s/; hangover (150 ms) keeps "computer" one word across
// its stop closure; min-utterance (150 ms) kills clicks and coughs.
//
// This class deliberately does NOT decide how long to wait in PENDING — that
// is the cost policy's job. It only reports that a pause began and how long it
// has run.
//
// Two starts are kept (PLAN.md §4 #1): `ipu_start` is pre-roll adjusted (for
// labels and prosody windows); `detect_start` is when the arming frames fired
// (for the min-utterance test). The reference implementation tested duration
// against the pre-roll-adjusted start, so a 7 ms click measured as 337 ms and
// the rule never fired.

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "vt/core/config.h"

namespace vt {

enum class SegState { SILENCE, SPEECH, HANGOVER, PENDING };

inline const char* seg_state_name(SegState s) {
    switch (s) {
        case SegState::SILENCE: return "SILENCE";
        case SegState::SPEECH: return "SPEECH";
        case SegState::HANGOVER: return "HANGOVER";
        case SegState::PENDING: return "PENDING";
    }
    return "?";
}

struct SegEvent {
    enum Kind { SpeechStart, IpuEnd, Hesitation, Discarded } kind;
    double t = 0.0;
    double ipu_start = 0.0;
    double ipu_end = 0.0;
    double waited_s = 0.0;
    int turn = 0;
};

class Segmenter {
public:
    Segmenter(const VadCfg& cfg, double hop_s = HOP_S)
        : cfg_(cfg), hop_s_(hop_s) {}

    SegState state = SegState::SILENCE;
    double t = 0.0;
    double speech_run = 0.0;     // continuous speech, for the backchannel rule
    double ipu_start = 0.0;      // pre-roll adjusted: labels and prosody
    double detect_start = 0.0;   // when arming fired: the duration test
    int turn_index = 0;
    double turn_speech_s = 0.0;

    bool talking() const {
        return state == SegState::SPEECH || state == SegState::HANGOVER;
    }

    // elapsed silence since the last IPU ended (tau), 0 when talking
    double pause_s() const {
        return state == SegState::PENDING ? t - hang_from_ : 0.0;
    }

    std::vector<SegEvent> step(double now, bool speech) {
        const VadCfg& cfg = cfg_;
        t = now;
        std::vector<SegEvent> out;

        if (speech) {
            speech_run += hop_s_;
            silence_run_ = 0.0;
            ++arm_;
        } else {
            silence_run_ += hop_s_;
            arm_ = 0;
            if (silence_run_ > cfg.hangover_ms / 1000.0) speech_run = 0.0;
        }

        switch (state) {
            case SegState::SILENCE:
                if (arm_ >= cfg.arm_frames) {
                    // retroactive start: back off the arming frames AND the pre-roll
                    double onset = std::max(0.0, now - arm_ * hop_s_);
                    double start = std::max(0.0, onset - cfg.preroll_ms / 1000.0);
                    ipu_start = start;
                    detect_start = onset;
                    ++turn_index;
                    turn_speech_s = 0.0;
                    state = SegState::SPEECH;
                    out.push_back({SegEvent::SpeechStart, now, start, 0.0, 0.0,
                                   turn_index});
                }
                break;

            case SegState::SPEECH:
                turn_speech_s += hop_s_;
                if (!speech) {
                    state = SegState::HANGOVER;
                    hang_from_ = now;
                }
                break;

            case SegState::HANGOVER:
                if (speech) {
                    state = SegState::SPEECH;
                } else if (now - hang_from_ >= cfg.hangover_ms / 1000.0) {
                    double ipu_end = hang_from_;
                    // measured against the DETECTED onset, not the pre-roll-
                    // adjusted one: otherwise the pre-roll satisfies the minimum
                    if (ipu_end - detect_start >= cfg.min_utterance_ms / 1000.0) {
                        state = SegState::PENDING;
                        out.push_back({SegEvent::IpuEnd, ipu_end, ipu_start,
                                       ipu_end, 0.0, turn_index});
                    } else {
                        state = SegState::SILENCE;          // click / cough
                        --turn_index;
                        out.push_back({SegEvent::Discarded, now, ipu_start,
                                       ipu_end, 0.0, turn_index});
                    }
                }
                break;

            case SegState::PENDING:
                if (speech) {
                    double waited = now - hang_from_;
                    out.push_back({SegEvent::Hesitation, now, hang_from_, now,
                                   waited, turn_index});
                    state = SegState::SPEECH;
                    ipu_start = now;               // the next IPU starts here
                    detect_start = now;
                }
                break;
        }
        return out;
    }

    // called by the decision layer when it has grabbed the floor
    void end_turn() {
        state = SegState::SILENCE;
        arm_ = 0;
    }

private:
    const VadCfg& cfg_;
    double hop_s_;
    int arm_ = 0;
    double silence_run_ = 0.0;
    double hang_from_ = 0.0;
};

}  // namespace vt
