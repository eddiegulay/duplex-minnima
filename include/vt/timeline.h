// Voice activity timeline — two time-aligned activity lanes plus the floor.
//
// The representation is old and standard: ITU-T P.59 (1993) specifies two
// parallel on/off timelines for the two parties and names the derived joint
// states SINGLE TALK / DOUBLE TALK / MUTUAL SILENCE, explicitly for
// "loudspeaker telephones, echo control devices". We use its vocabulary rather
// than inventing any. See docs/TIMELINE.md and the vault note 06.
//
// THE DESIGN DECISION: three lanes, not two.
//
// The obvious implementation — two booleans — conflates two different objects.
// Raux & Eskenazi define the FSTTM's states in terms of "the participants'
// intentions and obligations... rather than the surface level observation of
// speech vs silence", and note that a state of USER "does not necessarily mean
// that the user is speaking, for example at pauses during a user utterance."
// So:
//
//   user lane    ESTIMATED    inference from a mic that also carries our echo
//   system lane  KNOWN        we generated it and counted the samples out
//   floor lane   AUTHORITATIVE the FSTTM's intention-level state
//
// The joint state is derived from the first two ONLY, and is deliberately kept
// separate from the floor so that disagreement between observation and
// intention stays visible instead of being silently resolved. A mid-utterance
// pause is MutualSilence while the floor is USER; a backchannel is DoubleTalk
// while the floor stays SYSTEM. Both are correct simultaneously.
//
// The asymmetry is typed into the structs rather than left as a convention,
// because it is load-bearing: "while the system knows whether its claiming the
// floor or not, it can only believe with some degree of uncertainty that the
// user does so."
//
// This layer decides nothing. The FSTTM keeps sole authority over the floor.

#pragma once

#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include "vt/core/config.h"
#include "vt/decide/fsttm.h"

namespace vt {

// ESTIMATED. Everything here is inference. Never promote it to fact.
struct UserActivity {
    bool speech = false;      // post-HMM VAD decision
    float p_speech = 0.0f;    // Sohn HMM posterior: the belief, kept as a belief
    float e_db = -120.0f;     // observed level
    float bar_db = 0.0f;      // the level it had to beat (eff. floor + threshold)
};

// KNOWN. We generated this audio and counted the samples out of the buffer.
struct SystemActivity {
    bool playing = false;
    uint32_t emitted = 0;     // exact samples emitted so far
    float gain = 1.0f;        // what we scaled our own output by
};

// NOT a lane. Instrumentation of the BOUNDARY between the two lanes: how well
// our own output is being removed from the microphone, and how much of what is
// left over cannot be explained by it. Recorded per hop because the reason
// barge-in was deaf for so long is that none of it was written down -- ERLE,
// coupling and the calibrated delay were printed once at startup and discarded
// (docs/BARGE-IN.md B0).
struct EchoState {
    float erle_db = 0.0f;         // broadband, what the linear filter achieved
    float coupling_db = 0.0f;     // how loud our output arrives at the mic
    float evidence_db = 0.0f;     // dB above the residual echo this room leaves
    float rho = 0.0f;             // normalized correlation with the echo estimate
    float duck_gain = 1.0f;       // what we are currently scaling our output by
};

// ITU-T P.59's joint states, derived from the two lanes above and nothing else.
enum class Joint : uint8_t { MutualSilence, UserOnly, SystemOnly, DoubleTalk };

inline const char* joint_name(Joint j) {
    switch (j) {
        case Joint::MutualSilence: return "mutual-silence";
        case Joint::UserOnly: return "user-only";
        case Joint::SystemOnly: return "system-only";
        case Joint::DoubleTalk: return "double-talk";
    }
    return "?";
}

inline Joint joint_of(bool user_speech, bool sys_playing) {
    if (user_speech && sys_playing) return Joint::DoubleTalk;
    if (user_speech) return Joint::UserOnly;
    if (sys_playing) return Joint::SystemOnly;
    return Joint::MutualSilence;
}

struct Tick {
    uint32_t hop = 0;
    UserActivity user;
    SystemActivity sys;
    EchoState echo;              // instrumentation, not a lane
    Floor floor = Floor::IDLE;   // authoritative, intention-level
    Joint joint = Joint::MutualSilence;   // derived, observation-level

    double t() const { return double(hop) * HOP_S; }
};

// ---------------------------------------------------------------------------
// Invariant violations: places where the two lanes contradict each other in a
// way that is a DEFECT rather than the ordinary intention/observation gap.
// ---------------------------------------------------------------------------

struct Violation {
    std::string kind;
    double t_start = 0.0;
    double t_end = 0.0;
    double dur() const { return t_end - t_start; }
};

class Timeline {
public:
    // Sustained-violation threshold. One or two hops of "the floor says SYSTEM
    // but nothing is playing" is NORMAL: the floor is grabbed inside
    // TurnEngine::push, and the session queues the audio a few lines later when
    // it handles the event. Anything lasting past this is the real defect --
    // the `_resync_speak_until` class of bug, where a 53 s reply reported
    // system_done after 9 ms because speak_until collapsed to now.
    static constexpr int SUSTAINED_HOPS = 20;   // 200 ms

    explicit Timeline(size_t ring_hops = 3000) : ring_cap_(ring_hops) {}
    ~Timeline() { close(); }

    void push(const Tick& tk) {
        all_.push_back(tk);
        ring_.push_back(tk);
        if (ring_.size() > ring_cap_) ring_.pop_front();
        if (sink_) write_row_(tk);
    }

    const std::vector<Tick>& all() const { return all_; }
    const std::deque<Tick>& recent() const { return ring_; }
    size_t size() const { return all_.size(); }
    double duration() const { return double(all_.size()) * HOP_S; }

    // -- streaming sink (TSV: compact, greppable, loads into anything) -------

    bool open(const std::string& path) {
        sink_ = std::fopen(path.c_str(), "w");
        if (!sink_) return false;
        std::fprintf(sink_,
                     "hop\tt\tu_speech\tu_p\tu_e_db\tu_bar_db\t"
                     "s_playing\ts_emitted\ts_gain\t"
                     "erle_db\tcoupling_db\tevidence_db\trho\tduck\t"
                     "floor\tjoint\n");
        return true;
    }

    void close() {
        if (sink_) {
            std::fclose(sink_);
            sink_ = nullptr;
        }
    }

    // -- invariants ---------------------------------------------------------

    std::vector<Violation> check() const {
        std::vector<Violation> out;
        scan_(out, "floor SYSTEM but nothing playing",
              [](const Tick& t) {
                  return (t.floor == Floor::SYSTEM || t.floor == Floor::BOTH_S) &&
                         !t.sys.playing;
              });
        scan_(out, "playback stalled while holding floor",
              [this](const Tick& t) {
                  if (t.floor != Floor::SYSTEM && t.floor != Floor::BOTH_S)
                      return false;
                  if (!t.sys.playing) return false;
                  return t.hop > 0 && all_[t.hop - 1].sys.playing &&
                         all_[t.hop - 1].sys.emitted == t.sys.emitted;
              });
        scan_(out, "overlap before anyone has held the floor",
              [](const Tick& t) {
                  return t.joint == Joint::DoubleTalk && t.floor == Floor::IDLE;
              });
        return out;
    }

private:
    void write_row_(const Tick& t) const {
        std::fprintf(sink_,
                     "%u\t%.3f\t%d\t%.3f\t%.1f\t%.1f\t%d\t%u\t%.2f\t"
                     "%.1f\t%.1f\t%.1f\t%.3f\t%.2f\t%s\t%s\n",
                     t.hop, t.t(), int(t.user.speech), t.user.p_speech,
                     t.user.e_db, t.user.bar_db, int(t.sys.playing),
                     t.sys.emitted, t.sys.gain, t.echo.erle_db,
                     t.echo.coupling_db, t.echo.evidence_db, t.echo.rho,
                     t.echo.duck_gain, floor_name(t.floor), joint_name(t.joint));
    }

    // collect maximal runs where `pred` holds for at least SUSTAINED_HOPS
    template <typename Pred>
    void scan_(std::vector<Violation>& out, const char* kind, Pred pred) const {
        size_t run_start = 0;
        bool in_run = false;
        for (size_t i = 0; i <= all_.size(); ++i) {
            bool hit = i < all_.size() && pred(all_[i]);
            if (hit && !in_run) {
                in_run = true;
                run_start = i;
            } else if (!hit && in_run) {
                in_run = false;
                if (i - run_start >= size_t(SUSTAINED_HOPS))
                    out.push_back({kind, all_[run_start].t(), all_[i - 1].t()});
            }
        }
    }

    std::vector<Tick> all_;
    std::deque<Tick> ring_;
    size_t ring_cap_;
    std::FILE* sink_ = nullptr;
};

}  // namespace vt
