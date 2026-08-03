// The responder — rule-based, no LLM, no ASR, and deliberately not clever.
// The research question is whether TURN-TAKING works without models; what gets
// said is irrelevant to that. The interface is the point:
//
//     reply(turn)      -> what to say, or nullopt to decline the floor
//     backchannel()    -> what to say when the timing rule says "nod now"
//     truncate(...)    -> the user cut us off; record what they actually heard
//
// An LLM drops in behind exactly this signature later — and would receive
// pred_grab_ms early enough to start generating before the turn even ends.
//
// What it can and cannot react to is the honest shape of a DSP-only system:
// there is no ASR, so the agent never knows WHAT you said, only HOW you said
// it — how long you spoke, how many turn-yielding cues you ended on, and
// whether you cut it off last time. That is the position a human listener is
// in on a bad phone line, and the replies are written for it: attentive-
// listener responses that stay plausible without knowing the words. Reply
// length is chosen from turn shape, because in a real conversation a two-
// second remark gets an acknowledgement and a long one gets a considered
// answer — and because a long answer is the thing you need in order to
// practise interrupting.

#pragma once

#include <optional>
#include <string>
#include <vector>

namespace vt {

// Everything the DSP layer knows about the turn that just ended.
// Note what is absent: words.
struct TurnSummary {
    int index = 0;
    double speech_s = 0.0;
    int cues = 0;
    double p0 = 0.0;
    int grab_latency_ms = 0;
    bool interrupted_us = false;    // did the user cut US off last time?
    int heard_ms = 0;               // how much of our last line they heard
};

class Agent {
public:
    std::optional<std::string> reply(const TurnSummary& t) {
        if (t.interrupted_us) {
            // They cut us off. How much they heard changes what is natural to
            // say: cut off early means they had something urgent, cut off near
            // the end means we had simply gone on too long.
            return say_(heard_frac_ < 0.5 ? pick_(YIELD_EARLY, i_yield_)
                                          : pick_(YIELD_LATE, i_yield_));
        }
        if (t.speech_s < 1.2) return say_(pick_(SHORT, i_short_));
        if (t.speech_s > 6.0 || t.cues >= 4) return say_(pick_(LONG, i_long_));
        return say_(pick_(MEDIUM, i_medium_));
    }

    // A backchannel is NOT a floor transfer — it is mixed in while they keep
    // talking. Routed through the agent because whether to make a noise at all
    // is the agent's business.
    std::optional<std::string> backchannel() { return "mm hm"; }

    // The user cut us off. A system that mis-remembers what it said degrades
    // every later turn: it will refer back to sentences the user never heard.
    void truncate(int spoken_ms, int total_ms) {
        heard_ms = spoken_ms;
        heard_frac_ = total_ms > 0 ? double(spoken_ms) / total_ms : 0.0;
    }

    // Everything it can say, pre-rendered at startup so synthesis never stalls
    // the engine thread mid-conversation.
    std::vector<std::string> prerender() const {
        std::vector<std::string> out;
        for (const Bank* bank : {&SHORT, &MEDIUM, &LONG, &YIELD_EARLY, &YIELD_LATE})
            out.insert(out.end(), bank->begin(), bank->end());
        out.push_back("mm hm");
        return out;
    }

    std::string last_line;
    int heard_ms = 0;

private:
    using Bank = std::vector<std::string>;

    // Deterministic rotation rather than a random pick: the same audio must
    // produce the same session, or --replay stops being a debugging tool.
    static const std::string& pick_(const Bank& b, size_t& i) {
        return b[i++ % b.size()];
    }

    std::string say_(const std::string& text) {
        last_line = text;
        return text;
    }

    // --- what it can say. No line assumes knowledge of the words spoken. ---

    // A remark, not a story: acknowledge and hand the floor straight back.
    inline static const Bank SHORT = {
        "Right, got it.",
        "Okay, that makes sense.",
        "Mm, understood.",
        "Sure, I'm with you.",
    };

    // A normal turn: acknowledge, then invite them to continue.
    inline static const Bank MEDIUM = {
        "Okay, I follow you. What happened after that?",
        "That makes sense to me. Tell me more whenever you're ready.",
        "I see what you mean. Go on, I'm listening.",
        "Right. And how are you thinking about it now?",
    };

    // A long or clearly finished turn earns a considered answer. These are
    // long on purpose: a long answer is what you need in order to practise
    // interrupting, and interrupting is half of what this system is for.
    inline static const Bank LONG = {
        "That's interesting, and I want to be sure I'm following the whole "
        "thread properly rather than just the last part of it, so take your "
        "time. And stop me at any point if I've drifted off course, because I "
        "would much rather be corrected early than carry on confidently in the "
        "wrong direction for another minute.",
        "Okay. I think the useful thing here is to slow down and take it one "
        "piece at a time, because when something has this many moving parts "
        "it's easy to agree on the summary and then find that we each had a "
        "different picture in our heads the whole time. So tell me where you "
        "would like to start, and I'll follow you from there.",
        "I hear you, and I don't want to give you a glib answer to something "
        "you have clearly thought about for a while. This is exactly the kind "
        "of thing where the first answer is usually wrong and the second one "
        "is usually worth waiting for, so push back on any of this. I'll stop "
        "as soon as you start.",
    };

    // Cut off early: they had something urgent. Get out of the way.
    inline static const Bank YIELD_EARLY = {
        "Sorry, go ahead.",
        "You first.",
        "Go on, I'm listening.",
    };

    // Cut off near the end: we had simply gone on too long.
    inline static const Bank YIELD_LATE = {
        "Okay, I'll stop there.",
        "Fair enough, your turn.",
    };

    size_t i_short_ = 0, i_medium_ = 0, i_long_ = 0, i_yield_ = 0;
    double heard_frac_ = 0.0;
};

}  // namespace vt
