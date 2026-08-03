// TurnEngine — the one object the outside world talks to.
//
//   audio in -> Sensor (SENSE + DESCRIBE) -> Fsttm (DECIDE) -> events out
//
// Pure: no threads, no I/O, no wall-clock. Time is derived from the sample
// count, so replaying a WAV reproduces the live log exactly — every bug seen
// live can be reproduced and unit-tested from the recording the session wrote.
//
// The decision runs once per 10 ms hop regardless of the pushed block size.
// Batching it per push() would silently make the grab decision's time
// resolution the block size, and offline replay would disagree with the live
// run (found by test on the reference build; pinned by the chunk-size-
// invariance test here).

#pragma once

#include <cmath>
#include <functional>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/event.h"
#include "vt/decide/fsttm.h"
#include "vt/decide/policy.h"
#include "vt/describe/backchannel.h"
#include "vt/describe/prosody.h"
#include "vt/sense/biquad.h"
#include "vt/sense/features.h"
#include "vt/sense/frame_vad.h"
#include "vt/sense/segmenter.h"

namespace vt {

// SENSE + DESCRIBE facade: audio in, events out. Emits, never decides.
class Sensor {
public:
    explicit Sensor(const Cfg& cfg)
        : vad(cfg.vad), seg(cfg.vad), prosody(cfg.vad), cfg_(cfg),
          hp_(Biquad::highpass(80.0)), bc_(cfg.vad) {}

    double t = 0.0;
    FrameVad vad;
    Segmenter seg;
    ProsodyTracker prosody;
    FrameDecision last;                 // telemetry for the UI

    void set_system_speaking(bool s) {
        system_speaking_ = s;
        vad.set_system_speaking(s);
        bargein_run_ = 0.0;
        suspected_ = confirmed_ = false;
    }

    // Feed audio of any size; calls step(t, events) once per 10 ms hop.
    template <typename Step>
    void frames(const float* samples, size_t n, Step&& step) {
        const VadCfg& cfg = cfg_.vad;

        size_t old = tail_.size();
        tail_.resize(old + n);
        hp_.process(samples, tail_.data() + old, n);

        size_t pos = 0;
        std::vector<Event> out;
        while (pos + FRAME_N <= tail_.size()) {
            out.clear();
            const double* frame = tail_.data() + pos;
            pos += HOP_N;
            t += HOP_S;

            FrameDecision d = vad(frame, seg.talking());
            last = d;
            prosody.push_frame(t, d.f0, d.e_full_db, d.acf_peak);

            // Barge-in: separate path, its own instrument, runs only while we
            // talk. Two rungs, because they cost different amounts to be wrong
            // about (docs/BARGE-IN.md §2.1): `barge_suspect` ducks, which is
            // reversible; `barge_in` opens BOTH_S, where the release decision
            // runs.
            //
            // bargein_run_ is a BURST LENGTH, so it decays. It used to only
            // ever grow -- the non-speech branch was max(run, 0), which
            // preserves the accumulated value -- making it the cumulative count
            // of speech hops since the utterance began. Twenty scattered
            // single-hop false positives anywhere in a three-second utterance
            // would confirm a "200 ms burst" that never happened. Harmless
            // while the old level bar was 20 dB too high for anything to reach
            // it; the dominant false-trigger source the moment it is not.
            if (system_speaking_) {
                if (d.speech) {
                    bargein_run_ += HOP_S;
                    if (!suspected_ &&
                        bargein_run_ >= cfg.bargein_suspect_ms / 1000.0) {
                        suspected_ = true;
                        out.push_back({"barge_suspect", t,
                                       {{"evidence_db", d.bargein_db},
                                        {"onset_t", t - bargein_run_}}});
                    }
                    if (!confirmed_ &&
                        bargein_run_ >= cfg.bargein_confirm_ms / 1000.0) {
                        confirmed_ = true;
                        // onset_t is when the burst began, not when we became
                        // sure of it: the release decision is timed from the
                        // speech, not from our confirmation
                        out.push_back({"barge_in", t,
                                       {{"snr", d.snr_db},
                                        {"evidence_db", d.bargein_db},
                                        {"onset_t", t - bargein_run_}}});
                    }
                } else {
                    bargein_run_ = std::max(0.0, bargein_run_ - HOP_S);
                    if (bargein_run_ <= 0.0) suspected_ = confirmed_ = false;
                }
            }

            for (const SegEvent& se : seg.step(t, d.speech)) {
                switch (se.kind) {
                    case SegEvent::SpeechStart:
                        out.push_back({"speech_start", t,
                                       {{"at", se.ipu_start},
                                        {"turn", double(se.turn)}}});
                        break;
                    case SegEvent::IpuEnd: {
                        CueReport rep = prosody.score(se.ipu_start, se.ipu_end);
                        out.push_back({"ipu_end", se.ipu_end,
                                       {{"cues", double(rep.count)},
                                        {"p_yield", rep.p_yield},
                                        {"start", se.ipu_start}}});
                        break;
                    }
                    case SegEvent::Hesitation:
                        out.push_back({"hesitation", t,
                                       {{"waited_ms",
                                         double(int(se.waited_s * 1000))}}});
                        break;
                    case SegEvent::Discarded:
                        out.push_back({"discarded", t,
                                       {{"dur_ms",
                                         double(int((se.ipu_end - se.ipu_start) *
                                                    1000))}}});
                        break;
                }
            }

            // backchannel rule, in parallel off the same F0 stream
            if (bc_.step(t, d.f0, seg.talking(), seg.speech_run))
                out.push_back({"backchannel", t, {}});

            step(t, out);
        }
        tail_.erase(tail_.begin(), tail_.begin() + pos);
    }

private:
    const Cfg& cfg_;
    Biquad hp_;
    BackchannelRule bc_;
    std::vector<double> tail_;
    bool system_speaking_ = false;
    double bargein_run_ = 0.0;
    bool suspected_ = false, confirmed_ = false;
};

class TurnEngine {
public:
    TurnEngine(const Cfg& cfg, Fsttm::OnSpeak on_speak = nullptr,
               Fsttm::OnStop on_stop = nullptr,
               Fsttm::OnDuck on_duck = nullptr)
        : sensor(cfg), policy(cfg.policy),
          fsttm(policy, std::move(on_speak), std::move(on_stop),
                std::move(on_duck)) {
        fsttm.p0 = policy.cfg.p0_lo;
        fsttm.set_duck_depth(std::pow(10.0, -cfg.aec.duck_db / 20.0));
    }

    Sensor sensor;
    CostPolicy policy;
    Fsttm fsttm;

    // Called once per 10 ms hop, after the floor has been updated for that hop.
    // Used by the voice activity timeline; the engine itself stays pure, so the
    // observer is where the caller mixes in whatever it knows that the engine
    // does not (playback state, gain, AEC health).
    using HopObserver = std::function<void(double now)>;

    // Feed audio of any block size; the log is identical whether this is fed
    // 10 ms live blocks or the whole session at once.
    //
    // The observer must be driven from HERE rather than from the caller's read
    // loop: one 160-sample read does not always yield exactly one hop (the
    // sensor buffers to a 320-sample frame first), so sampling per read would
    // silently mis-count at startup and drift against engine time.
    std::vector<Event> push(const float* samples, size_t n,
                            const HopObserver& on_hop = nullptr) {
        std::vector<Event> out;
        sensor.frames(samples, n, [&](double now, std::vector<Event>& sense) {
            // The release decision is a cost decision now, and its prior comes
            // from the detector's evidence. The FSTTM stays pure -- it is
            // handed the number rather than reaching for a sensor.
            fsttm.evidence_db = sensor.last.bargein_db;
            for (const Event& e : sense) {
                // forwarded for the recorder/UI even though DECIDE ignores some
                if (e.kind == "hesitation" || e.kind == "discarded" ||
                    e.kind == "speech_start" || e.kind == "backchannel" ||
                    e.kind == "barge_in" || e.kind == "barge_suspect")
                    out.push_back(e);
                fsttm.on_event(e, now, out);
            }

            size_t before = out.size();
            fsttm.tick(now, sensor.seg.talking(), out);

            // a grab consumes the pending pause: reset the segmenter so the
            // next onset opens a fresh turn rather than continuing the old one
            for (size_t i = before; i < out.size(); ++i)
                if (out[i].kind == "floor_grab") sensor.seg.end_turn();

            // keep the sensor's echo path in sync with who holds the floor
            bool holds = fsttm.system_holds_floor();
            if (holds != sys_speaking_) {
                sys_speaking_ = holds;
                sensor.set_system_speaking(holds);
            }

            if (on_hop) on_hop(now);
        });
        return out;
    }

private:
    bool sys_speaking_ = false;
};

}  // namespace vt
