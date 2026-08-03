// Session recorder: stereo WAV + Audacity label track + events.jsonl.
//
// session.wav is stereo on purpose: LEFT = microphone, RIGHT = what the system
// played. Two channels rather than a mix is what makes overlap legible — the
// barge-in sits visibly on top of the TTS, and spoken_ms can be checked by eye
// against where the system actually stopped. session_labels.txt imports via
// Audacity's File -> Import -> Labels over the WAV, laying the whole decision
// history on the waveform. Everything is written incrementally so a crash
// still leaves something reviewable; the WAV header is patched on close.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/event.h"
#include "vt/io/wav.h"

namespace vt {

// Accumulates Audacity labels from the engine's event stream.
class LabelTrack {
public:
    void on_event(const Event& e) {
        const std::string& k = e.kind;
        double t = e.t;

        if (k == "speech_start") {
            ipu_start_ = e.get("at", t);
            if (!cont_) turn_ = int(e.get("turn", turn_ + 1));

        } else if (k == "ipu_end") {
            if (ipu_start_ >= 0)
                add_(ipu_start_, t,
                     "turn " + std::to_string(turn_) + " - speech" +
                         (cont_ ? " (cont.)" : "") + " - " +
                         std::to_string(int(e.get("cues"))) + " cues");
            ipu_start_ = -1;
            pause_from_ = t;
            cont_ = false;

        } else if (k == "hesitation") {
            if (pause_from_ >= 0)
                add_(pause_from_, t,
                     "hesitation " + std::to_string(int(e.get("waited_ms"))) + "ms");
            pause_from_ = -1;
            ipu_start_ = t;
            cont_ = true;

        } else if (k == "floor_grab") {
            if (pause_from_ >= 0)
                add_(pause_from_, t,
                     "turn " + std::to_string(turn_) + " - END (waited " +
                         std::to_string(int(e.get("latency_ms"))) + "ms, " +
                         std::to_string(int(e.get("cues"))) + " cues)");
            pause_from_ = -1;
            tts_from_ = t;

        } else if (k == "system_done" || k == "interruption") {
            if (tts_from_ >= 0)
                add_(tts_from_, t,
                     k == "system_done"
                         ? "SYSTEM spoke"
                         : "SYSTEM cut off at " +
                               std::to_string(int(e.get("spoken_ms"))) + "ms");
            tts_from_ = -1;

        } else if (k == "backchannel_heard") {
            add_(t - e.get("burst_ms") / 1000.0, t,
                 "backchannel heard " + std::to_string(int(e.get("burst_ms"))) + "ms");

        } else if (k == "backchannel_given") {
            add_(t, t + 0.3, "backchannel given (mm-hm)");

        } else if (k == "discarded") {
            add_(t - e.get("dur_ms") / 1000.0, t,
                 "discarded " + std::to_string(int(e.get("dur_ms"))) +
                     "ms (min-utterance)");
        }
    }

    void write(const std::string& path) const {
        std::ofstream o(path);
        auto rows = labels_;
        std::sort(rows.begin(), rows.end());
        char buf[64];
        for (const auto& [a, b, text] : rows) {
            std::snprintf(buf, sizeof buf, "%.3f\t%.3f\t", a, b);
            o << buf << text << "\n";
        }
    }

private:
    void add_(double a, double b, std::string text) {
        labels_.emplace_back(std::max(a, 0.0), std::max(b, a), std::move(text));
    }

    std::vector<std::tuple<double, double, std::string>> labels_;
    double ipu_start_ = -1, pause_from_ = -1, tts_from_ = -1;
    int turn_ = 0;
    bool cont_ = false;
};

class SessionRecorder {
public:
    SessionRecorder(const std::string& outdir, int sr = SR) : dir_(outdir) {
        mkdirs_(outdir);
        wav_ = std::make_unique<WavWriter>(outdir + "/session.wav", sr, 2);
        jsonl_.open(outdir + "/events.jsonl");
    }

    void write_audio(const float* mic, size_t n_mic, const float* far,
                     size_t n_far) {
        wav_->write(mic, n_mic, far, n_far);
    }

    void on_events(const std::vector<Event>& evs) {
        for (const Event& e : evs) {
            labels_.on_event(e);
            jsonl_ << e.to_json() << "\n";
        }
        jsonl_.flush();
    }

    std::string close() {
        wav_->close();
        labels_.write(dir_ + "/session_labels.txt");
        jsonl_.close();
        return dir_;
    }

private:
    static void mkdirs_(const std::string& path) {
        std::string p;
        for (size_t i = 0; i < path.size(); ++i) {
            p += path[i];
            if (path[i] == '/' || i + 1 == path.size()) mkdir(p.c_str(), 0755);
        }
    }

    std::string dir_;
    std::unique_ptr<WavWriter> wav_;
    LabelTrack labels_;
    std::ofstream jsonl_;
};

}  // namespace vt
