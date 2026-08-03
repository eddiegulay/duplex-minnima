// turn-taker: live two-way conversational turn-taking, no models anywhere.
//
//   ./turn-taker                     talk to the script agent
//   ./turn-taker --agent echo        timing feedback agent
//   ./turn-taker --agent silent      pure listener / analyser
//   ./turn-taker --replay file.wav   run the pure engine over a recording
//
// Outputs on quit (q or Ctrl-C): <out>/session.wav (L=mic, R=system),
// <out>/session_labels.txt (Audacity: File -> Import -> Labels),
// <out>/events.jsonl.

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "vt/analysis.h"
#include "vt/act/tts.h"
#include "vt/echo_diag.h"
#include "vt/session.h"
#include "ui.h"

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_sigint(int) { g_stop = 1; }
}  // namespace


// Conversational structure derived from the two activity lanes (dGSLM's
// definitions; see include/vt/analysis.h). Gaps and pauses are the pair that
// matters: Heldner & Edlund measured gaps at 110-318 ms and pauses at
// 470-640 ms, i.e. inverted, which is the whole reason this system uses a cost
// policy rather than a silence threshold. Seeing YOUR numbers is what lets
// mu_pause stop being a borrowed constant.
static void report_timeline(const vt::Timeline& tl, const std::string& outdir) {
    if (tl.size() == 0) return;
    vt::TimelineStats st = vt::analyse(tl.all());
    auto gaps = st.durations(vt::SilenceKind::Gap);
    auto pauses = st.durations(vt::SilenceKind::Pause);
    double T = st.total_s > 0 ? st.total_s : 1.0;

    std::printf("\ntimeline  %.1fs\n", st.total_s);
    std::printf("  occupancy   silence %.0f%%  you %.0f%%  me %.0f%%  "
                "both %.0f%%\n",
                100 * st.t_mutual_silence / T, 100 * st.t_user_only / T,
                100 * st.t_system_only / T, 100 * st.t_double_talk / T);
    std::printf("  IPUs        you %zu  me %zu   overlaps %zu\n",
                st.user_ipus.size(), st.system_ipus.size(), st.overlaps.size());
    if (!gaps.empty())
        std::printf("  gaps        n=%zu  median %.0fms  mean %.0fms\n",
                    gaps.size(), 1000 * vt::median_of(gaps),
                    1000 * vt::mean_of(gaps));
    if (!pauses.empty())
        std::printf("  pauses      n=%zu  median %.0fms  mean %.0fms\n",
                    pauses.size(), 1000 * vt::median_of(pauses),
                    1000 * vt::mean_of(pauses));

    auto pairs = vt::calibration_pairs(st);
    if (pairs.size() >= 8) {
        vt::PolicyCfg fit = vt::CostPolicy::calibrate(pairs);
        std::printf("  calibrated  mu_pause %.2fs (default 0.55)  "
                    "c_deadair %.0f (default 3000)   [n=%zu silences]\n",
                    fit.mu_pause_s, fit.c_deadair_per_s, pairs.size());
    } else if (!pairs.empty()) {
        std::printf("  calibrated  need >=8 labelled silences, have %zu\n",
                    pairs.size());
    }

    for (const auto& v : tl.check())
        std::printf("  INVARIANT   %s  (%.2fs for %.2fs)\n", v.kind.c_str(),
                    v.t_start, v.dur());

    if (!outdir.empty() && vt::write_rttm(outdir + "/session.rttm", "session", st))
        std::printf("  wrote %s/session.rttm\n", outdir.c_str());
}

static int replay(const vt::Cfg& cfg_in, const std::string& path) {
    vt::Cfg cfg = cfg_in;
    // Replay drives the real agent and the real TTS, but plays nothing: the
    // agent picks a line as it would live, the synthesiser reports how long
    // that line actually takes to say, and the FSTTM runs on that duration.
    // Using a stub duration here would make replay disagree with the live run
    // about when the system stops talking, which is precisely the window the
    // barge-in ladder is measured in.
    vt::Agent agent;
    vt::Tts tts(cfg.agent);
    vt::TurnEngine* eng = nullptr;
    double total_s = 0.0;
    bool interrupted = false;
    vt::TurnEngine engine(
        cfg,
        [&]() -> std::optional<double> {
            if (!cfg.agent.enabled) return std::nullopt;
            vt::TurnSummary s;
            s.speech_s = eng->sensor.seg.turn_speech_s;
            s.cues = eng->fsttm.cues;
            s.p0 = eng->fsttm.p0;
            s.interrupted_us = interrupted;
            s.heard_ms = agent.heard_ms;
            interrupted = false;
            auto text = agent.reply(s);
            if (!text) return std::nullopt;
            try {
                total_s = double(tts.synth(*text).size()) / vt::SR;
            } catch (...) {
                total_s = 2.0;            // no `say` on this host: nominal
            }
            return total_s;
        },
        [&](double spoken_s) {
            agent.truncate(int(spoken_s * 1000), int(total_s * 1000));
            interrupted = true;
        });
    eng = &engine;
    std::vector<float> wav;
    try {
        wav = vt::read_wav16(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "replay: %s\n", e.what());
        return 1;
    }
    vt::Ui ui;
    vt::Timeline timeline;
    // Replay has no audio device, so the system lane comes from the FSTTM's own
    // clock rather than a playback buffer: the floor holds SYSTEM for exactly
    // the synthesised duration. That is the one lane that is exact by
    // construction here, which is the point of replaying at all.
    for (size_t pos = 0; pos < wav.size(); pos += vt::HOP_N) {
        size_t n = std::min(size_t(vt::HOP_N), wav.size() - pos);
        auto evs = engine.push(
            wav.data() + pos, n, [&](double now) {
                const vt::FrameDecision& d = engine.sensor.last;
                vt::Tick tk;
                tk.hop = uint32_t(timeline.size());
                tk.user.speech = d.speech;
                tk.user.p_speech = float(d.p);
                tk.user.e_db = float(d.e_full_db);
                tk.user.bar_db = float(d.noise_floor_db + d.thr_db);
                tk.sys.playing = engine.fsttm.system_holds_floor() &&
                                 now < engine.fsttm.speak_until;
                // No playback buffer here, so the emitted count comes from the
                // FSTTM's own clock. It must still advance while speaking, or
                // the stalled-playback invariant fires on every utterance.
                tk.sys.emitted =
                    tk.sys.playing
                        ? uint32_t(std::max(0.0, now - engine.fsttm.speak_started) *
                                   vt::SR)
                        : 0;
                tk.sys.gain = 1.0f;
                tk.floor = engine.fsttm.state;
                tk.joint = vt::joint_of(tk.user.speech, tk.sys.playing);
                timeline.push(tk);
            });
        for (const vt::Event& e : evs) ui.event(e);
    }
    std::printf("replayed %.1fs from %s\n", double(wav.size()) / vt::SR,
                path.c_str());
    report_timeline(timeline, "");
    return 0;
}

int main(int argc, char** argv) {
    vt::Cfg cfg;
    std::string out = "sessions/live";
    std::string replay_path, analyse_dir;
    bool record = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            return i + 1 < argc ? argv[++i] : "";
        };
        if (a == "--voice") cfg.agent.voice = next();
        else if (a == "--gain") cfg.agent.playback_gain = std::stod(next());
        else if (a == "--out") out = next();
        else if (a == "--replay") replay_path = next();
        else if (a == "--analyse" || a == "--analyze") analyse_dir = next();
        else if (a == "--no-aec") cfg.aec.enabled = false;
        else if (a == "--no-res") cfg.aec.res_enabled = false;
        else if (a == "--duck-db") cfg.aec.duck_db = std::stod(next());
        else if (a == "--no-record") record = false;
        else if (a == "--listen-only") cfg.agent.enabled = false;
        else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: turn-taker [options]\n"
                "  --voice NAME       macOS say voice (default Samantha)\n"
                "  --gain X           agent output gain 0..1 (default 0.5;\n"
                "                     quieter agent = easier barge-in)\n"
                "  --out DIR          output directory (default sessions/live)\n"
                "  --replay FILE.wav  run the engine over a recording, no audio I/O\n"
                "  --analyse DIR      echo-path report for a recorded session\n"
                "                     (why barge-in is or is not working)\n"
                "  --no-aec           disable echo cancellation\n"
                "  --no-res           disable the residual echo suppressor\n"
                "  --no-record        do not write wav/labels/events\n"
                "  --listen-only      never take the floor; just analyse\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s (try --help)\n", a.c_str());
            return 2;
        }
    }

    if (!analyse_dir.empty()) return vt::analyse_echo(analyse_dir) ? 0 : 1;
    if (!replay_path.empty()) return replay(cfg, replay_path);

    std::signal(SIGINT, on_sigint);
    vt::Session session(cfg, out, record);
    vt::Ui ui;
    vt::TermRaw raw;

    if (!session.tts.available() && cfg.agent.enabled)
        ui.line("warning: `say`/`afconvert` not found - agent will be silent");

    ui.line(std::string("starting:") +
            (cfg.agent.enabled ? "  voice=" + cfg.agent.voice +
                                 "  gain=" +
                                 std::to_string(cfg.agent.playback_gain).substr(0, 4)
                               : "  LISTEN ONLY") +
            (cfg.aec.enabled ? "  aec=on" : "  aec=OFF") + "  full duplex");
    if (cfg.agent.enabled && session.tts.available())
        ui.line("pre-rendering agent lines + measuring speaker->mic delay...");

    vt::Session::CalResult cal;
    try {
        cal = session.start();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (cal.applied) {
        char b[128];
        std::snprintf(b, sizeof b,
                      "echo delay: measured %.0fms, applied %.0fms (conf %.2f)",
                      cal.measured_ms, cal.applied_ms, cal.confidence);
        ui.line(b);
    } else if (cfg.aec.enabled && cfg.agent.enabled) {
        ui.line("echo delay: not calibrated (low confidence) - AEC will be weak");
    }
    ui.line("talk to me. press q to quit.");

    while (!g_stop) {
        for (const vt::Event& e : session.drain_events()) ui.event(e);
        ui.status(session.snapshot(), session.timeline.recent());
        char c = raw.poll();
        if (c == 'q' || c == 'Q' || c == 3) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ui.close();
    std::printf("stopping...\n");
    session.stop();

    auto st = session.snapshot().stats;
    std::printf("turns %d - grabs %d - hesitations waited through %d - "
                "interruptions %d - backchannels %d/%d - discarded %d\n",
                st.turns, st.grabs, st.avoided_cutins, st.interruptions,
                st.backchannels_heard, st.backchannels_given, st.discarded);
    report_timeline(session.timeline, record ? out : std::string());
    if (record)
        std::printf("wrote %s/session.wav (L=you, R=me), session_labels.txt, "
                    "events.jsonl, timeline.tsv\n", out.c_str());
    return 0;
}
