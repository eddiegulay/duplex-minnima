// Session runner: the live loop tying the pure engine to real hardware.
//
//   audio callback thread --rings--> engine thread --queue--> UI / recorder
//
// The engine thread drains the rings in exact 10 ms hops, runs AEC then the
// pure TurnEngine, and acts on the events it produces. The only shared state
// is two rings, the playback buffer, and a mutex-guarded snapshot/event queue.
//
// One subtlety worth naming (PLAN.md §4 #14). The engine's time is its sample
// count, and the FSTTM ends a system utterance when engine time passes
// speak_until — but the SPEAKER is the authority on that, not the clock. So
// speak_until is resynced from the playback buffer's actual remaining samples,
// gated on playback being active: without the gate, the hop that grabs the
// floor resyncs against a buffer not yet filled (the audio is queued when the
// event is handled), speak_until collapses to now, and a 53-second reply
// reports system_done after 9 ms — the whole two-way path was dead on the
// reference build until this was found.

#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "vt/act/agent.h"
#include "vt/act/tts.h"
#include "vt/core/config.h"
#include "vt/engine.h"
#include "vt/io/device.h"
#include "vt/io/recorder.h"
#include "vt/sense/aec.h"
#include "vt/sense/bargein.h"
#include "vt/sense/echo_bands.h"
#include "vt/timeline.h"

namespace vt {

struct SessionStats {
    int turns = 0, grabs = 0, avoided_cutins = 0, interruptions = 0;
    int backchannels_heard = 0, backchannels_given = 0, discarded = 0;
    // The duck ladder. `ducks` is how often we suspected; `duck_timeouts` is
    // how often that suspicion was wrong and cost nothing but a dip. The ratio
    // is the honest false-positive rate of the detector, which the old design
    // had no way to observe at all.
    int ducks = 0, duck_timeouts = 0;
    long dropped = 0;
    double cpu_ms_per_hop = 0.0;
};

struct Snapshot {
    double t = 0.0;
    Floor floor = Floor::IDLE;
    SegState seg = SegState::SILENCE;
    double p_speech = 0, e_db = -90, snr_db = 0, noise_floor_db = -70, thr_db = 0;
    double f0 = 0, acf_peak = 0;
    double tau = 0, p0 = 0, p_free = 0, p_star = 1;
    int cues = 0, pred_grab_ms = 0;
    bool warmup = true, speaking = false;
    double erle_db = 0, coupling_db = 0, echo_guard_db = 0, echo_pred_db = -120;
    bool aec_on = false, adapting = false, converged = false;
    double speak_remaining_s = 0.0;
    // barge-in instrumentation (docs/BARGE-IN.md)
    double evidence_db = 0, rho = 0, rho_ref = 0, duck_gain = 1.0, p_int = 0;
    bool evidence_usable = false;
    SessionStats stats;
};

class Session {
public:
    // AEC quality -> how much we trust the microphone while we are talking.
    static constexpr double GUARD_ERLE_OK = 12.0;

    Session(Cfg cfg, const std::string& outdir, bool record = true)
        : cfg(cfg), audio(cfg.audio), aec(cfg.aec), bands(this->cfg.aec),
          tts(cfg.agent),
          engine(this->cfg, [this] { return on_speak_(); },
                 [this](double s) { on_stop_(s); },
                 [this](double g) { on_duck_(g); }) {
        if (record) {
            recorder_ = std::make_unique<SessionRecorder>(outdir);
            outdir_ = outdir;
            timeline.open(outdir + "/timeline.tsv");
        }
    }

    ~Session() { stop(); }

    Cfg cfg;
    DuplexAudio audio;
    Aec aec;
    EchoBands bands;
    Tts tts;
    Agent agent;
    TurnEngine engine;
    Timeline timeline;

    // -- control -------------------------------------------------------------

    // Measure the speaker->mic round trip with a chirp and apply it. Not
    // optional on a laptop: measured 102 ms round trip vs a 70 ms filter span,
    // so with no compensation the echo arrives outside the filter's reach and
    // no amount of adaptation can converge. The applied value undershoots the
    // measurement (a causal FIR can only look backwards).
    struct CalResult { double measured_ms = 0, applied_ms = 0, confidence = 0;
                       bool applied = false; };

    CalResult calibrate_delay(double settle_s = 1.4) {
        flush_();
        auto c = chirp(0.4);
        std::vector<float> played(c);
        audio.speak(std::move(c));
        std::this_thread::sleep_for(
            std::chrono::milliseconds(int(settle_s * 1000)));
        size_t avail = audio.available();
        std::vector<float> near(avail), far(avail);
        audio.read(near.data(), far.data(), avail);
        auto [ms, conf] = estimate_delay(far, near);
        CalResult r;
        r.measured_ms = ms;
        r.confidence = conf;
        r.applied = conf > 0.3;
        r.applied_ms = std::max(0.0, ms - cfg.aec.delay_margin_ms);
        if (r.applied) {
            aec.set_delay_ms(r.applied_ms);
            cfg.aec.calibrated_delay_ms = r.applied_ms;
        }
        flush_();                                  // don't feed the chirp in
        return r;
    }

    CalResult start(bool calibrate = true) {
        // pre-render the agent's known lines so synthesis never stalls a grab
        if (cfg.agent.enabled && tts.available())
            for (const auto& line : agent.prerender()) {
                try { tts.synth(line); } catch (...) { break; }
            }
        audio.start();
        CalResult cal;
        if (calibrate && cfg.aec.enabled && cfg.agent.enabled && tts.available())
            cal = calibrate_delay();
        cal_ = cal;
        stop_.store(false);
        thread_ = std::thread([this] { run_(); });
        running_ = true;
        return cal;
    }

    void stop() {
        if (!running_) return;
        stop_.store(true);
        if (thread_.joinable()) thread_.join();
        audio.stop();
        if (recorder_) recorder_->close();
        timeline.close();
        if (!outdir_.empty()) write_session_json_(outdir_ + "/session.json");
        running_ = false;
    }

    // -- telemetry -----------------------------------------------------------

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> g(snap_m_);
        return snap_;
    }

    std::vector<Event> drain_events() {
        std::lock_guard<std::mutex> g(ev_m_);
        std::vector<Event> out(ev_q_.begin(), ev_q_.end());
        ev_q_.clear();
        return out;
    }

private:
    // -- act -----------------------------------------------------------------

    // All agent output goes through here, so the gain is applied exactly once.
    // The echo a barge-in must beat scales with this dB-for-dB.
    void speak_(std::vector<float> a) {
        float g = float(cfg.agent.playback_gain);
        if (g != 1.0f)
            for (float& v : a) v *= g;
        audio.speak(std::move(a));
    }

    TurnSummary summary_() const {
        TurnSummary s;
        s.index = stats_.turns + 1;
        s.speech_s = engine.sensor.seg.turn_speech_s;
        s.cues = engine.fsttm.cues;
        s.p0 = engine.fsttm.p0;
        s.grab_latency_ms = int(engine.fsttm.last_pred_grab_s * 1000);
        s.interrupted_us = interrupted_us_;
        s.heard_ms = agent.heard_ms;
        return s;
    }

    // called by the FSTTM the instant it decides to take the floor
    std::optional<double> on_speak_() {
        if (!cfg.agent.enabled) return std::nullopt;
        auto text = agent.reply(summary_());
        interrupted_us_ = false;
        if (!text) return std::nullopt;
        std::vector<float> a;
        try {
            a = tts.synth(*text);
        } catch (...) {
            publish_({"tts_error", engine.sensor.t, {}, *text});
            return std::nullopt;
        }
        speak_total_s_ = double(a.size()) / SR;
        pending_audio_ = std::move(a);
        pending_text_ = *text;
        return speak_total_s_;
    }

    // The FSTTM suspects a barge-in and wants the output attenuated rather than
    // stopped. Applied inside PlaybackBuffer::pull, so far_ring -- the echo
    // canceller's reference -- picks up the ducked signal automatically.
    void on_duck_(double gain) {
        audio.playback.set_duck(gain, cfg.aec.duck_ramp_ms / 1000.0);
    }

    // the FSTTM released the floor mid-utterance
    void on_stop_(double /*spoken_s*/) {
        double actual_s = audio.cancel();          // the speaker's number
        agent.truncate(int(actual_s * 1000), int(speak_total_s_ * 1000));
        interrupted_us_ = true;
        publish_({"tts_cancel", engine.sensor.t,
                  {{"spoken_ms", double(int(actual_s * 1000))},
                   {"total_ms", double(int(speak_total_s_ * 1000))}}});
    }

    // -- engine hooks --------------------------------------------------------

    void handle_(const std::vector<Event>& evs) {
        for (const Event& e : evs) {
            if (e.kind == "floor_grab") {
                ++stats_.grabs;
                ++stats_.turns;
                if (!pending_audio_.empty()) {
                    speak_(std::move(pending_audio_));
                    pending_audio_.clear();
                    publish_({"tts_start", e.t,
                              {{"dur_s", speak_total_s_}}, pending_text_});
                }
            } else if (e.kind == "duck") ++stats_.ducks;
            else if (e.kind == "unduck") {
                if (e.text == "timeout") ++stats_.duck_timeouts;
            }
            else if (e.kind == "avoided_cutin") ++stats_.avoided_cutins;
            else if (e.kind == "interruption") ++stats_.interruptions;
            else if (e.kind == "backchannel_heard") ++stats_.backchannels_heard;
            else if (e.kind == "discarded") ++stats_.discarded;
            else if (e.kind == "backchannel_given") {
                ++stats_.backchannels_given;
                play_backchannel_();
            }
        }
        for (const Event& e : evs) publish_(e);
        if (recorder_) recorder_->on_events(evs);
    }

    // A backchannel does NOT take the floor — it is mixed in and the FSTTM
    // stays in USER. That is the whole point of a backchannel.
    void play_backchannel_() {
        if (audio.playback.active() || !cfg.agent.enabled) return;
        auto text = agent.backchannel();
        if (!text) return;
        try { speak_(tts.synth(*text)); } catch (...) {}
    }

    // Scale the barge-in bar to how well the canceller is actually doing, and
    // tell the VAD the level our own echo is expected to reach (discounted by
    // whatever the canceller achieved). A barge-in then has to beat the echo
    // rather than the room — the real physical bar.
    void update_echo_guard_() {
        FrameVad& vad = engine.sensor.vad;
        double gmax = cfg.aec.guard_max_db;
        if (!cfg.aec.enabled) {
            vad.echo_guard_db = gmax;
        } else {
            double frac = std::clamp((GUARD_ERLE_OK - aec.erle_db()) /
                                     GUARD_ERLE_OK, 0.0, 1.0);
            vad.echo_guard_db = gmax * frac;
        }
        if (audio.playback.active() && cfg.aec.enabled)
            vad.echo_floor_db = aec.echo_pred_db() -
                                std::max(aec.erle_db(), 0.0);
        else
            vad.echo_floor_db = -300.0;

        // The evidence path (docs/BARGE-IN.md B3/B4). Two estimators of the
        // near-to-far ratio, fused by measured reliability, replacing the level
        // test entirely while our own output is in the room. Gated on the
        // canceller actually having a reference to work from: with nothing
        // playing there is no echo to be quieter than, and the ordinary room
        // VAD is the right instrument again.
        ev_ = fuser_.fuse(bands.evidence_db(), bands.total_weight(),
                          aec.ncc_excess_db(), aec.rho_ref());
        vad.bargein_evidence_db = ev_.db;
        vad.bargein_bar_db = cfg.policy.evidence_bar_db;
        vad.bargein_usable =
            cfg.aec.enabled && aec.far_active() && bands.ready() && ev_.usable;
    }

    // One Tick per hop. Called from inside engine.push, so the floor is already
    // updated for this hop; the I/O-side facts are read live.
    //
    // Note that on the hop where the floor is grabbed, the audio has NOT been
    // queued yet (handle_ runs after push returns), so this records
    // floor == SYSTEM with playing == false for one or two hops. That is why
    // the invariant checker requires a sustained run before reporting.
    void record_tick_() {
        const FrameDecision& d = engine.sensor.last;
        Tick tk;
        tk.hop = uint32_t(timeline.size());
        tk.user.speech = d.speech;
        tk.user.p_speech = float(d.p);
        tk.user.e_db = float(d.e_full_db);
        tk.user.bar_db = float(d.noise_floor_db + d.thr_db);
        tk.sys.playing = audio.playback.active();
        tk.sys.emitted = uint32_t(audio.playback.emitted());
        tk.sys.gain = float(cfg.agent.playback_gain * audio.playback.duck_gain());
        tk.echo.erle_db = float(aec.erle_db());
        tk.echo.coupling_db = float(aec.coupling_db());
        tk.echo.evidence_db = float(ev_.db);
        tk.echo.rho = float(aec.rho());
        tk.echo.duck_gain = float(audio.playback.duck_gain());
        tk.floor = engine.fsttm.state;
        tk.joint = joint_of(tk.user.speech, tk.sys.playing);
        timeline.push(tk);
    }

    // Trust the speaker, not the clock, for when we stop talking. Gated on
    // playback actually being active — see the header comment.
    void resync_speak_until_() {
        Fsttm& f = engine.fsttm;
        if ((f.state == Floor::SYSTEM || f.state == Floor::BOTH_S) &&
            audio.playback.active())
            f.speak_until = engine.sensor.t + audio.playback.remaining_s();
    }

    // -- main loop -----------------------------------------------------------

    void run_() {
        float near[HOP_N], far[HOP_N];
        while (!stop_.load()) {
            if (audio.available() < HOP_N) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            size_t n = audio.read(near, far, HOP_N);
            if (n < HOP_N) continue;

            // mic -> linear AEC -> per-band analysis + residual suppression
            // -> engine. The band stage costs one hop (10 ms) of latency
            // unconditionally; see echo_bands.h.
            auto clean = aec.process(near, far, n, &echo_);
            const float* feed = clean.data();
            if (clean.size() == size_t(HOP_N)) {
                for (int i = 0; i < HOP_N; ++i) {
                    eb_[i] = clean[i];
                    yb_[i] = i < int(echo_.size()) ? echo_[i] : 0.0;
                }
                bands.push(eb_, yb_, aec.far_active(), ob_);
                for (int i = 0; i < HOP_N; ++i) fb_[i] = float(ob_[i]);
                feed = fb_;
            }
            update_echo_guard_();
            auto evs = engine.push(feed, clean.size(),
                                   [this](double) { record_tick_(); });
            if (!evs.empty()) handle_(evs);       // queues playback on floor_grab
            resync_speak_until_();                // ...so this sees the real buffer

            if (recorder_) recorder_->write_audio(near, n, far, n);

            double dt = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
            cpu_ema_ = 0.99 * cpu_ema_ + 0.01 * dt;
            stats_.cpu_ms_per_hop = cpu_ema_;
            stats_.dropped = audio.stats.dropped.load();
            fill_snapshot_();
        }
    }

    void fill_snapshot_() {
        const FrameDecision& d = engine.sensor.last;
        const Fsttm& f = engine.fsttm;
        Snapshot s;
        s.t = engine.sensor.t;
        s.floor = f.state;
        s.seg = engine.sensor.seg.state;
        s.p_speech = d.p;
        s.e_db = d.e_full_db;
        s.snr_db = d.snr_db;
        s.noise_floor_db = d.noise_floor_db;
        s.thr_db = d.thr_db;
        s.f0 = d.f0;
        s.acf_peak = d.acf_peak;
        s.warmup = d.warmup;
        s.tau = f.tau(engine.sensor.t);
        s.p0 = f.p0;
        s.cues = f.cues;
        s.p_free = engine.policy.p_free(f.p0, s.tau);
        s.p_star = engine.policy.p_star(s.tau);
        s.pred_grab_ms = int(f.last_pred_grab_s * 1000);
        s.speaking = audio.playback.active();
        s.speak_remaining_s = audio.playback.remaining_s();
        s.erle_db = aec.erle_db();
        s.coupling_db = aec.coupling_db();
        s.echo_guard_db = engine.sensor.vad.echo_guard_db;
        s.echo_pred_db = aec.echo_pred_db();
        s.aec_on = cfg.aec.enabled;
        s.adapting = aec.adapting();
        s.converged = aec.converged();
        s.evidence_db = ev_.db;
        s.evidence_usable = ev_.usable;
        s.rho = aec.rho();
        s.rho_ref = aec.rho_ref();
        s.duck_gain = audio.playback.duck_gain();
        s.p_int = f.p_int;
        s.stats = stats_;
        std::lock_guard<std::mutex> g(snap_m_);
        snap_ = s;
    }

    void publish_(const Event& e) {
        std::lock_guard<std::mutex> g(ev_m_);
        ev_q_.push_back(e);
        if (ev_q_.size() > 256) ev_q_.pop_front();
    }

    // A recording that cannot describe its own acoustic conditions is a
    // recording you cannot diagnose later. This is the other half of B0: the
    // chirp's answer used to be printed at startup and discarded, so there was
    // no way to tell after the fact whether the delay had been measured
    // correctly -- which is the first thing note 03 §2.1 says to check when
    // ERLE is low.
    void write_session_json_(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"duration_s\": %.2f,\n", timeline.duration());
        std::fprintf(f, "  \"delay\": {\"measured_ms\": %.1f, \"applied_ms\": %.1f,"
                       " \"confidence\": %.3f, \"applied\": %s},\n",
                     cal_.measured_ms, cal_.applied_ms, cal_.confidence,
                     cal_.applied ? "true" : "false");
        // Summarised over the hops where we were actually emitting audio, not
        // sampled at stop time -- ERLE with nothing playing is 0 dB by
        // definition, and recording that as "the session's ERLE" would make
        // every recording look like a broken canceller.
        double erle = 0, evid = 0;
        long np = 0;
        for (const Tick& tk : timeline.all())
            if (tk.sys.playing) {
                erle += tk.echo.erle_db;
                evid += tk.echo.evidence_db;
                ++np;
            }
        std::fprintf(f, "  \"aec\": {\"enabled\": %s, \"res_enabled\": %s,"
                       " \"taps\": %d, \"mu\": %.3f, \"playback_hops\": %ld,"
                       " \"mean_erle_db\": %.1f, \"mean_evidence_db\": %.1f,"
                       " \"coupling_db\": %.1f, \"rho_ref\": %.3f},\n",
                     cfg.aec.enabled ? "true" : "false",
                     cfg.aec.res_enabled ? "true" : "false", cfg.aec.taps,
                     cfg.aec.mu, np, np ? erle / double(np) : 0.0,
                     np ? evid / double(np) : 0.0, aec.coupling_db(),
                     aec.rho_ref());
        std::fprintf(f, "  \"agent\": {\"gain\": %.2f, \"voice\": \"%s\","
                       " \"duck_db\": %.1f},\n",
                     cfg.agent.playback_gain, cfg.agent.voice.c_str(),
                     cfg.aec.duck_db);
        // What the room taught us about our own echo, band by band. This is
        // the table docs/BARGE-IN.md §1.3 had to be measured offline to get.
        std::fprintf(f, "  \"bands\": [\n");
        for (int k = 0; k < NBANDS; ++k)
            std::fprintf(f, "    {\"lo_hz\": %.0f, \"hi_hz\": %.0f,"
                           " \"cancellable_db\": %.1f, \"coherence\": %.3f,"
                           " \"weight\": %.1f}%s\n",
                         EchoBands::band_lo_hz(k), EchoBands::band_hi_hz(k),
                         bands.achievable_erle_db(k), bands.coherence(k),
                         bands.weight(k), k + 1 < NBANDS ? "," : "");
        std::fprintf(f, "  ],\n");
        std::fprintf(f, "  \"stats\": {\"turns\": %d, \"grabs\": %d,"
                       " \"interruptions\": %d, \"backchannels_heard\": %d,"
                       " \"ducks\": %d, \"unducks_timeout\": %d}\n",
                     stats_.turns, stats_.grabs, stats_.interruptions,
                     stats_.backchannels_heard, stats_.ducks,
                     stats_.duck_timeouts);
        std::fprintf(f, "}\n");
        std::fclose(f);
    }

    void flush_() {
        size_t avail = audio.available();
        if (!avail) return;
        std::vector<float> a(avail), b(avail);
        audio.read(a.data(), b.data(), avail);
    }

    // scratch for the per-hop echo stage; sized once, never reallocated
    std::vector<float> echo_;
    double eb_[HOP_N]{}, yb_[HOP_N]{}, ob_[HOP_N]{};
    float fb_[HOP_N]{};
    BargeInFuser fuser_;
    BargeInEvidence ev_;
    CalResult cal_;

    std::unique_ptr<SessionRecorder> recorder_;
    std::string outdir_;
    SessionStats stats_;
    std::vector<float> pending_audio_;
    std::string pending_text_;
    double speak_total_s_ = 0.0;
    bool interrupted_us_ = false;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    bool running_ = false;
    double cpu_ema_ = 0.0;
    mutable std::mutex snap_m_, ev_m_;
    Snapshot snap_;
    std::deque<Event> ev_q_;
};

}  // namespace vt
