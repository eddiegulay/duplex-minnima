// Terminal UI: one ANSI status line rewritten in place (note 05 §5), plus a
// persistent line per decision event. No curses, no alternate screen — the
// scrollback IS the session log.

#pragma once

#include <cstdio>
#include <deque>
#include <string>
#include <termios.h>
#include <unistd.h>

#include "vt/core/event.h"
#include "vt/session.h"
#include "vt/timeline.h"

namespace vt {

// Raw terminal for single-key 'q'; restores settings on destruction.
class TermRaw {
public:
    TermRaw() {
        if (!isatty(STDIN_FILENO)) return;
        tcgetattr(STDIN_FILENO, &saved_);
        termios t = saved_;
        t.c_lflag &= ~tcflag_t(ICANON | ECHO);
        t.c_cc[VMIN] = 0;
        t.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSANOW, &t);
        active_ = true;
    }
    ~TermRaw() {
        if (active_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
    }
    // returns 0 when no key is pending
    char poll() const {
        char c = 0;
        return read(STDIN_FILENO, &c, 1) == 1 ? c : 0;
    }

private:
    termios saved_{};
    bool active_ = false;
};

class Ui {
public:
    // print a persistent line above the status line
    // Persistent line above the status block. Clears to end of screen first,
    // because the status block below is multi-line and would otherwise leave
    // stale lanes behind.
    void line(const std::string& s) {
        std::printf("\r\033[J%s\n", s.c_str());
        dirty_ = true;
    }

    void event(const Event& e) {
        char b[256];
        const auto& k = e.kind;
        if (k == "ipu_end")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] you finished?  cues=%d p0=%.2f -> answer in ~%dms",
                          e.t, int(e.get("cues")), e.get("p0"),
                          int(e.get("pred_grab_ms")));
        else if (k == "avoided_cutin")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] hesitation (%dms) - waited through it",
                          e.t, int(e.get("waited_ms")));
        else if (k == "floor_grab")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] MY TURN  waited %dms (%d cues, p0 %.2f)",
                          e.t, int(e.get("latency_ms")), int(e.get("cues")),
                          e.get("p0"));
        else if (k == "duck")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] someone there? ducking to %.0f%% "
                          "(evidence %.1f dB)",
                          e.t, 100.0 * e.get("gain"), e.get("evidence_db"));
        else if (k == "unduck")
            std::snprintf(b, sizeof b, "[%7.2fs] ...no, back to full volume (%s)",
                          e.t, e.text.c_str());
        else if (k == "barge_in")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] barge-in confirmed (evidence %.1f dB)", e.t,
                          e.get("evidence_db"));
        else if (k == "interruption")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] INTERRUPTED after %dms (p %.2f) - stopped; "
                          "you heard %dms",
                          e.t, int(e.get("waited_ms")), e.get("p_int"),
                          int(e.get("spoken_ms")));
        else if (k == "backchannel_heard")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] (you said mm-hm, %dms - kept talking)",
                          e.t, int(e.get("burst_ms")));
        else if (k == "backchannel_given")
            std::snprintf(b, sizeof b, "[%7.2fs] (mm hm)", e.t);
        else if (k == "system_done")
            std::snprintf(b, sizeof b, "[%7.2fs] finished speaking (%dms)",
                          e.t, int(e.get("spoken_ms")));
        else if (k == "discarded")
            std::snprintf(b, sizeof b,
                          "[%7.2fs] (blip %dms discarded - min-utterance)",
                          e.t, int(e.get("dur_ms")));
        else if (k == "tts_start")
            std::snprintf(b, sizeof b, "[%7.2fs] saying: \"%.60s%s\"", e.t,
                          e.text.c_str(), e.text.size() > 60 ? "..." : "");
        else if (k == "tts_error")
            std::snprintf(b, sizeof b, "[%7.2fs] TTS ERROR", e.t);
        else
            return;   // speech_start / hesitation / tts_cancel etc: status only
        line(b);
    }

    // Status block: three voice-activity lanes plus one status line, repainted
    // in place. The lanes are the point -- they make the intention/observation
    // gap visible. A mid-utterance pause shows both lanes idle while the floor
    // lane still reads U; a barge-in shows both lanes active before the floor
    // flips. Neither is a bug, and neither is legible from a single line.
    void status(const Snapshot& s, const std::deque<Tick>& recent) {
        std::string u, y, f;
        lanes_(recent, u, y, f);
        std::printf("\r\033[K  you  |%s|\n", u.c_str());
        std::printf("\r\033[K  me   |%s|\n", y.c_str());
        std::printf("\r\033[K  floor|%s|\n", f.c_str());
        std::printf("\r\033[K%s", status_line_(s).c_str());
        std::printf("\033[3A");            // back up to the first lane
        std::fflush(stdout);
        dirty_ = false;
    }

    std::string status_line_(const Snapshot& s) {
        char meter[11];
        level_meter_(s.e_db, meter);
        char b[256];
        const char* fl = floor_name(s.floor);

        if (s.warmup) {
            std::snprintf(b, sizeof b, " … calibrating noise floor");
        } else if (s.floor == Floor::FREE_U) {
            std::snprintf(b, sizeof b,
                          " \xE2\x97\x8C %-6s %s  silence %3dms -> grab ~%dms  "
                          "P(free) %.2f vs P* %.2f",
                          fl, meter, int(s.tau * 1000), s.pred_grab_ms,
                          s.p_free, s.p_star);
        } else if (s.floor == Floor::SYSTEM || s.floor == Floor::BOTH_S) {
            // While we speak, the number that matters is not the level -- it is
            // how much of what is in the mic our own output fails to explain.
            // Show that, and show whether it is even measurable in this room.
            char ev[48];
            if (s.duck_gain < 0.99)
                std::snprintf(ev, sizeof ev, "DUCKED %.0f%%  p %.2f",
                              100.0 * s.duck_gain, s.p_int);
            else if (s.evidence_usable)
                std::snprintf(ev, sizeof ev, "evidence %+.1fdB", s.evidence_db);
            else
                std::snprintf(ev, sizeof ev, "evidence n/a");
            std::snprintf(b, sizeof b,
                          " \xE2\x96\xB6 %-6s %s  %.1fs left  ERLE %.1fdB%s  %s",
                          fl, meter, s.speak_remaining_s, s.erle_db,
                          s.converged ? "" : "*", ev);
        } else if (s.seg == SegState::SPEECH || s.seg == SegState::HANGOVER) {
            std::snprintf(b, sizeof b,
                          " \xE2\x97\x8F %-6s %s  turn %d - listening  "
                          "f0 %3.0f  P %.2f",
                          fl, meter, s.stats.turns + 1, s.f0, s.p_speech);
        } else {
            std::snprintf(b, sizeof b,
                          " \xC2\xB7 %-6s %s  %.0fdB (floor %.0f)  say something...",
                          fl, meter, s.e_db, s.noise_floor_db);
        }
        return b;
    }

    void close() { std::printf("\r\033[J"); std::fflush(stdout); }

private:
    // ~3.6 s window: 72 columns at 5 hops (50 ms) each.
    static constexpr int COLS = 72;
    static constexpr int HOPS_PER_COL = 5;

    static void lanes_(const std::deque<Tick>& r, std::string& u,
                       std::string& y, std::string& f) {
        u.assign(COLS, ' ');
        y.assign(COLS, ' ');
        f.assign(COLS, ' ');
        if (r.empty()) return;
        size_t want = size_t(COLS) * HOPS_PER_COL;
        size_t begin = r.size() > want ? r.size() - want : 0;
        for (size_t i = begin; i < r.size(); ++i) {
            int col = COLS - 1 - int((r.size() - 1 - i) / HOPS_PER_COL);
            if (col < 0 || col >= COLS) continue;
            const Tick& t = r[i];
            // user lane is shaded by the posterior: it is a belief, and the
            // display should not pretend otherwise
            char uc = t.user.speech ? '#'
                      : t.user.p_speech > 0.5f ? ':'
                      : t.user.p_speech > 0.1f ? '.' : ' ';
            if (uc != ' ') u[size_t(col)] = uc;
            if (t.sys.playing) y[size_t(col)] = '=';   // a fact, so solid
            f[size_t(col)] = floor_char_(t.floor);
        }
    }

    static char floor_char_(Floor fl) {
        switch (fl) {
            case Floor::IDLE: return '.';
            case Floor::USER: return 'U';
            case Floor::FREE_U: return '?';    // deciding whether to grab
            case Floor::SYSTEM: return 'S';
            case Floor::BOTH_S: return '!';    // overlap; classifying
            case Floor::FREE_S: return '_';
        }
        return ' ';
    }

    static void level_meter_(double e_db, char out[11]) {
        // -60 dB .. 0 dB over 10 cells; UTF-8 blocks would be 3 bytes each,
        // keep it ASCII so the buffer math stays honest
        int n = int((e_db + 60.0) / 6.0);
        n = n < 0 ? 0 : (n > 10 ? 10 : n);
        for (int i = 0; i < 10; ++i) out[i] = i < n ? '#' : '.';
        out[10] = 0;
    }

    bool dirty_ = false;
};

}  // namespace vt
