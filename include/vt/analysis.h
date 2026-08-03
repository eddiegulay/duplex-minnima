// Deriving conversational structure from the two activity lanes.
//
// The definitions are dGSLM's (Nguyen et al., TACL 11, 2023), implemented as
// written, because they are the cleanest published statement of the semantics:
//
//   "we define an Inter-Pausal Unit (IPU) as continuous stretch of speech in
//    one speaker's channel, delimited by a VAD silence of more than 200 ms on
//    both side. We define silence as sections of the recording with no voice
//    signals on either channel and overlap as sections where there are voice
//    signals on both channels. Silences can be subdivided into gaps (when it
//    occurs between two IPUs by distinct speakers) and pauses (when they occur
//    for the same speaker)."
//
// The gap/pause distinction is the whole point. Heldner & Edlund (2010)
// measured between-speaker gaps at 110-318 ms and within-speaker pauses at
// 470-640 ms -- inverted relative to intuition, which is why no silence
// threshold can separate them and why this project uses a cost policy instead.
// Recovering both distributions from a real session is what lets mu_pause be
// fitted to THIS user rather than inherited from a Swedish/English corpus.
//
// VAD hygiene before segmenting is also theirs: bridge silences shorter than
// 180 ms, drop bursts shorter than 90 ms. Applied to the user lane only -- the
// system lane is exact and needs no cleaning.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "vt/timeline.h"

namespace vt {

enum class SilenceKind { Gap, Pause, Unknown };

struct Silence {
    double t0 = 0, t1 = 0;
    SilenceKind kind = SilenceKind::Unknown;
    double dur() const { return t1 - t0; }
};

struct Span {
    double t0 = 0, t1 = 0;
    double dur() const { return t1 - t0; }
};

struct TimelineStats {
    double total_s = 0;
    // ITU-T P.59 occupancy
    double t_mutual_silence = 0, t_user_only = 0, t_system_only = 0,
           t_double_talk = 0;
    std::vector<Span> user_ipus, system_ipus, overlaps;
    std::vector<Silence> silences;

    std::vector<double> durations(SilenceKind k) const {
        std::vector<double> v;
        for (const auto& s : silences)
            if (s.kind == k) v.push_back(s.dur());
        return v;
    }
};

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0;
    for (double x : v) s += x;
    return s / double(v.size());
}

namespace detail {

// bridge short silences, then drop short bursts (Heldner & Edlund order)
inline void hygiene(std::vector<char>& a, int bridge_hops, int min_hops) {
    const size_t n = a.size();
    for (size_t i = 0; i < n;) {           // bridge
        if (a[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && !a[j]) ++j;
        bool interior = i > 0 && j < n;
        if (interior && int(j - i) < bridge_hops)
            for (size_t k = i; k < j; ++k) a[k] = 1;
        i = j;
    }
    for (size_t i = 0; i < n;) {           // drop
        if (!a[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && a[j]) ++j;
        if (int(j - i) < min_hops)
            for (size_t k = i; k < j; ++k) a[k] = 0;
        i = j;
    }
}

// contiguous active runs, merged across separations shorter than merge_hops
inline std::vector<Span> runs_of(const std::vector<char>& a, int merge_hops) {
    std::vector<Span> out;
    const size_t n = a.size();
    for (size_t i = 0; i < n;) {
        if (!a[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && a[j]) ++j;
        Span s{double(i) * HOP_S, double(j) * HOP_S};
        if (!out.empty() && (s.t0 - out.back().t1) < merge_hops * HOP_S)
            out.back().t1 = s.t1;
        else
            out.push_back(s);
        i = j;
    }
    return out;
}

}  // namespace detail

// bridge 180 ms, drop 90 ms, IPU merge 200 ms
inline TimelineStats analyse(const std::vector<Tick>& ticks,
                             int bridge_hops = 18, int min_hops = 9,
                             int ipu_merge_hops = 20) {
    TimelineStats st;
    const size_t n = ticks.size();
    st.total_s = double(n) * HOP_S;
    if (n == 0) return st;

    std::vector<char> u(n), s(n);
    for (size_t i = 0; i < n; ++i) {
        u[i] = char(ticks[i].user.speech);
        s[i] = char(ticks[i].sys.playing);       // exact; no hygiene
    }
    detail::hygiene(u, bridge_hops, min_hops);

    for (size_t i = 0; i < n; ++i) {
        switch (joint_of(u[i], s[i])) {
            case Joint::MutualSilence: st.t_mutual_silence += HOP_S; break;
            case Joint::UserOnly: st.t_user_only += HOP_S; break;
            case Joint::SystemOnly: st.t_system_only += HOP_S; break;
            case Joint::DoubleTalk: st.t_double_talk += HOP_S; break;
        }
    }

    st.user_ipus = detail::runs_of(u, ipu_merge_hops);
    st.system_ipus = detail::runs_of(s, ipu_merge_hops);

    std::vector<char> both(n);
    for (size_t i = 0; i < n; ++i) both[i] = char(u[i] && s[i]);
    st.overlaps = detail::runs_of(both, 0);

    // silences, classified by whether the speaker changed across them
    std::vector<char> quiet(n);
    for (size_t i = 0; i < n; ++i) quiet[i] = char(!u[i] && !s[i]);
    for (size_t i = 0; i < n;) {
        if (!quiet[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && quiet[j]) ++j;

        // Who spoke last before, and who speaks first after? With overlap both
        // lanes can be active, so we compare the LAST active hop of each lane
        // rather than looking at a single run. Ties (both ended on the same
        // hop) are left Unknown rather than guessed -- they are rare and a
        // wrong label here would corrupt the calibration corpus.
        long lu = -1, ls = -1;
        for (long k = long(i) - 1; k >= 0; --k) {
            if (lu < 0 && u[k]) lu = k;
            if (ls < 0 && s[k]) ls = k;
            if (lu >= 0 && ls >= 0) break;
        }
        long fu = -1, fs = -1;
        for (size_t k = j; k < n; ++k) {
            if (fu < 0 && u[k]) fu = long(k);
            if (fs < 0 && s[k]) fs = long(k);
            if (fu >= 0 && fs >= 0) break;
        }

        Silence sil{double(i) * HOP_S, double(j) * HOP_S, SilenceKind::Unknown};
        bool have_prev = lu >= 0 || ls >= 0;
        bool have_next = fu >= 0 || fs >= 0;
        if (have_prev && have_next && lu != ls) {
            int prev = lu > ls ? 0 : 1;                     // 0 = user
            int next;
            if (fu < 0) next = 1;
            else if (fs < 0) next = 0;
            else if (fu == fs) next = -1;
            else next = fu < fs ? 0 : 1;
            if (next >= 0)
                sil.kind = (prev == next) ? SilenceKind::Pause : SilenceKind::Gap;
        }
        st.silences.push_back(sil);
        i = j;
    }
    return st;
}

// Labelled silences for CostPolicy::calibrate: (duration, was_turn_end).
// A gap IS a turn end (the other party took over); a pause is not.
inline std::vector<std::pair<double, bool>> calibration_pairs(
    const TimelineStats& st) {
    std::vector<std::pair<double, bool>> out;
    for (const auto& s : st.silences) {
        if (s.kind == SilenceKind::Gap) out.emplace_back(s.dur(), true);
        else if (s.kind == SilenceKind::Pause) out.emplace_back(s.dur(), false);
    }
    return out;
}

// RTTM (NIST Rich Transcription Time Marked): a flat, line-oriented segment
// list, ten space-delimited fields. It is the sparse dual of the dense lanes
// above -- overlap is implicit in intersecting spans and silence is simply the
// absence of records -- but it is what the diarization toolchain (dscore,
// md-eval) reads, so exporting it costs nothing and buys those tools.
inline bool write_rttm(const std::string& path, const std::string& file_id,
                       const TimelineStats& st) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    auto emit = [&](const std::vector<Span>& v, const char* who) {
        for (const Span& s : v)
            std::fprintf(f,
                         "SPEAKER %s 1 %.3f %.3f <NA> <NA> %s <NA> <NA>\n",
                         file_id.c_str(), s.t0, s.dur(), who);
    };
    emit(st.user_ipus, "user");
    emit(st.system_ipus, "system");
    std::fclose(f);
    return true;
}

}  // namespace vt
