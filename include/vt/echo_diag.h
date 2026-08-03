// Offline echo-path diagnostics: what the room is actually doing to us.
//
// Every number in docs/BARGE-IN.md §1 was first obtained from throwaway
// scripts, which is how the barge-in path stayed deaf for so long -- ERLE,
// coupling and the calibrated delay were printed once at startup and then
// discarded, so nobody could tell whether the canceller was underperforming or
// already at its ceiling. This module puts those measurements in the repo,
// runnable against any recorded session:
//
//     turn-taker --analyse sessions/live
//
// Four questions, in the order they should be asked when barge-in misbehaves:
//
//   1. How loud is the user, and how loud is what we leave behind? If the user
//      is quieter than the residual echo, no threshold can work and nothing
//      below matters until that is fixed.
//   2. Is the delay right and stable? Note 03 §2.1: below 10 dB ERLE, check the
//      delay estimate first.
//   3. Is the adaptive filter underperforming, or is the echo simply not
//      linearly predictable? A batch-optimal Wiener filter answers this and no
//      amount of staring at the adaptive one does.
//   4. Where in the spectrum does cancellation actually work? The answer is
//      never "uniformly", and a broadband ERLE number hides it.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "vt/core/config.h"
#include "vt/core/fft.h"
#include "vt/io/wav.h"
#include "vt/sense/echo_bands.h"

namespace vt {

// A per-hop label for what was happening, read back from timeline.tsv.
struct DiagLabels {
    std::vector<char> user;       // 1 = VAD said speech
    std::vector<char> playing;    // 1 = we were emitting audio
    std::vector<float> resid_db;  // post-AEC level the VAD saw
    bool ok = false;
};

inline DiagLabels read_timeline_labels(const std::string& path) {
    DiagLabels out;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return out;
    char line[1024];
    if (!std::fgets(line, sizeof line, f)) { std::fclose(f); return out; }
    // header: hop t u_speech u_p u_e_db u_bar_db s_playing s_emitted s_gain ...
    while (std::fgets(line, sizeof line, f)) {
        int hop = 0, u = 0, playing = 0;
        double t = 0, p = 0, e = 0, bar = 0;
        if (std::sscanf(line, "%d\t%lf\t%d\t%lf\t%lf\t%lf\t%d", &hop, &t, &u, &p,
                        &e, &bar, &playing) == 7) {
            out.user.push_back(char(u));
            out.playing.push_back(char(playing));
            out.resid_db.push_back(float(e));
        }
    }
    std::fclose(f);
    out.ok = !out.user.empty();
    return out;
}

// -- small helpers ----------------------------------------------------------

inline double pow_db(const float* x, size_t n) {
    double p = 0;
    for (size_t i = 0; i < n; ++i) p += double(x[i]) * double(x[i]);
    return 10.0 * std::log10(std::max(p / std::max<size_t>(n, 1), 1e-20));
}

inline double median_sorted(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// -- delay, by GCC-PHAT ------------------------------------------------------
//
// Sharper than plain cross-correlation on a reverberant path because it
// discards magnitude and keeps only phase, so a single arrival stays a single
// peak instead of smearing into the reverb tail.
struct DelayEstimate {
    double ms = 0.0;
    double sharpness = 0.0;    // peak height in sigma of the correlation
};

inline DelayEstimate gcc_phat(const float* near, const float* far, size_t n,
                              double max_ms = 300.0, int sr = SR) {
    size_t nfft = next_pow2(2 * n);
    std::vector<double> a(n), b(n);
    for (size_t i = 0; i < n; ++i) { a[i] = near[i]; b[i] = far[i]; }
    auto A = rfft(a, nfft);
    auto B = rfft(b, nfft);
    std::vector<cd> R(A.size());
    for (size_t k = 0; k < A.size(); ++k) {
        cd r = A[k] * std::conj(B[k]);
        double m = std::abs(r);
        R[k] = m > 1e-12 ? r / m : cd(0, 0);
    }
    auto cc = irfft(R, nfft);
    size_t maxlag = std::min(nfft, size_t(max_ms * sr / 1000.0));
    size_t best = 0;
    double bv = -1e30;
    for (size_t i = 0; i < maxlag; ++i)
        if (cc[i] > bv) { bv = cc[i]; best = i; }
    double mean = 0, var = 0;
    for (size_t i = 0; i < nfft; ++i) mean += cc[i];
    mean /= double(nfft);
    for (size_t i = 0; i < nfft; ++i) var += (cc[i] - mean) * (cc[i] - mean);
    var /= double(nfft);
    DelayEstimate d;
    d.ms = double(best) * 1000.0 / sr;
    d.sharpness = (bv - mean) / std::sqrt(std::max(var, 1e-30));
    return d;
}

// -- the linear ceiling ------------------------------------------------------
//
// Solve the Wiener-Hopf equations exactly over the whole window. No adaptive
// algorithm can beat this, so if the adaptive filter is already near it, tuning
// the adaptive filter is wasted work -- which is what the measurement said, and
// it invalidated the obvious plan. Levinson-Durbin because the normal equations
// are Toeplitz: O(M^2) instead of O(M^3), which is the difference between a
// second and a minute at 4800 taps.
inline std::vector<double> solve_toeplitz_sym(const std::vector<double>& r,
                                              const std::vector<double>& b) {
    size_t M = b.size();
    std::vector<double> h(M, 0.0), y(M, 0.0), tmp(M, 0.0);
    if (M == 0 || std::abs(r[0]) < 1e-30) return h;
    h[0] = b[0] / r[0];
    if (M == 1) return h;
    double alpha = -r[1] / r[0], beta = r[0];
    y[0] = alpha;
    for (size_t k = 1; k < M; ++k) {
        beta = (1.0 - alpha * alpha) * beta;
        if (std::abs(beta) < 1e-30) break;
        double dot = 0;
        for (size_t i = 0; i < k; ++i) dot += r[k - i] * h[i];
        double mu = (b[k] - dot) / beta;
        for (size_t i = 0; i < k; ++i) tmp[i] = h[i] + mu * y[k - 1 - i];
        for (size_t i = 0; i < k; ++i) h[i] = tmp[i];
        h[k] = mu;
        if (k + 1 < M) {
            double d2 = 0;
            for (size_t i = 0; i < k; ++i) d2 += r[k - i] * y[i];
            alpha = -(r[k + 1] + d2) / beta;
            for (size_t i = 0; i < k; ++i) tmp[i] = y[i] + alpha * y[k - 1 - i];
            for (size_t i = 0; i < k; ++i) y[i] = tmp[i];
            y[k] = alpha;
        }
    }
    return h;
}

struct WienerCeiling {
    double erle_db = 0.0;
    double peak_tap_ms = 0.0;
};

inline WienerCeiling batch_optimal_erle(const float* near, const float* far,
                                        size_t n, int taps, int sr = SR) {
    size_t M = size_t(taps);
    if (n <= M + 16) return {};
    size_t nfft = next_pow2(2 * n);
    std::vector<double> d(n), x(n);
    double dm = 0, xm = 0;
    for (size_t i = 0; i < n; ++i) { dm += near[i]; xm += far[i]; }
    dm /= double(n);
    xm /= double(n);
    for (size_t i = 0; i < n; ++i) { d[i] = near[i] - dm; x[i] = far[i] - xm; }
    auto D = rfft(d, nfft);
    auto X = rfft(x, nfft);
    std::vector<cd> Rxx(X.size()), Rdx(X.size());
    for (size_t k = 0; k < X.size(); ++k) {
        Rxx[k] = X[k] * std::conj(X[k]);
        Rdx[k] = D[k] * std::conj(X[k]);
    }
    auto rxx = irfft(Rxx, nfft);
    auto rdx = irfft(Rdx, nfft);
    std::vector<double> r(rxx.begin(), rxx.begin() + M + 1);
    std::vector<double> b(rdx.begin(), rdx.begin() + M);
    r[0] *= 1.0 + 1e-5;                        // regularise
    auto h = solve_toeplitz_sym(r, b);

    double dp = 0, ep = 0;
    for (size_t i = M; i < n; ++i) {
        double yh = 0;
        for (size_t k = 0; k < M; ++k) yh += h[k] * x[i - k];
        double e = d[i] - yh;
        dp += d[i] * d[i];
        ep += e * e;
    }
    WienerCeiling w;
    w.erle_db = 10.0 * std::log10(std::max(dp, 1e-30) / std::max(ep, 1e-30));
    size_t pk = 0;
    for (size_t k = 0; k < M; ++k)
        if (std::abs(h[k]) > std::abs(h[pk])) pk = k;
    w.peak_tap_ms = double(pk) * 1000.0 / sr;
    return w;
}

// -- per-band coherence ------------------------------------------------------
//
// MSC bounds cancellation at -10*log10(1 - MSC). This is the measurement that
// says the ceiling is not a scalar, and therefore that the decision should not
// be broadband.
struct BandReport {
    double msc[NBANDS] = {};
    double max_erle_db[NBANDS] = {};
    double user_db[NBANDS] = {};
    double echo_db[NBANDS] = {};
    double room_db[NBANDS] = {};
    double broadband_msc = 0.0;
};

inline BandReport band_report(const StereoWav& wav, const DiagLabels& lab,
                              int delay_n, int sr = SR) {
    constexpr int NF = 512;
    constexpr int NB = NF / 2 + 1;
    std::vector<double> win(NF);
    for (int i = 0; i < NF; ++i)
        win[i] = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / double(NF));
    std::vector<int> bin_band(NB, -1);
    for (int b = 0; b < NB; ++b) {
        double hz = double(b) * sr / double(NF);
        for (int k = 0; k < NBANDS; ++k)
            if (hz >= BAND_EDGE_HZ[k] && hz < BAND_EDGE_HZ[k + 1]) bin_band[b] = k;
    }

    std::vector<double> Pxx(NB, 0), Pdd(NB, 0);
    std::vector<cd> Pxd(NB, cd(0, 0));
    double bu[NBANDS] = {}, be[NBANDS] = {}, br[NBANDS] = {};
    long nu = 0, ne = 0, nr = 0, ncoh = 0;

    size_t hops = std::min(lab.user.size(), wav.left.size() / HOP_N);
    std::vector<double> fd(NF), fx(NF);
    for (size_t h = 0; h + 4 < hops; ++h) {
        size_t off = h * HOP_N;
        if (off + NF > wav.left.size()) break;
        for (int i = 0; i < NF; ++i) fd[i] = wav.left[off + i] * win[i];
        auto D = rfft(fd, NF);

        double bp[NBANDS] = {};
        for (int b = 1; b < NB; ++b)
            if (bin_band[b] >= 0) bp[bin_band[b]] += std::norm(D[b]);

        bool play = lab.playing[h], usr = lab.user[h];
        if (play && !usr) {
            for (int k = 0; k < NBANDS; ++k) be[k] += bp[k];
            ++ne;
            // coherence needs the reference delayed onto the mic
            if (off >= size_t(delay_n) && off + NF <= wav.right.size() + delay_n) {
                size_t xo = off - size_t(delay_n);
                if (xo + NF <= wav.right.size()) {
                    for (int i = 0; i < NF; ++i) fx[i] = wav.right[xo + i] * win[i];
                    auto X = rfft(fx, NF);
                    for (int b = 0; b < NB; ++b) {
                        Pxx[b] += std::norm(X[b]);
                        Pdd[b] += std::norm(D[b]);
                        Pxd[b] += D[b] * std::conj(X[b]);
                    }
                    ++ncoh;
                }
            }
        } else if (!play && usr) {
            for (int k = 0; k < NBANDS; ++k) bu[k] += bp[k];
            ++nu;
        } else if (!play && !usr) {
            for (int k = 0; k < NBANDS; ++k) br[k] += bp[k];
            ++nr;
        }
    }

    BandReport rep;
    auto db = [](double v) { return 10.0 * std::log10(std::max(v, 1e-30)); };
    double msc_sum[NBANDS] = {};
    int msc_n[NBANDS] = {};
    double all_num = 0, all_den = 0;
    for (int b = 0; b < NB; ++b) {
        if (bin_band[b] < 0 || ncoh == 0) continue;
        double m = std::norm(Pxd[b]) / std::max(Pxx[b] * Pdd[b], 1e-30);
        msc_sum[bin_band[b]] += std::min(m, 1.0);
        ++msc_n[bin_band[b]];
        all_num += std::min(m, 1.0);
        all_den += 1.0;
    }
    for (int k = 0; k < NBANDS; ++k) {
        rep.msc[k] = msc_n[k] ? msc_sum[k] / msc_n[k] : 0.0;
        rep.max_erle_db[k] = -10.0 * std::log10(std::max(1.0 - rep.msc[k], 1e-3));
        rep.user_db[k] = db(nu ? bu[k] / double(nu) : 0.0);
        rep.echo_db[k] = db(ne ? be[k] / double(ne) : 0.0);
        rep.room_db[k] = db(nr ? br[k] / double(nr) : 0.0);
    }
    rep.broadband_msc = all_den > 0 ? all_num / all_den : 0.0;
    return rep;
}

// -- the report --------------------------------------------------------------

inline bool analyse_echo(const std::string& dir) {
    StereoWav wav;
    try {
        wav = read_wav16_stereo(dir + "/session.wav");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "analyse: %s\n", e.what());
        return false;
    }
    DiagLabels lab = read_timeline_labels(dir + "/timeline.tsv");
    if (!lab.ok) {
        std::fprintf(stderr, "analyse: no usable %s/timeline.tsv\n", dir.c_str());
        return false;
    }
    size_t hops = std::min(lab.user.size(), wav.left.size() / HOP_N);
    std::printf("\necho path diagnostics  (%s, %.1f s)\n", dir.c_str(),
                double(hops) * HOP_S);

    // 1. levels ------------------------------------------------------------
    std::vector<double> echo_raw, user_lvl, resid, room;
    for (size_t h = 0; h < hops; ++h) {
        const float* p = wav.left.data() + h * HOP_N;
        double lv = pow_db(p, HOP_N);
        if (lab.playing[h] && !lab.user[h]) {
            echo_raw.push_back(lv);
            resid.push_back(lab.resid_db[h]);
        } else if (!lab.playing[h] && lab.user[h]) {
            user_lvl.push_back(lv);
        } else if (!lab.playing[h] && !lab.user[h]) {
            room.push_back(lv);
        }
    }
    double m_echo = median_sorted(echo_raw), m_user = median_sorted(user_lvl);
    double m_res = median_sorted(resid), m_room = median_sorted(room);
    std::printf("\n  levels (median dBFS)\n");
    std::printf("    raw mic while we speak   %7.1f   (n=%zu)\n", m_echo,
                echo_raw.size());
    std::printf("    post-AEC residual        %7.1f\n", m_res);
    std::printf("    your voice               %7.1f   (n=%zu)\n", m_user,
                user_lvl.size());
    std::printf("    room                     %7.1f\n", m_room);
    if (!echo_raw.empty() && !user_lvl.empty()) {
        std::printf("    live ERLE                %7.1f dB\n", m_echo - m_res);
        double margin = m_user - m_res;
        std::printf("    your voice vs residual   %+7.1f dB   %s\n", margin,
                    margin < 0 ? "<- NEGATIVE: no level threshold can work here"
                               : "");
    }

    // 2. delay -------------------------------------------------------------
    std::printf("\n  delay (GCC-PHAT over echo-only windows)\n");
    std::vector<double> lags;
    for (size_t h = 0; h + 50 < hops; h += 50) {
        bool clean = true;
        for (size_t i = h; i < h + 50; ++i)
            if (!lab.playing[i] || lab.user[i]) { clean = false; break; }
        if (!clean) continue;
        size_t off = h * HOP_N, n = 50 * HOP_N;
        if (off + n + 4800 > wav.left.size()) break;
        DelayEstimate d = gcc_phat(wav.left.data() + off, wav.right.data() + off,
                                   n);
        if (d.sharpness > 10.0) lags.push_back(d.ms);
    }
    int delay_n = 0;
    if (lags.empty()) {
        std::printf("    no clean echo-only window long enough to measure\n");
    } else {
        // Robust spread, not min/max. GCC-PHAT occasionally locks onto lag 0 in
        // a window where something other than our echo dominates the mic, and
        // one such window would otherwise be reported as clock drift -- a
        // wrong diagnosis that sends you off building resampling you do not
        // need. Drift is a MAJORITY of windows moving together.
        double med = median_sorted(lags);
        delay_n = int(med * SR / 1000.0);
        std::vector<double> inliers;
        for (double l : lags)
            if (std::abs(l - med) < 2.0) inliers.push_back(l);
        double lo = *std::min_element(inliers.begin(), inliers.end());
        double hi = *std::max_element(inliers.begin(), inliers.end());
        double frac = double(inliers.size()) / double(lags.size());
        std::printf("    %.1f ms   (%zu/%zu windows agree within 2 ms, "
                    "spread %.1f-%.1f ms)\n",
                    med, inliers.size(), lags.size(), lo, hi);
        std::printf("    %s\n",
                    frac >= 0.9
                        ? "stable: no clock drift, no need to track it"
                        : "UNSTABLE: the delay is moving -- check for clock drift");
    }

    // 3. the linear ceiling -------------------------------------------------
    size_t best_off = 0, best_len = 0, cur = 0;
    for (size_t h = 0; h <= hops; ++h) {
        bool ok = h < hops && lab.playing[h] && !lab.user[h];
        if (ok) ++cur;
        else {
            if (cur > best_len) { best_len = cur; best_off = h - cur; }
            cur = 0;
        }
    }
    if (best_len >= 100) {
        size_t off = best_off * HOP_N, n = best_len * HOP_N;
        n = std::min(n, wav.left.size() - off);
        std::printf("\n  linear cancellation ceiling  (batch-optimal Wiener "
                    "filter, %.2f s window)\n", double(n) / SR);
        std::printf("    an adaptive filter cannot beat these numbers\n");
        for (int ms : {70, 100, 200, 300}) {
            WienerCeiling w = batch_optimal_erle(wav.left.data() + off,
                                                 wav.right.data() + off, n,
                                                 ms * SR / 1000);
            std::printf("    %3d ms of taps   %6.1f dB   (impulse peak at "
                        "%.1f ms)\n", ms, w.erle_db, w.peak_tap_ms);
        }
    }

    // 4. per band -----------------------------------------------------------
    BandReport rep = band_report(wav, lab, delay_n);
    std::printf("\n  per band  (coherence bounds what any linear filter can do)\n");
    std::printf("    %-13s %6s %9s %8s %8s %10s\n", "band", "MSC", "max ERLE",
                "you", "echo", "you-resid");
    for (int k = 0; k < NBANDS; ++k) {
        double res_db = rep.echo_db[k] - rep.max_erle_db[k];
        std::printf("    %5.0f-%5.0f Hz %6.3f %8.1f  %8.1f %8.1f %+9.1f\n",
                    BAND_EDGE_HZ[k], BAND_EDGE_HZ[k + 1], rep.msc[k],
                    rep.max_erle_db[k], rep.user_db[k], rep.echo_db[k],
                    rep.user_db[k] - res_db);
    }
    std::printf("    %-13s %6.3f %8.1f\n", "broadband", rep.broadband_msc,
                -10.0 * std::log10(std::max(1.0 - rep.broadband_msc, 1e-3)));
    std::printf("\n  the rightmost column is what the barge-in detector works "
                "with.\n  positive somewhere = barge-in is possible; negative "
                "everywhere = turn\n  the agent down (--gain) or use "
                "headphones.\n\n");
    return true;
}

}  // namespace vt
