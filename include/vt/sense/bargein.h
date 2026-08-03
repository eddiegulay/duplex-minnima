// Barge-in evidence: combining the two measurements that survive at negative
// near-to-far ratio, where the near end is quieter than our own echo.
//
// Both inputs estimate the SAME physical quantity — the near-to-far power
// ratio, in dB above the baseline this room shows on pure echo — by different
// routes:
//
//   band excess (echo_bands.h)  per-band, weighted by measured cancellability.
//                               Sees an interruption that lands in a band where
//                               the echo cancels well, even if it is buried
//                               broadband.
//   NCC excess  (aec.h)         broadband, from correlation structure alone.
//                               Sees an interruption spread thinly across the
//                               spectrum, which the band view averages away.
//
// Two estimators of one quantity combine by averaging, weighted by reliability
// — and both reliabilities are MEASURED rather than chosen. The band estimate
// is trusted in proportion to the total cancellable dB the room offers; the NCC
// estimate in proportion to rho_ref^2, which is literally the fraction of
// microphone power the filter can explain. In a room where nothing cancels,
// both weights go to zero and the detector reports no evidence, which is the
// honest answer rather than a confident wrong one.
//
// This layer measures. It does not decide: the bar, the prior and the stop time
// all live in decide/policy.h, because barge-in is a cost decision now
// (docs/BARGE-IN.md §2.2) and the DECIDE layer owns costs.

#pragma once

#include <algorithm>
#include <cmath>

#include "vt/core/config.h"

namespace vt {

struct BargeInEvidence {
    double band_db = 0.0;     // per-band excess over predicted residual
    double ncc_db = 0.0;      // correlation-derived excess
    double db = 0.0;          // the combined estimate
    double w_band = 0.0;      // reliability of each, for telemetry
    double w_ncc = 0.0;
    bool usable = false;      // false = this room tells us nothing; say so
};

class BargeInFuser {
public:
    // 20 dB of aggregate cancellability is full trust in the band estimate:
    // the best single band ever measured here was 19.6 dB.
    static constexpr double BAND_TRUST_DB = 20.0;

    BargeInEvidence fuse(double band_db, double total_band_weight_db,
                         double ncc_db, double rho_ref) const {
        BargeInEvidence e;
        e.band_db = band_db;
        e.ncc_db = ncc_db;
        e.w_band = std::clamp(total_band_weight_db / BAND_TRUST_DB, 0.0, 1.0);
        e.w_ncc = std::clamp(rho_ref * rho_ref, 0.0, 1.0);
        double w = e.w_band + e.w_ncc;
        if (w < 1e-3) {
            e.db = 0.0;
            e.usable = false;
            return e;
        }
        e.db = (e.w_band * band_db + e.w_ncc * ncc_db) / w;
        e.usable = true;
        return e;
    }
};

}  // namespace vt
