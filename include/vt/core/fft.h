// In-tree FFT: iterative radix-2 Cooley-Tukey, power-of-2 sizes only.
//
// Three call sites, all naturally power-of-2: the feature extractor (1024-point
// spectrum shared by band energy and the autocorrelation), the MDF echo
// canceller (512), and the delay-calibration cross-correlation (next pow2 of
// the chirp + recording). Keeping the transform in-tree is what keeps the build
// a one-liner; keeping it radix-2-only is what keeps it 100 lines.

#pragma once

#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace vt {

using cd = std::complex<double>;

inline bool is_pow2(size_t n) { return n && (n & (n - 1)) == 0; }

inline size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

namespace detail {
// Twiddle table for size n: w[k] = exp(-i*2*pi*k/n), k < n/2. Cached per size;
// every size used here recurs every 10 ms hop, so the cache pays for itself
// within the first frame.
inline const std::vector<cd>& twiddles(size_t n) {
    static std::unordered_map<size_t, std::vector<cd>> cache;
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    std::vector<cd> w(n / 2);
    for (size_t k = 0; k < n / 2; ++k) {
        double a = -2.0 * M_PI * double(k) / double(n);
        w[k] = cd(std::cos(a), std::sin(a));
    }
    return cache.emplace(n, std::move(w)).first->second;
}
}  // namespace detail

// In-place complex FFT (inverse leaves the 1/n scaling to the caller).
inline void fft(std::vector<cd>& a, bool inverse = false) {
    const size_t n = a.size();
    assert(is_pow2(n));
    if (n < 2) return;

    for (size_t i = 1, j = 0; i < n; ++i) {          // bit-reversal permutation
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    const auto& w = detail::twiddles(n);
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t stride = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; ++k) {
                cd tw = w[k * stride];
                if (inverse) tw = std::conj(tw);
                cd u = a[i + k];
                cd v = a[i + k + len / 2] * tw;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }
}

// Real forward transform: x (len samples, zero-padded to n) -> n/2+1 bins.
inline std::vector<cd> rfft(const double* x, size_t len, size_t n) {
    assert(is_pow2(n));
    std::vector<cd> a(n, cd(0.0, 0.0));
    const size_t m = len < n ? len : n;
    for (size_t i = 0; i < m; ++i) a[i] = cd(x[i], 0.0);
    fft(a, false);
    a.resize(n / 2 + 1);
    return a;
}

inline std::vector<cd> rfft(const std::vector<double>& x, size_t n) {
    return rfft(x.data(), x.size(), n);
}

// Inverse of rfft: n/2+1 bins -> n real samples (with the 1/n scaling applied).
inline std::vector<double> irfft(const std::vector<cd>& X, size_t n) {
    assert(is_pow2(n));
    assert(X.size() == n / 2 + 1);
    std::vector<cd> a(n);
    for (size_t k = 0; k <= n / 2; ++k) a[k] = X[k];
    for (size_t k = n / 2 + 1; k < n; ++k) a[k] = std::conj(X[n - k]);
    fft(a, true);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = a[i].real() / double(n);
    return out;
}

}  // namespace vt
