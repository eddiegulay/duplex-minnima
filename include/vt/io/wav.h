// WAV file I/O — the one place that knows the RIFF layout.
//
// Reading: 16-bit LE PCM, mono or stereo. Stereo returns the LEFT channel,
// which is the microphone track in this project's own session recordings, so
// a recorded session can be fed straight back through `--replay`.
//
// Writing: incremental, so a crash still leaves a reviewable file. The header
// is written with a placeholder size and patched on close, which is why
// close() matters (most players tolerate a short RIFF size; Audacity always
// does).

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vt/core/config.h"

namespace vt {

inline std::vector<float> read_wav16(const std::string& path, int expect_sr = SR) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char id[4];
    uint32_t sz;
    f.read(id, 4);                       // RIFF
    f.read(reinterpret_cast<char*>(&sz), 4);
    f.read(id, 4);                       // WAVE
    if (std::string(id, 4) != "WAVE") throw std::runtime_error("not WAVE: " + path);

    uint16_t channels = 1, bits = 16;
    uint32_t sr = SR;
    std::vector<float> out;
    while (f.read(id, 4) && f.read(reinterpret_cast<char*>(&sz), 4)) {
        std::string chunk(id, 4);
        if (chunk == "fmt ") {
            std::vector<char> fmt(sz);
            f.read(fmt.data(), sz);
            channels = *reinterpret_cast<uint16_t*>(&fmt[2]);
            sr = *reinterpret_cast<uint32_t*>(&fmt[4]);
            bits = *reinterpret_cast<uint16_t*>(&fmt[14]);
        } else if (chunk == "data") {
            if (bits != 16 || channels < 1 || channels > 2 ||
                int(sr) != expect_sr)
                throw std::runtime_error("unexpected wav format in " + path);
            std::vector<int16_t> raw(sz / 2);
            f.read(reinterpret_cast<char*>(raw.data()), sz);
            out.resize(raw.size() / channels);
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = float(raw[i * channels]) / 32768.0f;
            return out;
        } else {
            f.seekg(sz + (sz & 1), std::ios::cur);
        }
    }
    throw std::runtime_error("no data chunk in " + path);
}

// Both channels of a session recording: left = microphone, right = exactly what
// we played. The echo diagnostics need the pair, not the mix -- the whole point
// of writing the reference alongside the mic is that the echo path can be
// measured after the fact (docs/BARGE-IN.md B0).
struct StereoWav {
    std::vector<float> left, right;
};

inline StereoWav read_wav16_stereo(const std::string& path, int expect_sr = SR) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char id[4];
    uint32_t sz;
    f.read(id, 4);
    f.read(reinterpret_cast<char*>(&sz), 4);
    f.read(id, 4);
    if (std::string(id, 4) != "WAVE") throw std::runtime_error("not WAVE: " + path);

    uint16_t channels = 1, bits = 16;
    uint32_t sr = SR;
    StereoWav out;
    while (f.read(id, 4) && f.read(reinterpret_cast<char*>(&sz), 4)) {
        std::string chunk(id, 4);
        if (chunk == "fmt ") {
            std::vector<char> fmt(sz);
            f.read(fmt.data(), sz);
            channels = *reinterpret_cast<uint16_t*>(&fmt[2]);
            sr = *reinterpret_cast<uint32_t*>(&fmt[4]);
            bits = *reinterpret_cast<uint16_t*>(&fmt[14]);
        } else if (chunk == "data") {
            if (bits != 16 || channels != 2 || int(sr) != expect_sr)
                throw std::runtime_error("expected 16-bit stereo " +
                                         std::to_string(expect_sr) + " Hz: " +
                                         path);
            std::vector<int16_t> raw(sz / 2);
            f.read(reinterpret_cast<char*>(raw.data()), sz);
            size_t n = raw.size() / 2;
            out.left.resize(n);
            out.right.resize(n);
            for (size_t i = 0; i < n; ++i) {
                out.left[i] = float(raw[i * 2]) / 32768.0f;
                out.right[i] = float(raw[i * 2 + 1]) / 32768.0f;
            }
            return out;
        } else {
            f.seekg(sz + (sz & 1), std::ios::cur);
        }
    }
    throw std::runtime_error("no data chunk in " + path);
}


class WavWriter {
public:
    WavWriter(const std::string& path, int sr = SR, int channels = 2)
        : sr_(sr), channels_(channels) {
        f_ = std::fopen(path.c_str(), "wb");
        if (f_) write_header_(0);
    }

    ~WavWriter() { close(); }

    // one block; one array per channel, padded to the longest
    void write(const float* l, size_t nl, const float* r, size_t nr) {
        if (!f_) return;
        size_t n = std::max(nl, nr);
        std::vector<int16_t> inter(n * channels_);
        for (size_t i = 0; i < n; ++i) {
            float lv = i < nl ? l[i] : 0.0f;
            float rv = r && i < nr ? r[i] : 0.0f;
            inter[i * 2] = int16_t(std::max(-1.0f, std::min(1.0f, lv)) * 32767.0f);
            inter[i * 2 + 1] = int16_t(std::max(-1.0f, std::min(1.0f, rv)) * 32767.0f);
        }
        std::fwrite(inter.data(), 2, inter.size(), f_);
        frames_ += n;
    }

    void close() {
        if (!f_) return;
        std::fseek(f_, 0, SEEK_SET);
        write_header_(uint32_t(frames_ * channels_ * 2));
        std::fclose(f_);
        f_ = nullptr;
    }

private:
    void write_header_(uint32_t data_bytes) {
        uint32_t byte_rate = uint32_t(sr_) * channels_ * 2;
        uint16_t block_align = uint16_t(channels_ * 2);
        uint32_t riff = 36 + data_bytes;
        std::fwrite("RIFF", 1, 4, f_);
        std::fwrite(&riff, 4, 1, f_);
        std::fwrite("WAVEfmt ", 1, 8, f_);
        uint32_t fmt_sz = 16;
        uint16_t pcm = 1, ch = uint16_t(channels_);
        uint32_t sr = uint32_t(sr_);
        uint16_t bits = 16;
        std::fwrite(&fmt_sz, 4, 1, f_);
        std::fwrite(&pcm, 2, 1, f_);
        std::fwrite(&ch, 2, 1, f_);
        std::fwrite(&sr, 4, 1, f_);
        std::fwrite(&byte_rate, 4, 1, f_);
        std::fwrite(&block_align, 2, 1, f_);
        std::fwrite(&bits, 2, 1, f_);
        std::fwrite("data", 1, 4, f_);
        std::fwrite(&data_bytes, 4, 1, f_);
    }

    std::FILE* f_ = nullptr;
    int sr_, channels_;
    size_t frames_ = 0;
};

}  // namespace vt
