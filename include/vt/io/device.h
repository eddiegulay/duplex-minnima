// Duplex audio I/O (miniaudio).
//
// The one rule that matters: THE AUDIO CALLBACK DOES NO DSP. It copies the
// input block into a ring, pulls the next output block from the playback
// buffer, and returns. It runs on CoreAudio's real-time thread with a hard
// 10 ms deadline; a miss is a dropout that silently corrupts the energy trace
// the noise floor tracks. The callback allocates nothing and takes only the
// playback buffer's tiny mutex.
//
// The playback side keeps the exact samples it emitted in far_ring. That is
// the echo canceller's reference signal — you cannot cancel an echo you do not
// have a clean copy of, and taking the copy anywhere other than the callback
// loses the alignment that makes cancellation possible.
//
// PlaybackBuffer::cancel() returns the exact number of samples emitted before
// stopping: THE truncation point. Getting it from here — the only place that
// knows what left the speaker — rather than from a timer is the difference
// between a correct dialogue context and a plausible-looking one.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "vt/core/config.h"

#include "miniaudio/miniaudio.h"

namespace vt {

// Single-producer / single-consumer float ring buffer.
class Ring {
public:
    explicit Ring(size_t capacity) : buf_(capacity, 0.0f), cap_(capacity) {}

    // returns the number of samples dropped (overrun)
    size_t write(const float* x, size_t n) {
        if (n >= cap_) { x += n - cap_; n = cap_; }
        size_t w = w_.load(std::memory_order_relaxed);
        size_t end = w + n;
        if (end <= cap_) {
            std::memcpy(&buf_[w], x, n * sizeof(float));
        } else {
            size_t k = cap_ - w;
            std::memcpy(&buf_[w], x, k * sizeof(float));
            std::memcpy(&buf_[0], x + k, (end - cap_) * sizeof(float));
        }
        w_.store(end % cap_, std::memory_order_release);
        size_t avail = (w_.load(std::memory_order_relaxed) -
                        r_.load(std::memory_order_acquire) + cap_) % cap_;
        size_t dropped = 0;
        if (avail < n) {                     // writer lapped the reader
            dropped = n - avail;
            r_.store((w_.load(std::memory_order_relaxed) + 1) % cap_,
                     std::memory_order_release);
        }
        return dropped;
    }

    size_t available() const {
        return (w_.load(std::memory_order_acquire) -
                r_.load(std::memory_order_acquire) + cap_) % cap_;
    }

    size_t read(float* out, size_t n) {
        size_t avail = available();
        n = std::min(n, avail);
        if (n == 0) return 0;
        size_t r = r_.load(std::memory_order_relaxed);
        size_t end = r + n;
        if (end <= cap_) {
            std::memcpy(out, &buf_[r], n * sizeof(float));
        } else {
            size_t k = cap_ - r;
            std::memcpy(out, &buf_[r], k * sizeof(float));
            std::memcpy(out + k, &buf_[0], (end - cap_) * sizeof(float));
        }
        r_.store(end % cap_, std::memory_order_release);
        return n;
    }

private:
    std::vector<float> buf_;
    size_t cap_;
    std::atomic<size_t> w_{0}, r_{0};
};

// What the system is currently saying, consumed block by block.
class PlaybackBuffer {
public:
    void set(std::vector<float> audio) {
        std::lock_guard<std::mutex> g(m_);
        data_ = std::move(audio);
        pos_ = 0;
        duck_ = duck_target_ = 1.0;        // a new utterance starts un-ducked
    }

    // The duck gain is applied HERE and nowhere else. DuplexAudio's callback
    // writes far_ring from this function's output, so the AEC reference is the
    // post-duck signal by construction. Ducking at synthesis time, or anywhere
    // after the ring write, would leave the canceller referencing a signal
    // 12 dB louder than the one in the room and collapse ERLE at exactly the
    // moment barge-in needs it -- see docs/BARGE-IN.md B2.
    void pull(float* out, size_t n) {
        std::lock_guard<std::mutex> g(m_);
        size_t i = 0;
        for (; i < n && pos_ < data_.size(); ++i, ++pos_) {
            out[i] = data_[pos_] * float(step_gain_());
        }
        for (; i < n; ++i) {
            step_gain_();          // keep ramping through silence
            out[i] = 0.0f;
        }
    }

    // target 1.0 = normal, <1 = ducked. Ramped, never stepped: a step is a
    // click, and a click is broadband energy straight into the detector this
    // duck exists to help.
    void set_duck(double target, double ramp_s) {
        std::lock_guard<std::mutex> g(m_);
        duck_target_ = target;
        double per = ramp_s > 0 ? 1.0 / (ramp_s * SR) : 1.0;
        duck_rate_ = std::max(per, 1e-6);
    }

    double duck_gain() const {
        std::lock_guard<std::mutex> g(m_);
        return duck_;
    }

    // stop immediately; returns samples emitted before stopping
    size_t cancel() {
        std::lock_guard<std::mutex> g(m_);
        size_t emitted = pos_;
        data_.clear();
        pos_ = 0;
        duck_ = duck_target_ = 1.0;
        return emitted;
    }

    bool active() const {
        std::lock_guard<std::mutex> g(m_);
        return pos_ < data_.size();
    }

    // Non-destructive read of the same count cancel() returns. cancel() is the
    // truncation payload and consumes the buffer; the timeline needs to sample
    // this every hop without disturbing playback.
    size_t emitted() const {
        std::lock_guard<std::mutex> g(m_);
        return pos_;
    }

    double remaining_s() const {
        std::lock_guard<std::mutex> g(m_);
        return double(data_.size() > pos_ ? data_.size() - pos_ : 0) / SR;
    }

private:
    // one linear ramp step towards the target; caller holds the lock
    double step_gain_() {
        if (duck_ < duck_target_) duck_ = std::min(duck_target_, duck_ + duck_rate_);
        else if (duck_ > duck_target_) duck_ = std::max(duck_target_, duck_ - duck_rate_);
        return duck_;
    }

    mutable std::mutex m_;
    std::vector<float> data_;
    size_t pos_ = 0;
    double duck_ = 1.0, duck_target_ = 1.0, duck_rate_ = 1.0;
};

struct AudioStats {
    std::atomic<long> dropped{0};
    std::atomic<long> blocks{0};
};

class DuplexAudio {
public:
    explicit DuplexAudio(const AudioCfg& cfg)
        : near_ring(size_t(cfg.ring_seconds * SR)),
          far_ring(size_t(cfg.ring_seconds * SR)), cfg_(cfg) {}

    ~DuplexAudio() { stop(); }

    Ring near_ring;                 // microphone
    Ring far_ring;                  // exactly what we played (AEC reference)
    PlaybackBuffer playback;
    AudioStats stats;

    void start() {
        ma_device_config c = ma_device_config_init(ma_device_type_duplex);
        c.sampleRate = SR;
        c.capture.format = ma_format_f32;
        c.capture.channels = 1;
        c.playback.format = ma_format_f32;
        c.playback.channels = 1;
        c.periodSizeInFrames = HOP_N;
        c.dataCallback = &DuplexAudio::callback_;
        c.pUserData = this;

        if (ma_device_init(nullptr, &c, &device_) != MA_SUCCESS)
            throw std::runtime_error("audio device init failed "
                                     "(microphone permission?)");
        if (ma_device_start(&device_) != MA_SUCCESS) {
            ma_device_uninit(&device_);
            throw std::runtime_error("audio device start failed");
        }
        started_ = true;
    }

    void stop() {
        if (started_) {
            ma_device_uninit(&device_);
            started_ = false;
        }
    }

    // drain up to n samples of aligned (near, far)
    size_t read(float* near, float* far, size_t n) {
        size_t avail = std::min(near_ring.available(), far_ring.available());
        n = std::min(n, avail);
        if (n == 0) return 0;
        near_ring.read(near, n);
        far_ring.read(far, n);
        return n;
    }

    size_t available() const {
        return std::min(near_ring.available(), far_ring.available());
    }

    void speak(std::vector<float> audio) { playback.set(std::move(audio)); }

    // stop playback; returns seconds actually spoken
    double cancel() { return double(playback.cancel()) / SR; }

private:
    static void callback_(ma_device* dev, void* out_v, const void* in_v,
                          ma_uint32 frames) {
        auto* self = static_cast<DuplexAudio*>(dev->pUserData);
        auto* out = static_cast<float*>(out_v);
        auto* in = static_cast<const float*>(in_v);

        self->playback.pull(out, frames);
        // The microphone is captured unconditionally, including while we are
        // speaking. There is no mute path here on purpose: muting the mic
        // during playback makes barge-in structurally impossible, and that
        // half-duplex behaviour reappearing on a system that nominally has
        // echo cancellation is (per note 02) the usual reason barge-in "stops
        // working". Overlap is handled by cancelling the echo, never by
        // refusing to listen.
        self->stats.dropped += long(self->near_ring.write(in, frames));
        self->far_ring.write(out, frames);
        ++self->stats.blocks;
    }

    AudioCfg cfg_;
    ma_device device_{};
    bool started_ = false;
};

}  // namespace vt
