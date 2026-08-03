// Text to speech via macOS `say`, rendered to 16 kHz mono float.
//
// `say -o file.aiff` then `afconvert` to 16 kHz mono LEI16. Both ship with
// macOS: no model to download, no network call — which matters, because this
// prototype's entire claim is that it does conversational turn-taking with no
// learned components anywhere in the loop.
//
// Synthesis is cached by (text, voice, rate). A `say` subprocess takes
// 100–400 ms, which would stall the engine loop for tens of hops; the session
// pre-renders the script agent's known lines at startup so the demo path never
// pays it live (PLAN.md D5).

#pragma once

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "vt/core/config.h"
#include "vt/io/wav.h"

namespace vt {

class Tts {
public:
    explicit Tts(const AgentCfg& cfg) : voice_(cfg.voice), rate_(cfg.rate_wpm) {
        const char* home = std::getenv("HOME");
        cache_dir_ = std::string(home ? home : "/tmp") +
                     "/.cache/voice-turns-cpp/tts";
        mkdirs_(cache_dir_);
        available_ = std::system("command -v say >/dev/null 2>&1 && "
                                 "command -v afconvert >/dev/null 2>&1") == 0;
    }

    bool available() const { return available_; }

    // Blocking synthesis; cached in memory and on disk.
    std::vector<float> synth(const std::string& text) {
        std::string key = key_(text);
        {
            std::lock_guard<std::mutex> g(m_);
            auto it = mem_.find(key);
            if (it != mem_.end()) return it->second;
        }

        std::string wav = cache_dir_ + "/" + key + ".wav";
        struct stat st{};
        if (stat(wav.c_str(), &st) != 0) {
            if (!available_)
                throw std::runtime_error("`say`/`afconvert` not found (macOS only)");
            std::string aiff = cache_dir_ + "/" + key + ".aiff";
            std::string txt = cache_dir_ + "/" + key + ".txt";
            {   // pass the text via a file: no shell-quoting edge cases
                std::ofstream o(txt);
                o << text;
            }
            std::ostringstream c1, c2;
            c1 << "say -v '" << voice_ << "' -r " << rate_ << " -o '" << aiff
               << "' -f '" << txt << "' 2>/dev/null";
            c2 << "afconvert -f WAVE -d LEI16@" << SR << " -c 1 '" << aiff
               << "' '" << wav << "' 2>/dev/null";
            if (std::system(c1.str().c_str()) != 0 ||
                std::system(c2.str().c_str()) != 0) {
                std::remove(aiff.c_str());
                std::remove(txt.c_str());
                throw std::runtime_error("TTS synthesis failed");
            }
            std::remove(aiff.c_str());
            std::remove(txt.c_str());
        }

        auto audio = read_wav16(wav);
        std::lock_guard<std::mutex> g(m_);
        mem_[key] = audio;
        return audio;
    }

private:
    static void mkdirs_(const std::string& path) {
        std::string p;
        for (size_t i = 0; i < path.size(); ++i) {
            p += path[i];
            if (path[i] == '/' || i + 1 == path.size()) mkdir(p.c_str(), 0755);
        }
    }

    std::string key_(const std::string& text) const {   // FNV-1a
        std::string s = text + "|" + voice_ + "|" + std::to_string(rate_) + "|" +
                        std::to_string(SR);
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
        char buf[17];
        std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)h);
        return buf;
    }

    std::string voice_;
    int rate_;
    std::string cache_dir_;
    bool available_ = false;
    std::mutex m_;
    std::map<std::string, std::vector<float>> mem_;
};

}  // namespace vt
