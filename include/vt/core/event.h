// Events: the one currency between SENSE, DECIDE, the session, the recorder
// and the UI. A small fixed shape instead of a dict: a kind, an engine time,
// a handful of numeric fields, and one optional string.

#pragma once

#include <map>
#include <sstream>
#include <string>

namespace vt {

struct Event {
    std::string kind;
    double t = 0.0;                       // engine time (sample-derived), seconds
    std::map<std::string, double> num;    // numeric payload (latency_ms, cues, ...)
    std::string text;                     // optional (tts text, error, ...)

    double get(const std::string& k, double dflt = 0.0) const {
        auto it = num.find(k);
        return it == num.end() ? dflt : it->second;
    }

    std::string to_json() const {
        std::ostringstream o;
        o.setf(std::ios::fixed);
        o.precision(3);
        o << "{\"kind\":\"" << kind << "\",\"t\":" << t;
        for (const auto& [k, v] : num) {
            o << ",\"" << k << "\":";
            if (v == (long long)v) o << (long long)v;
            else o << v;
        }
        if (!text.empty()) {
            o << ",\"text\":\"";
            for (char c : text) {
                if (c == '"' || c == '\\') o << '\\' << c;
                else if (c == '\n') o << "\\n";
                else o << c;
            }
            o << "\"";
        }
        o << "}";
        return o.str();
    }
};

}  // namespace vt
