// Test runner: runs every registered suite in registration order and reports
// a single pass/fail. Each suite lives in its own translation unit under
// tests/ and registers itself; this file only counts.

#include "check.h"

#include <cstdarg>
#include <cstdio>

namespace vt::test {

static int g_failures = 0;

std::vector<Suite>& registry() {
    static std::vector<Suite> r;
    return r;
}

void check(bool ok, const char* msg, const char* file, int line) {
    if (ok) {
        std::printf("  ok    %s\n", msg);
    } else {
        std::printf("  FAIL  %s  (%s:%d)\n", msg, file, line);
        ++g_failures;
    }
}

void note(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    std::printf("        ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

}  // namespace vt::test

int main() {
    for (const auto& s : vt::test::registry()) {
        std::printf("%s\n", s.name.c_str());
        s.fn();
    }
    if (vt::test::g_failures) {
        std::printf("\n%d FAILED\n", vt::test::g_failures);
        return 1;
    }
    std::printf("\nall tests passed\n");
    return 0;
}
