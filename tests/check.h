// Minimal test harness: a CHECK macro and self-registering suites.
//
// No framework dependency on purpose — the whole project builds with one
// command and no package manager, and a test runner is not where that should
// stop being true. Adding a suite requires no edits outside its own file:
// declare it with TEST_SUITE(name) and it registers itself at static-init.

#pragma once

#include <string>
#include <vector>

namespace vt::test {

using Fn = void (*)();

struct Suite {
    std::string name;
    Fn fn;
};

std::vector<Suite>& registry();
void check(bool ok, const char* msg, const char* file, int line);
void note(const char* fmt, ...);

struct Registrar {
    Registrar(const char* name, Fn fn) { registry().push_back({name, fn}); }
};

}  // namespace vt::test

#define CHECK(cond, msg) ::vt::test::check((cond), (msg), __FILE__, __LINE__)

// Defines a suite body and registers it under `title` (a human-readable
// string shown as the section heading).
#define TEST_SUITE(ident, title)                                       \
    static void ident();                                               \
    static ::vt::test::Registrar ident##_registrar(title, &ident);     \
    static void ident()
