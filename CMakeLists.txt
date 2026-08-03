cmake_minimum_required(VERSION 3.16)
project(voice_turns
        VERSION 1.0.0
        DESCRIPTION "Conversational turn-taking engine with no learned components"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# third_party: miniaudio. One large TU, compiled once with warnings off — it
# is not our code to fix.
# ---------------------------------------------------------------------------
add_library(miniaudio STATIC src/miniaudio_impl.cpp)
target_include_directories(miniaudio SYSTEM PUBLIC third_party)
target_compile_options(miniaudio PRIVATE -w)
if(APPLE)
  target_link_libraries(miniaudio PUBLIC
    "-framework CoreAudio" "-framework AudioToolbox"
    "-framework CoreFoundation" "-framework AudioUnit")
endif()

# ---------------------------------------------------------------------------
# vt: the engine. Header-only, so it is an INTERFACE target — everything in
# include/vt/ is the public API.
# ---------------------------------------------------------------------------
add_library(vt INTERFACE)
add_library(vt::vt ALIAS vt)
target_include_directories(vt INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(vt INTERFACE cxx_std_17)

find_package(Threads REQUIRED)
target_link_libraries(vt INTERFACE miniaudio Threads::Threads)

set(VT_WARNINGS -Wall -Wextra -Wno-missing-field-initializers)

# ---------------------------------------------------------------------------
# apps
# ---------------------------------------------------------------------------
add_executable(turn-taker apps/turn-taker/main.cpp)
target_include_directories(turn-taker PRIVATE apps/turn-taker)
target_link_libraries(turn-taker PRIVATE vt)
target_compile_options(turn-taker PRIVATE ${VT_WARNINGS})

# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
  file(GLOB VT_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp)
  add_executable(vt-tests ${VT_TEST_SOURCES})
  target_include_directories(vt-tests PRIVATE tests)
  target_link_libraries(vt-tests PRIVATE vt)
  target_compile_options(vt-tests PRIVATE ${VT_WARNINGS})
  add_test(NAME vt-tests
           COMMAND vt-tests
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

install(TARGETS turn-taker RUNTIME DESTINATION bin)
install(DIRECTORY include/vt DESTINATION include)
