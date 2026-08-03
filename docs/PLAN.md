# voice-turns/cpp — C++ Core Turn-Taking Engine: Implementation Plan

Full C++ re-implementation of the two-way voice turn-taking pipeline, per the
research series in `Voice Activity Research/` (notes 01–05) and everything the
Python reference build learned the hard way. The Python tree has since been
retired and deleted; its findings survive as the §4 requirements table, and
its recorded demo session is preserved as `tests/data/demo-session.wav`
(the replay-fidelity fixture). **This tree is the product.**

Goal: **true turn-by-turn conversation** — the system listens, decides when a
turn has genuinely ended (cost policy, not a silence threshold), takes the
floor, speaks, hears you barge in over its own echo, yields, and remembers
exactly how much of its sentence you actually heard. Core engine only: no web
GUI, no server, no telemetry stack. Terminal in, terminal out, three files on
disk when you quit.

---

## 1. Scope — what is in, what is fluff

**In** (each item is load-bearing for turn-by-turn conversation):

| Piece | Why it cannot be cut |
|---|---|
| 80 Hz HP → features → noise floor → 3-rule VAD → Sohn HMM | the sensor; note 01 |
| Segmenter (pre-roll, hangover, min-utterance) | words survive their own stop closures |
| 6 prosodic yield cues → prior p0 | the whole argument for the cost policy (note 04 §2.1) |
| FSTTM 6 floor states + cost policy | the decision layer; hesitation-proof by construction |
| Ward–Tsukahara backchannel rule | cheap, and exercises the "speak without taking the floor" path |
| MDF echo canceller + delay calibration | on speakers, without it the system barges in on itself forever |
| Predicted-echo barge-in floor | fixed +8 dB bumps measured out at an impossible +7.6 dBFS bar |
| macOS `say` TTS + one rule-based agent | something must actually talk; no models, per the research claim |
| Duplex audio (miniaudio) + exact-truncation playback buffer | `spoken_ms` must come from the speaker, not a timer |
| Stereo WAV + Audacity labels + events.jsonl | the only way to verify timing claims by eye |
| Terminal status line | note 05 §5; enough UI to operate it |

**Out** (fluff for this goal): web GUI / HTTP server / websocket telemetry,
Python tooling ports (synth/demo/metrics), the corpus-calibration routine
(`CostPolicy.calibrate` — needs a labelled corpus the C++ app has no way to
ingest; the socket is documented, the method lives in note 04 §3), chatter-bot
reply variety. Replay of a recorded WAV is kept (`--replay`) because the pure
engine makes it nearly free and it is the debugging tool that found half the
bugs below.

## 2. Tech decisions

| Choice | Decision | Why |
|---|---|---|
| Language | C++17, header-only modules + 3 TUs | one-command build, no deps to manage |
| Audio I/O | miniaudio v0.11.25, vendored `third_party/miniaudio.h` | note 05 §2; CoreAudio duplex out of the box |
| FFT | in-tree iterative radix-2 real FFT (`fft.h`), power-of-2 only | features (1024), AEC (512), delay xcorr (pow2) — no libfft dependency |
| TTS | `say` + `afconvert` subprocesses, cached | ships with macOS; keeps the no-models claim |
| Build | CMake + documented one-liner clang++ fallback | note 05 §2 |
| Threads | audio callback (miniaudio RT) / engine thread / main-thread UI | same 3-thread model as Python; callback does zero DSP |
| Time | sample count everywhere below the session layer | pure engine ⇒ `--replay` reproduces live logs exactly |

## 3. Architecture

```
mic ──callback──▶ near ring ─┐
speaker ◀─ playback buffer ──┴─▶ far ring (exact played samples = AEC reference)

engine thread, per 10 ms hop:
  (near, far) → AEC (MDF) → clean
  clean → HP80 → Features → NoiseFloor → FrameVad(+HMM, echo floor)
        → Segmenter → Prosody cues → events
  events → FSTTM + CostPolicy → floor_grab / interruption / backchannel_given …
  actions → TTS synth → playback buffer;  resync speak_until from the buffer
  every hop → recorder (stereo WAV, labels, jsonl) + UI snapshot
```

Decision math, floor states, barge-in ladder, and the parameter sheet are
exactly note 04 §2.1–2.3 / §6; constants live in `include/vt/core/config.h` with their
provenance comments. Framing: 16 kHz, 320-sample frame, 160-sample hop.

## 4. Shortcomings identified in the research/Python phase — all carried into C++

Every deviation and bug from the Python build's deviation log is a **requirement** here, not an
anecdote. Where each one lands:

| # | Finding | C++ location |
|---|---|---|
| 1 | Min-utterance must be tested against the *detected* onset, not the pre-roll-adjusted start (else a 7 ms click measures as 337 ms) | `sense/segmenter.h` keeps `ipu_start` and `detect_start` |
| 2 | Cold-start calibration must use the **median** of the warmup window, drop digital-silence frames, exclude warmup frames from the steady-state minimum window, and clamp downward as well as upward | `sense/noise_floor.h` |
| 3 | The grab decision must run once per **hop**, never once per audio block | `engine.h` frame loop; pinned by the chunk-size-invariance test |
| 4 | Time-domain NLMS cannot converge on speech (eigenvalue spread); use MDF with per-bin normalisation | `sense/aec.h` |
| 5 | The MDF regulariser must be **relative** to mean bin power (fixed 1e-6 → −39 dB divergence) | `sense/aec.h` update step |
| 6 | The raw step size is measured, not derived — and must be **re-measured** for any change to FFT size or normalisation, not carried over | `sense/aec.h` `MU_SCALE` (see D6) |
| 7 | Double-talk detection must be gated on a converged-once latch (else W=0 freezes itself forever) | `sense/aec.h` `converged_` |
| 8 | Delay compensation must undershoot the measurement (~10 ms); a causal FIR cannot look backwards | `core/config.h` `delay_margin_ms`, applied in `session.h` |
| 9 | Delay-estimate confidence must be sigma-based (peak z-score), not peak/mean | `sense/aec.h` `estimate_delay` |
| 10 | Barge-in must be gated on the **predicted echo level**, replacing (not stacking on) the base threshold + bump + guard — stacking measured out at +7.6 dBFS, physically impossible | `sense/frame_vad.h` `using_echo_floor` path |
| 11 | The periodicity rule must be held to the same echo margin while the system talks (echo is periodic speech; 2 dB made it the weak link) | `sense/frame_vad.h` |
| 12 | Coupling estimate must move slowly with jump rejection (chasing the mic during barge-in raises the very bar the user must clear) | `sense/aec.h` `COUPLING_JUMP_DB` |
| 13 | ~~`echo_pred_db` uses a rolling max over ~150 ms of reference level (speech is peaky; delay jitters tens of ms)~~ **— SUPERSEDED by D14.** Retained only for the legacy level path. | `sense/aec.h` `far_hist_`; the barge-in decision now uses `sense/echo_bands.h`. The rolling max was right about *why* (speech is peaky) and wrong about the fix: holding the bar at syllable-peak height costs >10 dB on 21% of playback hops, and those hops — the agent's own inter-syllable valleys — are exactly where a human starts talking. Measured delay turned out stable to ±0.3 ms over a minute, so the jitter it also guarded against is not there. |
| 14 | `speak_until` resync must be gated on playback actually being active, and run **after** event handling queues the audio | `session.h` `resync_speak_until` |
| 15 | Playback gain applied exactly once, on everything the agent emits (echo scales dB-for-dB; turning the agent down is the cheapest barge-in win) | `session.h` `speak_()` — the single choke point |
| 16 | Backchannel audio routed through the agent (a silent agent must be truly silent) | `act/agent.h` `backchannel()` |
| 17 | `spoken_ms` truncation must come from the playback buffer (what left the speaker), never a timer | `io/device.h` `PlaybackBuffer::cancel()` |
| 18 | Convergence-guard scaling: extra barge-in dB demanded only while ERLE is poor, reported honestly | `session.h` `update_echo_guard` |

## 5. Repository layout

The engine is a header-only library under `include/vt/`, grouped by the
pipeline layers of §3 so that a file's directory states which layer it belongs
to. Includes are namespaced (`#include "vt/sense/aec.h"`) because the natural
names here — `config.h`, `event.h`, `device.h` — collide with everything.

```
include/vt/{core,sense,describe,decide,act,io}/   the engine
include/vt/{engine,session}.h                     the two entry points
include/vt/timeline.h                             two-lane voice activity record
include/vt/analysis.h                             IPUs / gaps / pauses / overlaps;
                                                  calibration pairs; RTTM export
include/vt/echo_diag.h                            offline echo-path diagnostics
apps/turn-taker/{main.cpp,ui.h}                   the executable; the terminal
                                                  UI is app-only, so the
                                                  library never depends on it
src/miniaudio_impl.cpp                            the single compiled TU
tests/{check.h,main.cpp,test_*.cpp}               one suite per module
tests/data/demo-session.wav                       replay-fidelity fixture
third_party/miniaudio/                            vendored, v0.11.25
docs/PLAN.md                                      this file
docs/TIMELINE.md                                  voice activity timeline (T0-T7)
docs/BARGE-IN.md                                  barge-in: measurement + plan (B0-B6)
```

Two build paths, both verified: `make` (no dependencies beyond the Xcode
command-line tools) and CMake (`vt` is an INTERFACE target, so the engine can
be consumed as a library; `ctest` runs the suites).

## 6. Phases

### P0 — Scaffold
`CMakeLists.txt`; vendored miniaudio; `fft.h` (iterative radix-2 complex FFT +
rfft/irfft wrappers, twiddle cache per size); `core/config.h` (full constant tree,
CLI patching); `event.h`. **Accept:** builds clean with `-Wall -Wextra`; FFT
round-trips an impulse and a sine to 1e-12.

### P1 — SENSE
`dsp.h` (streaming biquad HP80; features: full/high-band energy via one shared
1024-point spectrum, ZCR, ACF peak + YIN-lite F0 with parabolic refinement),
`sense/noise_floor.h`, `sense/frame_vad.h` (3-rule OR, level-dependent threshold, Sohn HMM
with saturation-honest hangover, echo-floor gating). **Accept:** unit tests —
cold start never reads speech; floor lands at the median through a synthetic
CoreAudio-style startup transient; HMM monotone in evidence.

### P2 — DESCRIBE
`sense/segmenter.h` (SILENCE→SPEECH→HANGOVER→PENDING, both starts), `describe/prosody.h`
(6 cues, Welford running z, PYIELD table), `describe/backchannel.h`. **Accept:** click
discarded; hesitation resumes the same turn; cue count reaches a deterministic
value on a synthesised falling-pitch utterance.

### P3 — DECIDE
`decide/policy.h`, `decide/fsttm.h`, `engine.h`. **Accept:** grab-latency table reproduces
note 04 §2.1 (~210 ms at p0=0.85, ~1160 ms at p0=0.15); barge-in ladder:
burst < 450 ms → `backchannel_heard`, sustained → `interruption` with
`spoken_ms`; event log identical for 160- vs 4000-sample pushes.

### P4 — Echo control
`sense/aec.h`: MDF with B=160, FFT N=512 (first power of two ≥ 2B — see deviation
D1), K=7 partitions (1120 taps ≥ 64 ms tail), decide-then-adapt in-block,
Geigel DT hold behind the converged latch, slow coupling with jump rejection,
rolling-max `echo_pred_db`, sigma-confidence `estimate_delay`, chirp.
**Accept:** ≥ 10 dB ERLE on a synthetic speech-driven echo within 4 s; DT
freeze engages on injected near-end speech; the echo-floor bar stays below
−10 dBFS in a simulated playback scenario.

### P5 — ACT + I/O
`io/device.h` (SPSC rings, PlaybackBuffer with exact `cancel()`, miniaudio duplex
device wrapper, no allocation in the callback), `tts.h`, `act/agent.h` (script /
echo / silent), `io/recorder.h` + `io/wav.h` (stereo WAV L=mic R=played, Audacity labels,
events.jsonl). **Accept:** loopback test — synthetic session writes a valid
WAV + labels; cancel() returns the exact emitted sample count.

### P6 — Session + UI
`session.h` (engine thread; per hop: AEC → echo guard → engine → handle →
resync; startup chirp calibration; gain choke point), `apps/turn-taker/ui.h` (ANSI one-line
status: floor state, level meter, τ vs predicted grab, ERLE; persistent event
lines), `apps/turn-taker/main.cpp` (`--voice`, `--no-aec`, `--gain`,
`--replay`, `--list-devices`, `--out`). **Accept:** full build; `--replay` of a
Python-session WAV produces a sane event log.

### P7 — Verification
`tests/` (one suite per module, self-registering, no framework) pinning every §4 item that is
testable offline, then a live smoke run: script agent, open speakers, verify
turn-taking, hesitation survival, barge-in, truncation. README with build/run.
**Accept:** all tests green; live run shows floor_grab → interruption →
truncation with zero false barge-ins during undisturbed playback.

## 7. Deviations (from the notes / Python reference, decided here)

| # | Deviation | Reason |
|---|---|---|
| D1 | AEC FFT size N=512 for B=160 (Python used N=2B=320) | in-tree FFT is radix-2 only; overlap-save is valid for any N ≥ taps+B−1 = 319. Convergence re-verified by test rather than assumed from the Python measurement. |
| D2 | ~~`CostPolicy.calibrate` not ported~~ **— RETIRED.** Ported in `decide/policy.h`. | The blocker was the lack of a labelled pause corpus. The voice activity timeline is that ingestion path: `analysis.h::calibration_pairs` derives `(duration, was_turn_end)` labels from the gap/pause distinction, so ordinary use builds the corpus. See `docs/TIMELINE.md`. |
| D3 | Web GUI dropped; terminal UI is the interface | user directive: core engine, no fluff. |
| D4 | **One agent, no `--agent` switch.** The script/echo/silent hierarchy is gone: a single concrete `Agent` (no virtuals, no factory, no `unique_ptr`), whose reply length is chosen from turn shape — short remark → acknowledgement, long or clearly-finished turn → a considered answer worth interrupting, cut off → get out of the way (worded by how much they actually heard). `--listen-only` replaces `--agent silent`. | The lecture-reciting script bot and the statistics-reading echo bot were both lab instruments, not conversation: the console already prints the timing (`MY TURN waited 469ms`), so the voice should carry the conversation instead of duplicating the readout. The single agent reacts to everything the DSP can actually know (turn length, cue count, whether it was cut off) and nothing it cannot — there is no ASR, so no line assumes knowledge of the words. Line choice rotates deterministically rather than randomly, so `--replay` stays reproducible. |
| D10 | **`--replay` drives the real agent and the real synthesiser for utterance durations** | The stub's fixed 2 s made replay disagree with the live run about when the system stops talking — precisely the window the barge-in ladder is measured in. With real durations the replay of the preserved demo session reproduces the note-04 §4 published log. *Update (D11–D14):* the grab decisions still reproduce it exactly; the `interruption` line moved to 6.01 s / 1169 ms when the barge-in latch defect was fixed. See `docs/BARGE-IN.md` §6. |
| D11 | **Barge-in is decided on echo evidence, not on level** — while we hold the floor the frame VAD's three room rules are replaced by a single test on `sense/bargein.h`'s statistic | Measured on real hardware: the user's voice arrives 6.5 dB BELOW the agent's own residual echo, and a batch-optimal Wiener filter on the same recording tops out at 4.1 dB ERLE — so the canceller is already at its ceiling and no level threshold can separate them. The three room rules all measure a level against a floor, and there is no usable floor when our own residue is louder than the target. Both paths report the same quantity (dB above whichever bar applied) so the fallback on a headset is not penalised. See `docs/BARGE-IN.md` §1. |
| D12 | **The 450 ms interruption bar is gone from `config.h`; release is a cost decision** (`C_falsestop` vs `c_talkover_per_s`) | Same argument the endpointer already won: a declared constant is one point on a curve. At a neutral prior the costs cross at 0.42 s, so the published constant is *recovered* rather than replaced, and it now stretches to ~0.76 s when the detector is unsure. The prior is capped at neutral, never above — evidence answers "is someone speaking", not "do they mean to take the floor", and conflating the two released at 170 ms and cut the agent off on loud backchannels. See `docs/BARGE-IN.md` §7.1. |
| D13 | **Ducking rung added before the stop rung** (Ström & Seneff ICSLP 2000, Strategy I), applied inside `PlaybackBuffer::pull` | Confirming a barge-in needs SNR, and the only knob that produces SNR is the output we are deciding whether to stop. Ducking breaks the circularity by making the first move reversible and cheap. Applied in `pull()` specifically because `DuplexAudio::callback_` fills `far_ring` from its output — duck anywhere else and the AEC references a signal 12 dB louder than the one in the room. |
| D14 | **Per-band residual model (`sense/echo_bands.h`) replaces the 150 ms rolling-max echo prediction**, and drives the residual suppressor as well as the detector | The rolling max held the bar at syllable-peak height through the agent's own inter-syllable valleys — costing >10 dB on 21% of playback hops, which are exactly the hops a human starts talking in. The per-band model is instantaneous, is a ratio (so ducking does not move it), and is learned per room as a running minimum, which is the same argument `noise_floor.h` already makes. Suppression runs off the same prediction the detector scores against, so it cannot remove what detection is looking for. Costs 10 ms of latency, unconditionally. |
| D5 | TTS synthesis is blocking on the engine thread at first use, cached after | matches Python behaviour; the script agent's lines are pre-rendered at start so the stall never happens in the demo path. |
| D6 | **MDF step size re-measured: `MU_SCALE = 1.0`, default `mu = 0.1`** | The Python constants (`MU_SCALE = 1/8`, `mu = 0.08`) do not transfer: with the N=512 FFT, per-partition power sum and bounded denominator, that mapping left the effective step ~8× too small — 1.6 dB after 4 s where white noise should scream past 20. Re-measured with the reference methodology on real recorded speech from the Python sessions: raw step peaks near 0.15, diverges past ~0.3; the default sits at 2/3 of peak with 3× margin. Verified: tail ERLE 11.9 dB on real speech, 16.3 dB on white noise, matching the 11–15 dB batch-optimal ceiling the reference build measured. |
| D7 | **Per-bin normalisation divides by `max(smoothed, instantaneous)` power** | The smoothed estimate lags a rising envelope, so loud bins get an oversized step on every syllable onset. Measured: an AM-modulated signal oscillated at step sizes plain white noise was perfectly stable at. Bounding the denominator with the current block's power removes the overshoot channel. |
| D8 | **Double-talk detection is the true Geigel criterion (mic level > coupling + 8 dB), not a residual-correlation test** | Two residual-based detectors were tried and both stalled convergence, because with a pure echo a poor residual means "keep adapting", not "freeze": the reference's instantaneous-ERLE latch fired on one lucky block at 3 s and cut the adaptation duty cycle to ~5% (ERLE pinned at 1 dB forever); a smoothed variant still cost 4 dB of tail ERLE. The coupling-jump test is level-invariant and independent of filter quality: echo-only mic level sits at far + coupling, so a jump above that margin can only be the near end. Verified: pure-echo convergence untouched (94% duty), a user-voice burst freezes ~half the blocks it spans, the user's voice passes through at unity, and the filter still cancels after the burst. `dt_hold_rho` is gone from the config; `dt_hold_ms` remains. |
| D9 | Replay accepts stereo WAVs (left = mic channel) | the session recordings this project writes are stereo by design. |

Verification record (2026-08-03, revised after the TIMELINE and BARGE-IN
phases landed): **110 checks across 20 suites green, both build paths, zero
warnings.** All phases in this plan (P0–P7), `docs/TIMELINE.md` (T0–T6; T7
superseded by B2) and `docs/BARGE-IN.md` (B0–B6) are built.

`--replay` of the Python demo session reproduces the note-04 §4 published grab
decisions line-for-line (1.62 s cues=0 p0=0.15 pred 1159 ms; hesitations
429/379 ms waited through; grab at 469 ms with 4 cues p0=0.61; backchannel
burst; re-grab 8.49 s), and the derived timeline matches the published
distributions (gaps n=3 median 470 ms; pauses n=2 mean 405 ms). The one moved
line is the `interruption`, now 6.01 s / 1169 ms spoken rather than the live
Python run's 7.05 s / 2209 ms — not drift, but the B1 latch fix: the earlier
build could not re-confirm a burst once it had been classified as a
backchannel, so it missed the fixture's first genuine interruption. See
`docs/BARGE-IN.md` §6.

The in-room check that was outstanding here is **done**: `sessions/btest`
(26.4 s, open laptop speakers, `playback_gain 0.5`) drives the whole ladder end
to end — `floor_grab` → `barge_suspect` (duck to 25 %) → `barge_in`
(evidence +20.7 dB where the old level statistic read −15.4 dB and would never
have fired) → `interruption` after 419 ms with truncation at 679 ms spoken.
Earlier chirp calibration measured 78 ms at confidence 1.00.
