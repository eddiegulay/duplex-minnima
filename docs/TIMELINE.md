# Timeline Separation — implementation plan

Add two parallel time-aligned voice-activity timelines — one for the user, one
for the system's own output — so that "who holds the floor at time *t*" is an
explicit, inspectable object rather than something re-derived by replaying the
DSP.

Prior art is surveyed in the vault (`06 Timeline Separation — Dual
Voice-Activity Tracks`). This document is only the build plan.

---

## 1. Which prior implementation we adopt, and which part of it we decline

**The latest full implementation of this idea is Skantze & Irfan, "Applying
General Turn-taking Models to Conversational Human-Robot Interaction", ACM/IEEE
HRI 2025 (arXiv:2501.08946).** It is the closest published match to this
project: a deployed conversational agent whose turn-taking model consumes "a
stereo waveform (one channel for the user's speech and one for the robot's own
speech)", with the architectural move named explicitly:

> "it is not enough to include these models on the input side of the dialogue
> system, we also need to feed the TTS output (audio) back to the VAP model…
> This '**self-monitoring**' is an important new aspect of the dialogue system
> architecture, as traditional spoken dialogue systems typically never analyze
> their own spoken output."

That paper has two separable parts:

| Part | Verdict |
|---|---|
| **The architecture** — two time-aligned tracks, system self-monitoring its own output, both feeding the turn-taking layer | **Adopt.** Model-free, and it is exactly what this codebase is missing. |
| **The model** — Voice Activity Projection (a neural net predicting 256 joint future-activity states) sitting on top | **Decline, keep the socket.** |

The decline is not a preference, it is the project's premise. Note 04 §1 scored
option E (semantic end-of-utterance model) and option F (native full-duplex LM)
and excluded both "by constraint (it's a model)"; the README's first sentence is
that there is nothing learned anywhere in the loop. VAP is a learned component.
Adopting it would settle the research question by abandoning it.

So we build the representation, and we build it in the shape a VAP-style model
would consume, because note 04 §5 already lists the prior `p0` as the designated
upgrade socket. A later experiment can feed the timeline to a model and A/B it
against the cost policy — but only once the timeline exists to feed it.

**Two further sources are load-bearing for the design:**

* **ITU-T P.59 (1993), "Artificial conversational speech"** — the standard that
  already defines this representation, and defines it *for our exact acoustic
  situation*: its stated purpose is characterising "speech processing systems
  which have speech detectors, such as loudspeaker telephones, **echo control
  devices**". We take its state vocabulary verbatim: **single talk / double talk
  / mutual silence**. There is no reason to invent names when the ITU has
  published them.

* **dGSLM (Nguyen et al., *TACL* 11, 2023)** — the cleanest published statement
  of the derived semantics, which we implement as written: "we define **silence**
  as sections of the recording with no voice signals on either channel and
  **overlap** as sections where there are voice signals on both channels.
  Silences can be subdivided into **gaps** (when it occurs between two IPUs by
  distinct speakers) and **pauses** (when they occur for the same speaker)."

---

## 2. The one design decision that matters: three lanes, not two

The obvious implementation — two boolean tracks — is wrong, and the reason is
the single most important finding in the survey. Raux & Eskenazi (NAACL-HLT
2009) define the FSTTM's states in terms of

> "the participants' **intentions and obligations**… rather than the **surface
> level observation of speech vs silence**. For example, the state is USER when
> the user has the obligation to speak… **This does not necessarily mean that
> the user is speaking, for example at pauses during a user utterance.**"

Our `Floor` enum is intention. A voice-activity track is observation. They
disagree by design:

| Situation | User track | System track | Floor |
|---|---|---|---|
| user pauses mid-sentence | silent | silent | `USER` |
| user says "mm-hm" over us | active | active | `SYSTEM` (a backchannel is not a floor claim) |
| user barges in for real | active | active | `BOTH_S` → `USER` |

A timeline that computes floor ownership from energy would contradict the FSTTM
on all three rows. So the timeline records **three lanes** and reconciles
nothing:

1. **User lane — estimated.** Carries a posterior, not a bit.
2. **System lane — known exactly.** We generated the audio; we know the sample
   count that left the buffer.
3. **Floor lane — authoritative.** Straight from the FSTTM.

Plus a **derived** P.59 joint state computed from lanes 1 and 2 only, kept
separate from lane 3 precisely so that disagreement is *visible* rather than
resolved.

The asymmetry is typed into the structs, not left as a convention, because
Raux & Eskenazi's own framing is that it partitions the problem:

> "while the system **knows** whether its claiming the floor or not, it can only
> **believe** with some degree of uncertainty that the user does so."

```cpp
// include/vt/core/timeline.h

// ESTIMATED. Everything here is inference from a microphone that also contains
// our own echo. Never promote these to facts.
struct UserActivity {
    bool  speech;      // post-HMM VAD decision
    float p_speech;    // Sohn HMM posterior — the belief, kept as a belief
    float e_db;        // observed level
    float bar_db;      // the level it had to beat (effective floor + threshold)
};

// KNOWN. We generated this audio and counted the samples out of the buffer.
struct SystemActivity {
    bool     playing;
    uint32_t emitted;  // exact samples emitted so far (the truncation point)
    float    gain;     // what we scaled our own output by
};

// ITU-T P.59's vocabulary, derived from the two lanes above and nothing else.
enum class Joint : uint8_t { MutualSilence, UserOnly, SystemOnly, DoubleTalk };

struct Tick {          // one per 10 ms hop; time = hop * HOP_S
    uint32_t       hop;
    UserActivity   user;
    SystemActivity sys;
    Floor          floor;   // authoritative, intention-level
    Joint          joint;   // derived, observation-level
};
```

~32 bytes per hop → ~3 kB/s → ~11 MB/hour, against the stereo WAV's 64 kB/s.
Negligible, and it can be packed later if it ever matters.

**What this does *not* do:** it does not change a single turn-taking decision.
The FSTTM keeps sole authority over the floor. That is deliberate and it is also
already architecturally correct — Raux & Eskenazi's follow-up (ASRU 2007) found
that "the value of the floor is **not decided by the DM** but acquired from
lower-level modules", and in this codebase the FSTTM already sits below the
agent and owns the floor. We are not fixing a structural problem; we are making
an existing structure observable.

---

## 3. What it buys

**Calibration — this is the payoff, and it closes a gap we already documented.**
`docs/PLAN.md` D2 records that Raux's corpus-calibration method was not ported
because it "needs a labelled pause corpus the app has no way to ingest". Note 04
§3 is blunt that `μ_pause = 0.55 s` is a Heldner & Edlund median from Swedish and
English, and "the number most likely to differ for Swahili / East African
English; nobody has published it". Segmenting the timeline yields exactly the
required input — `(silence_duration, was_turn_end)` pairs, where a silence
followed by the *other* party is a gap and one followed by the *same* party is a
pause. Ordinary use starts producing the corpus that the cost policy needs.

**Invariants that would have caught our worst bug.** `floor == SYSTEM` while
`sys.playing == false` for more than a few hops is not a philosophical
disagreement, it is a defect. That is precisely the `_resync_speak_until` bug
(PLAN.md, bugs table): a 53-second reply reported `system_done` after 9 ms, and
the whole two-way path was dead. On a timeline it is a red block visible at a
glance.

**Honest self-hearing accounting.** Bohus & Horvitz (SIGDIAL 2011) measured 88
of 1,283 detected overlaps — about 7% — as the system hearing itself, on a
microphone array at Microsoft Research, with 20 of those causing it to yield the
floor to itself. We have spent this entire project on that failure mode and have
never measured our own rate. `joint == DoubleTalk` correlated against
`aec.echo_pred_db` and the observed level gives it directly.

**A socket, not a rewrite.** The Tick stream is what a VAP-style model consumes.

---

## 4. Phases

Each phase is independently useful and independently verifiable. Nothing before
T7 changes runtime behaviour.

### T0 — `core/timeline.h` — **built** (`include/vt/timeline.h`)
`UserActivity`, `SystemActivity`, `Joint`, `Tick`; `Timeline` holding a ring of
the last N seconds (for the live view) plus a streaming append sink. `joint()`
derivation per P.59.
**Accept:** unit tests for the derivation truth table, ring wraparound, and that
a synthesised overlap produces `DoubleTalk` for exactly the overlapping hops.

### T1 — Per-hop observation hook — **built**
Two small prerequisites, both verified against the current code:

* `TurnEngine::push` becomes `push(samples, n, on_hop = {})` — source-compatible
  via the default. `Sensor::frames` already takes a per-hop `Step&&` callback, so
  the hook threads straight through; no restructuring.
* `PlaybackBuffer` needs a **non-destructive** `emitted()` accessor. Today the
  exact emitted count is only readable through `cancel()`, which consumes it —
  fine for the truncation payload, useless for sampling every hop. One line,
  under the existing mutex.

The session's observer then captures the I/O-side facts and appends one `Tick`.
Sampling in the session loop instead would silently mis-count on the startup
iterations, where the sensor emits zero or two hops for a single 160-sample read.
**Accept:** hop count equals `sensor.t / HOP_S` exactly, over a replay, at both
160- and 4096-sample push sizes (the existing chunk-size-invariance property,
extended to the timeline).

### T2 — Invariants — **built** (`Timeline::check`, reported at quit)
A small checker over the Tick stream: `floor == SYSTEM && !sys.playing`
sustained; `floor == SYSTEM && sys.emitted` not advancing; `joint == DoubleTalk`
while `floor == IDLE`. Reported at quit, and available on a recorded session.
**Accept:** a deliberately reintroduced `speak_until` desync is caught.

### T3 — Segmentation and metrics — **built** (`include/vt/analysis.h`)
Segment the joint lane into IPUs, gaps, pauses and overlaps per dGSLM's
definitions, with Heldner & Edlund's hygiene (bridge silences under 180 ms, drop
bursts under 90 ms). The distributions print at quit — unconditionally, rather
than behind the planned `--stats` flag: the report is four lines and is the
thing you actually want to see after every session.
**Accept:** on the preserved `tests/data/demo-session.wav`, the derived
gap/pause counts match the event log's `floor_grab` / `avoided_cutin` counts.

### T4 — Calibration export — **built**; PLAN.md D2 retired
Emit `(duration_s, was_turn_end)` pairs; port `CostPolicy::calibrate` (Raux's
budget method: fit `μ_pause` from non-final pauses, then take the largest
dead-air rate whose simulated cut-in rate stays inside a declared budget).
**Accept:** fitting on synthetic pauses with a known mean recovers it; PLAN.md
D2 is retired and the deviation log updated.

### T5 — Live view — **built** (`apps/turn-taker/ui.h::lanes_`)
Three-lane strip in the terminal UI: user (estimated, shaded by `p_speech`),
system (solid — it is a fact), floor beneath. Scrolling window of the last few
seconds.
**Accept:** by eye, a barge-in shows as both lanes active before the floor flips.

### T6 — Export — **built** (RTTM; ELAN still deferred)
RTTM (ten fields, one `SPEAKER` line per segment — trivial, and it opens the
whole diarization toolchain including `dscore`). Keep the existing Audacity
label track. ELAN `.eaf` is deferred; if added, note that ELAN forbids
overlapping annotations *within* a tier, so it must be one tier per participant.
**Accept:** `dscore` parses our RTTM without complaint.

### T7 — *Optional, and the only behavioural change:* duck, don't stop
**Superseded by `BARGE-IN.md` phase B2.** Measurement of a live session showed
this is not an optional polish item but the load-bearing fix: the barge-in bar
sits 20.2 dB above the user's voice, and ducking is the only lever that both
lowers it and is cheap enough to pull on suspicion. B2 also carries the
implementation detail this sketch missed — the duck must be applied inside
`PlaybackBuffer::pull()` so the AEC reference stays truthful. The original
sketch follows.

Ström & Seneff (ICSLP 2000) reduce output volume on a *suspected* barge-in
rather than stopping, cutting output fully only after 1000 ms. Their third
stated benefit is the one that matters here: "the reduction in the volume of the
system output may improve the audio quality of the recorded user utterance…
because the effect of cross-talk is lessened."

Mapped onto our ladder: on entering `BOTH_S` at the 200 ms confirmation, duck
`playback_gain` instead of waiting inert until the 450 ms interruption bar. The
echo the user must out-shout scales with our output level dB-for-dB — this
lowers the bar at exactly the moment they are trying to clear it, and a false
positive costs a brief dip rather than a killed utterance. `_speak()` is already
the single gain choke point, so the change is small.
**Accept:** measured barge-in bar during `BOTH_S` drops by the ducking depth,
with no increase in false interruptions over a recorded session.

---

## 5. Naming

Use the established terms. **"Voice activity timeline"** (or "two-channel voice
activity") for the raw artifact — "voice activity" is firmly established via
VAP. **"Floor state"** for the derived normative variable; it has FSTTM
provenance and must not become a synonym for the observed joint state.
**"Tier"** only when exporting to ELAN or Praat. Do not invent a term: the
survey found no accepted name for the runtime object, but it found six
communities' worth of names for the thing itself.
