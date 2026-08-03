# Barge-in — implementation plan

The interruption path does not fire. In a 58.8 s live session (`sessions/live/`,
one room, one voice, `playback_gain 0.5`, open laptop speakers) with 10 agent
turns and 18.4 s of agent speech, the log contains **zero `barge_in` events and
zero `interruption` events**; the frame VAD saw the user for **30 ms out of
18 410** while the agent held the floor.

This document is the build plan for fixing that. Every number in §1 was measured
from that one recording — the session, its `timeline.tsv`, and the stereo
`session.wav` — and §1.6 lists what that sample size does and does not license.

Prior art on the two-lane representation is in the vault (`06 Timeline
Separation`); the AEC stack and the truncation contract are in `03 Full-Duplex
Voice AI (LLM Era)` §2.1 and §2.4; the barge-in ladder this plan replaces is in
`04 The One True Pipeline` §2.3.

---

## 0. What already works, tonight, with no code change

The bar scales with output gain dB-for-dB. At `--gain 0.15` the residual echo
drops ~10.5 dB, landing about 4 dB **below** the user's voice instead of 6.5 dB
above it, and barge-in starts working with the code exactly as it stands.
Headphones do the same thing completely.

Raising *input* gain does nothing: the user and the echo arrive through the same
microphone and move together.

Everything below is about making it work at a normal listening volume.

---

## 1. What the measurement says

### 1.1 The deficit, and where the 20 dB goes

| quantity | measured |
|---|---|
| acoustic coupling (raw mic − far), gain 0.5 | −11.5 dB |
| raw mic level during playback | −34.4 dBFS |
| post-AEC residual the VAD actually sees | −39.4 dBFS |
| live ERLE | **5.0 dB** |
| user's voice at the mic (median; p10 −55.7, p90 −33.4) | **−45.9 dBFS** |
| the bar a barge-in must beat | −25.7 dBFS |

**The user's voice arrives 6.5 dB below the agent's own residual echo.** The bar
then sits another 13.7 dB above that residual. Total shortfall **20.2 dB** — a
factor of ten in amplitude.

It decomposes cleanly, and only two of the three terms are ours to fix:

| term | dB | what it is |
|---|---|---|
| physics | 6.5 | residual echo louder than the user. No level threshold can fix this. |
| prediction conservatism | 7.7 | `echo_pred_db()` is a rolling **max** over 150 ms |
| `echo_margin_db` | 6.0 | a declared constant |

The peak-hold term is worse than its average suggests. Measured against an
instantaneous prediction it costs a median of 2.3 dB — but **more than 10 dB on
20.9 % of playback hops** (p90 = 19.1 dB, max 39.8 dB). Those hops are the
inter-syllable and inter-word valleys in the agent's own speech, which is
precisely where a human starts talking. The bar is at its most deaf exactly when
it is most likely to be tested.

### 1.2 The linear canceller is already at its ceiling

Fitting a **batch-optimal** Wiener filter to the recorded (near, far) pair over a
3.14 s echo-only window — the ceiling no adaptive algorithm can beat:

| filter length | batch-optimal ERLE |
|---|---|
| 70 ms (our 1120 taps) | 0.4 dB |
| 100 ms | 3.3 dB |
| 200 ms | 3.9 dB |
| 300 ms | 4.1 dB |

The adaptive filter measures 5.0 dB live. **It is at or above the batch ceiling.
Improving the adaptive filter is worth nothing.** Longer taps, a better step
size, a smarter double-talk hold — all of it buys under 1 dB, because the echo
is simply not linearly predictable from the reference we hold.

This is the single most important result in this document, and it invalidates
the obvious plan.

### 1.3 …but the ceiling is a **per-band** quantity, and that is the opening

Magnitude-squared coherence between the delay-aligned mic and reference, which
bounds cancellation at `−10·log₁₀(1 − MSC)`:

| band | MSC | max linear ERLE |
|---|---|---|
| 80–300 Hz | 0.273 | 1.4 dB |
| 300–800 Hz | 0.631 | 4.3 dB |
| 800–1500 Hz | 0.860 | 8.5 dB |
| **1500–3000 Hz** | **0.989** | **19.6 dB** |
| 3000–6000 Hz | 0.898 | 9.9 dB |
| 6000–8000 Hz | 0.575 | 3.7 dB |
| broadband | 0.785 | 6.7 dB |

The echo is *almost perfectly* linear from 1.5–3 kHz and *barely* linear below
300 Hz. That low-band signature — a small driver pushed hard, plus enclosure
resonance — is exactly what US 9,596,541 describes when it proposes a post-filter
for "resonance-induced echo components". A broadband ERLE number averages a 19.6
dB band together with a 1.4 dB band and reports something true of neither.

Combining per-band echo, per-band achievable cancellation, and per-band user
speech level gives the number the whole plan turns on:

| band | user − residual echo, after achievable cancellation |
|---|---|
| 80–300 Hz | −2.4 dB |
| 300–800 Hz | +1.2 dB |
| **800–1500 Hz** | **+6.5 dB** |
| **1500–3000 Hz** | **+3.8 dB** |
| 3000–6000 Hz | −1.6 dB |
| 6000–8000 Hz | −8.6 dB |
| broadband (what we decide on today) | ≈ −6.5 dB |

**Deciding barge-in on 800–3000 Hz instead of broadband turns a −6.5 dB problem
into a +5 dB problem — about 11 dB, from band selection alone, using the FFT the
AEC already computes.** 1500–3000 Hz has the cleanest echo path but the agent's
TTS is loudest there; 800–1500 Hz is the balance point. Neither is a constant we
should ship: see B3.

### 1.4 What is *not* wrong

Worth stating, because each of these is a plausible suspect that the measurement
clears — and building for a cleared suspect is how plans waste months:

* **Delay is stable and correct.** GCC-PHAT over 26 echo-only windows spanning
  the whole session: 75.3–75.6 ms, linear fit slope −1 ppm. No clock drift
  between capture and playback, no wander. Peak sharpness 25–74 σ.
* **The echo impulse response is a clean single arrival at 75.4 ms** with
  essentially no energy before it. There is no missed early reflection.
* **Filter length is adequate** once the delay is compensated — §1.2 shows tripling
  the taps buys 0.8 dB.
* **The adaptive algorithm is fine** (§1.2).

One thing the measurement could not clear, because it was not recorded: the
chirp calibration's own answer. `CalResult::applied_ms` was printed at startup
and then discarded, so there was no way to tell whether the filter window was
placed after the echo and the whole §1.2 analysis was measuring a misaligned
filter.

**Settled by B0, on its first run.** `session.json` now records it: the chirp
measured **71.5 ms** against GCC-PHAT's 75.4 ms, applied 61.5 ms at confidence
1.00. The calibration is correct, the filter window contains the echo, and
§1.2's conclusion stands. The `~117 ms` in the config comment is stale for this
machine.

### 1.5 Two defects found by reading the path

Both are currently harmless — they hide behind a bar nothing can clear. Both
become the dominant false-trigger source the moment sensitivity improves, so
they are a hard prerequisite, not a cleanup.

* **`engine.h:87` — the barge-in counter never decays.** `bargein_run_` adds a
  hop on speech, and the non-speech branch is `std::max(run, 0.0)`, which
  preserves the accumulated value. It is therefore the *cumulative count of
  speech hops since the utterance began*, not the length of a burst. The header
  comment says a burst is confirmed at 200 ms; the code confirms on 200 ms of
  scattered hops anywhere in a 3-second utterance.
* **`fsttm.h:130` — `BOTH_S` exits on the first quiet hop.** The very first
  `!talking` hop emits `backchannel_heard` and returns to `SYSTEM`, with no
  minimum for the burst having actually ended. Combined with the above, the
  classifier is on a hair trigger in both directions.

### 1.6 What one session licenses

One room, one speaker, one voice, one TTS voice (Samantha), one user. The
*structure* of the result — that linear cancellation is band-limited, that the
low band is where it fails, that a level threshold cannot work at negative
near-to-far ratio — is physics and generalises. The *specific band edges and dB
values* do not, and must not be hard-coded. This is why B3 selects bands online
rather than shipping 800–3000 Hz as a constant, and why B0 comes first.

---

## 2. Rationale: barge-in is a cost decision, not a threshold ladder

This project already rejected thresholds once, for endpointing, and it rejected
them on **economic** grounds rather than acoustic ones. Heldner & Edlund showed
no silence threshold can separate gaps from pauses because the distributions are
inverted; the answer was not a better threshold but Raux & Eskenazi's cost
policy, where the decision is a comparison of `C_cutin` against accumulated
dead-air cost, and the crossing point *is* the endpoint.

Barge-in is still a threshold ladder: 200 ms confirms, 450 ms promotes, both
declared constants (`04` §2.3). The measurement in §1 is the same shape of
result as Heldner & Edlund's: **at negative near-to-far ratio, no level
threshold separates the classes, because the class we want is quieter than the
class we are rejecting.** The response should be the same as last time.

### 2.1 Ström & Seneff's contribution is economic, not acoustic

Reading the paper closely ([ICSLP 2000](https://sls.csail.mit.edu/publications/2000/03082.pdf)):
their detector is *cruder than ours* — 50 ms frames, energy AND periodicity,
both must exceed a threshold, and they concede that most unvoiced and soft
consonants go undetected. They report no error rates; the evaluation is
qualitative. Taking their detector would be a downgrade.

What they contribute is **Strategy I**: on a *suspected* barge-in, reduce output
volume rather than stopping; terminate only when verification succeeds; restore
after a 1000 ms timeout when it fails. And their stated third benefit is the one
that matters acoustically —

> "the reduction in the volume of the system output may improve the audio
> quality of the recorded user utterance… because the effect of cross-talk is
> lessened."

That is the deadlock in §1 stated in 2000: **you need SNR to confirm a barge-in,
and the only knob that produces SNR is the thing you were trying to decide
whether to turn off.** Ducking breaks the circularity by making the first step
reversible.

The deeper point is about cost. Our bar is 20 dB too high because a false stop
is expensive: the agent goes mute mid-sentence for a cough, and the user has to
repair a conversation they did not break. Ström & Seneff do not make the
detector better — they make **being wrong cheap**, and a cheap mistake is one
you can afford to make often. A 12 dB dip for at most 1 s is a mistake with
almost no conversational cost; a killed utterance is not.

So the ladder becomes an evidence ladder with monotonically rising commitment
and monotonically rising evidence, where each rung *buys* the evidence the next
rung needs:

```
suspect  ──► duck 12 dB          cheap, reversible, and RAISES SNR by 12 dB
   │                             (restore at 1000 ms if unconfirmed)
   ▼
confirm  ──► stop + truncate     expensive, irreversible, decided at the
                                 better SNR the duck just bought
```

### 2.2 The constants stop being declared

Once the two costs are named — `C_falsestop` (stopping when the user was not
interrupting) and `c_talkover_per_s` (continuing to talk over a user who is) —
the 200 ms and 450 ms constants become *derivable* the same way `min_grab_s` and
the grab latency are, rather than numbers we chose. That closes the last place
in the DECIDE layer where a timing constant is asserted rather than fitted, and
it gives the barge-in path the same calibration story the endpointer got in T4:
the timeline already records every ducked-then-restored event, so ordinary use
builds the corpus.

This is B6, and it is deliberately last: there is no point fitting costs onto a
detector that cannot see.

---

## 3. Which prior work we adopt, and which we decline

| Source | Verdict |
|---|---|
| **Ström & Seneff (ICSLP 2000), Strategy I** — attenuate on suspicion, terminate on verification, restore on 1000 ms timeout | **Adopt the strategy, decline the detector.** §2.1. Their 1000 ms restore timeout we take as given. |
| **Ström & Seneff Strategy II** — stop, then on failed verification play a disfluency ("\<um\>") and resume from the last phrase boundary | **Decline.** It needs phrase-boundary metadata from the TTS we do not have, and it makes a false positive *audible as an error* rather than merely brief. Strategy I degrades more gracefully. |
| **Gänsler et al. (1996) coherence DTD; Benesty, Morgan & Cho (2000) cross-correlation DTD; [Gänsler & Benesty (2006) fast NCC](https://www.sciencedirect.com/science/article/abs/pii/S0165168405003166)** | **Adopt the statistic.** See §3.1 — this is the direct answer to §1's "level is the wrong discriminator". |
| **Note 03 §2.1 stage 4 — residual echo suppressor** | **Adopt.** The one stage of the five-stage AEC pipeline we never built, and §1.3 says it is the stage this hardware most needs. |
| **Note 03 §2.2 — semantic endpointing / neural turn detectors** | **Decline, keep the socket.** Same premise as `04` §1 and `TIMELINE.md` §1: nothing learned in the loop. |
| **Target-speaker VAD / speaker-conditioned VAD** — the modern answer to "whose voice is this" | **Decline as a component, note as the upgrade socket.** It would solve §1 outright and it is a model. |
| **Geigel / level-based DTD** (what we have) | **Keep for its current job, do not promote it.** §3.1. |

### 3.1 Why a correlation statistic and not a better level test

The AEC already runs a Geigel-style double-talk test to freeze adaptation
(`aec.h:239`), and the obvious cheap move is to route it to the barge-in
decision. **It does not work, and the arithmetic says so before we build it.**

Geigel declares near-end speech when the mic exceeds `far + coupling` by a
margin — here, 8 dB. But the mic power during double-talk is the *sum* of echo
and user. With the user 6.5 dB below the echo, adding them raises total power by
0.9 dB. Geigel needs +8 dB and gets +0.9 dB. It is deaf for the same reason the
VAD bar is deaf: **any statistic built on total level is dominated by the loudest
component, and the loudest component is us.**

The normalized cross-correlation detector measures *structure* instead. With
`ξ = √(r_dx^H R_xx⁻¹ r_dx / σ_d²)`, echo-only gives `ξ → 1`, and near-end speech
— uncorrelated with the reference — adds power to `σ_d²` alone:

```
ξ = 1 / √(1 + P_near/P_echo)
```

At our measured −6.5 dB near-to-far ratio, `ξ = 0.905`. A conventional threshold
of 0.95 fires whenever the near-to-far ratio exceeds **−9.7 dB**.

**Geigel needs the user 8 dB above the echo; NCC detects them 9.7 dB below it.
Roughly 18 dB of sensitivity, from the same two signals, with no new hardware
and no model.** That is the entire gap in §1.1 and then some.

And it costs almost nothing here, because the MDF filter already computes `y`,
its own estimate of the echo. The practical form is one dot product per block:

```
rho = <d, y> / (||d|| · ||y||)
```

which is the fast-NCC statistic specialised to a filter we already have. Its one
weakness is that a *misconverged* filter also depresses `rho`, so the absolute
threshold is untrustworthy — which is why B4 tracks a running maximum of `rho`
over known echo-only stretches and detects *departures* from it, exactly the
running-extremum trick `noise_floor.h` already uses for the noise floor. Same
idea, already trusted in this codebase, applied to a different statistic.

---

## 4. Phases

Ordered by dependency, not by value. B2 is the biggest single win; B1 must
precede it because B1 fixes the two defects that a sensitivity increase would
otherwise weaponise.

**Status: B0–B6 built.** Three things changed during the build, all of them
because the code disagreed with the plan and the code was right. They are
recorded in §7 rather than quietly folded in.

### B0 — Make the room measurable — **built**
No behaviour change. Persist what is currently thrown away: the calibrated delay
and its confidence, per-hop ERLE, coupling, and the per-band residual/coherence
vector, into `timeline.tsv` and a new `session.json`. Add `--analyse <dir>` to
reproduce §1's tables offline from a recorded session.

Every number in this document came from throwaway scripts. The project's
standard — PLAN.md D1, and the way the AEC convergence bug was actually solved —
is that the measurement lives in the repo and is re-runnable. It also settles
§1.4's open question about the chirp in one command.

**Accept:** `--analyse sessions/live` reprints the tables of §1.1, §1.3 and
§1.4 from the recording alone. The chirp's answer appears in `session.json`.

### B1 — Fix the two defects (prerequisite) — **built** (see §7.4)
`bargein_run_` decays on non-speech instead of latching (a burst length, as the
comment always claimed). `BOTH_S` requires the burst to have been quiet for a
minimum before declaring `backchannel_heard`.

**Accept:** a synthetic tick stream with 20 isolated single-hop speech blips
spread over 3 s does *not* confirm barge-in; a contiguous 200 ms burst does.
Replay of `tests/data/demo-session.wav` is unchanged.

### B2 — Duck, don't stop — **built**
`PlaybackBuffer` gains a runtime duck gain applied inside `pull()` with a ~20 ms
raised-cosine ramp (a step would click, and a click is broadband energy that
would trip the very detector we are trying to help). The FSTTM gains a ducked
sub-state entered on suspicion; unconfirmed, it restores after Ström & Seneff's
1000 ms.

The reference stays correct for free: `callback_` writes `far_ring` from `out`,
*after* `pull()`, so the AEC reference is the post-duck signal by construction.
Ducking anywhere else — at synthesis, or after the ring write — silently
falsifies the reference and would collapse ERLE at the exact moment it matters.
This is the one implementation detail in the whole plan that is easy to get
wrong and expensive to debug.

**Accept:** the measured bar during the duck falls by the ducking depth ±1 dB;
no increase in false `interruption` events on replay of the recorded corpus; the
ramp introduces no detectable discontinuity in the far channel.

### B3 — Decide in the bands where the echo is cancellable — **built**
Replace the broadband level comparison with a band-weighted one. Ship a fixed
prior of 800–3000 Hz for the first seconds, then weight each band online by its
measured coherence, so the system finds its own bands per room, per speaker, per
TTS voice. §1.6 is the reason this is adaptive rather than a constant.

**Accept:** on the recorded session the band-weighted decision statistic shows
≥ +5 dB separation where the broadband one shows −6.5 dB, and the online weights
converge to something resembling §1.3's table without being told it.

### B4 — Correlation, not level — **built**
Add `rho` per block (§3.1), tracked against a running maximum over echo-only
stretches, and route it into the barge-in decision alongside the band-limited
level evidence. Keep Geigel where it is, doing the job it is good at (freezing
adaptation), and do not promote it.

**Accept:** on the recorded session, `rho` separates the two known long
double-talk runs (510 ms and 420 ms at t=47.86 and t=21.80) from echo-only
playback with no overlap in distribution. A synthetic near-end injection at −9 dB
NFR is detected; the Geigel test on the same input is not.

### B5 — Residual echo suppressor — **built**
Note 03 §2.1's missing fifth-stage neighbour: a per-band Wiener post-filter, with
suppression depth driven by the per-band coherence from B0, applied only where
MSC is low. Comfort noise, as note 03 warns, so full suppression does not sound
dead.

Sequenced after B3/B4 deliberately: if band selection and correlation already
clear the gap, this becomes an audio-quality improvement rather than a
correctness fix, and can be scoped accordingly.

**Accept:** broadband ERLE ≥ 12 dB on the recorded session, with no audible
artefact on the user's own speech during double-talk.

### B6 — The barge-in cost policy — **built** (see §7.1)
Name `C_falsestop` and `c_talkover_per_s`; derive the duck and stop thresholds
the way `should_grab` derives the endpoint. Fit them from the timeline's record
of ducked-then-restored versus ducked-then-confirmed events, reusing the
`CostPolicy::calibrate` budget-method machinery.

**Accept:** replay of `tests/data/demo-session.wav` reproduces the published
decision log; the 200 ms and 450 ms constants no longer appear in `config.h` as
declared values.

---

## 5. What we deliberately do not build

* **A longer or cleverer adaptive filter.** §1.2 — worth under 1 dB.
* **Clock-drift compensation / resampling.** §1.4 — measured at −1 ppm.
* **Continuous delay re-estimation.** The delay is stable to ±0.3 ms over a
  minute. GCC-PHAT would be a better *calibrator* than the chirp and B0 will
  expose whether the chirp is wrong, but tracking it continuously solves a
  problem this hardware does not have.
* **A keyword spotter for "stop"/"wait".** `04` §2.3 names this as the honest
  limitation — an imperative interruption is indistinguishable from a
  backchannel for its first 450 ms without semantics. It remains true, it
  remains out of scope, and B2 reduces its cost: a ducked agent is already
  quieter while the ladder runs.
* **Anything learned.** Unchanged premise.

---

## 6. Verification

A live run with everything wired (`sessions/btest`, 26.4 s) produced the ladder
end to end — the sequence that produced **zero** events across the entire
session this document opens with:

```
13.50  floor_grab
13.82  barge_suspect  evidence 12.6 dB   ->  duck to 25 %
13.96  barge_in       evidence 20.7 dB,  snr -15.4 dB
14.18  interruption   after 419 ms, p 0.50, you heard 679 ms
```

The two numbers on the `barge_in` line are the whole argument in one event.
`snr = −15.4 dB` is the old level statistic: it was 15 dB *below* its bar and
would never have fired. `evidence = +20.7 dB` is the new one, on the same audio,
at the same instant. The per-hop timeline shows the mechanism underneath —
`rho` falling 0.917 → 0.232 → 0.048 as the near end enters, which is the
correlation statistic of §3.1 doing exactly what the arithmetic predicted.

Replaying `tests/data/demo-session.wav` reproduces the published grab decisions
unchanged (469 ms, 4 cues, p0 0.61, twice; gaps median 470 ms, pauses mean
405 ms). The **interruption moves**, from 7.05 s / 2209 ms spoken to 6.01 s /
1169 ms. That is not drift: it is B1. Under the old latch a burst that was
briefly classified as a backchannel could not be re-confirmed without a further
full 200 ms of accumulated speech, so the first genuine interruption in the
fixture was missed and the second one caught it a second later.

110 checks across 18 suites, both build paths, zero warnings.

---

## 7. What the build changed

### 7.1 The prior mapping was wrong, and the fixture caught it

B6 as planned mapped detector evidence onto the interruption prior across
`[0.15, 0.85]`. Built that way, strong evidence released at **170 ms**, and
replaying the demo fixture showed the agent being cut off after 259 ms.

The error is one this codebase is explicitly built to avoid, committed in the
DECIDE layer. Evidence answers *"is someone really speaking?"* — an
**observation**. The prior it was feeding is *"do they mean to take the floor?"*
— an **intention**. A loud "mm-hm" scores exactly as highly as "no, wait", so
loudness cannot buy a faster release. It is `timeline.h`'s three-lane argument,
one layer up.

Fixed by capping the range at a **neutral** prior (`p_int_hi = 0.50`):
certainty about the observation removes a penalty, it never earns a bonus.
Confident detection now releases at the backchannel-derived ~450 ms and no
faster; weak evidence waits ~0.76 s. Pinned by a test.

The same bug had a second face. On the level-path fallback — headphones, no
echo, where barge-in is *easiest* — evidence started at zero, which made the
release **slowest** exactly where it should be fastest. Both paths now report
the same quantity: dB above whichever bar applied.

### 7.2 `min_stop_s` moved from 0.15 to 0.25

For the same reason, one layer down. The floor has to sit inside the duration
range where backchannels live, not below it, because duration is the only
discriminator available without semantics (note 04 §2.3).

### 7.3 The kappa baseline is never seeded from the current block

Planned as "seed from the first blocks, then track the running minimum". Built
that way, a user already speaking when the agent starts writes their own voice
into the baseline — after which the suppressor removes them and the detector
scores them as ordinary echo. Caught by the B5 test, which failed with the near
end suppressed by exactly as much as the echo.

Now the baseline starts at a conservative 0 dB ("nothing cancels") and only ever
falls. Near-end speech can only push the ratio up, so it can never pull the
baseline down. Costs a few seconds of reduced sensitivity at startup; the
alternative cost is deafness to the one person we are listening for.

### 7.4 One planned defect turned out not to be one

§1.5 claimed `fsttm.h:130` exits `BOTH_S` on the first quiet hop "with no
minimum for the burst having died". On reading the path properly, `talking`
comes from the segmenter, which already carries a 150 ms hangover — so the
first quiet hop is already 150 ms deep and the claimed defect is mostly
absorbed. Requiring a further minimum would have double-counted.

What was implemented instead is hysteresis that the ducking rung genuinely
needs: `BOTH_S` exits only when the burst has ended **and** the evidence has
fallen back to the room's own residual. A decision that chatters on the
hangover boundary would chatter the output gain with it.

---

## 8. Naming

`barge_in` stays the *observation* (near-end speech detected while we hold the
floor). `interruption` stays the *decision* (floor released, transcript
truncated). The new middle rung is `duck` / `unduck`, and it is neither — it is a
hedge. Keep the three distinct in the event log, because collapsing observation
into decision is the mistake `TIMELINE.md` §2 exists to prevent, and the ducked
state is precisely the moment where the system has an observation it does not yet
believe.
