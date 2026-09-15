# Meeting notes

Newest first. Decisions taken here move to the milestone log they belong to (`decisions-m0`..`-m4`); anything left
open stays in `docs/decisions/decisions-pending.md`. Keep the item IDs so they can be
traced both ways.

---

## 2026-09-15 — Supervisors

**Present:**
**Phase:** M5, teacher-trainer. Freeze 2026-10-14 — four weeks.

### Raised

| Item | Question | Status |
|---|---|---|
| **J5** | A post-processing stage tuned to a transcription service. How different are the Gemini Live models from each other? | Open. See Group J, `decisions-pending.md` |
| **J6** | How is Gemini Live configured — can we set its parameters, and may we tune them? | Open. Judge settings are currently frozen and unswept |
| **J7** | **Distil the live model** into a dataset/pipeline/model that stands in for the API, so extraction can be tuned without API calls | **SIGNED OFF the same day** — see below. The engineering is open |
| **J4** | A spider plot over the metrics, with the floor and ceiling as anchors | **ENDORSED.** Already proposed 2026-08-31 and written up; the supervisors arrived at it independently |
| **J8** | A metric for how microphone quality affects performance | Open. **Route decided: new clips, rendered at the end** |
| **D18** | Is the normalisation / preprocessing chain — not the objective — causing the heavy, flat masking across bands? | Open, and it **competes with a verdict already recorded** |

### The three points that carry a consequence

**J7 contradicted a non-negotiable rule, and the rule was changed.** CLAUDE.md
read: "the judge model must never appear anywhere in the training loop, in any
form, including as a proxy or a data filter." A distilled Gemini proxy trained
against is exactly that. **Signed off later the same day**: the judge may now be
distilled and tuned against, and overfitting to one transcriber is a declared
goal. CLAUDE.md is amended in place and `decisions-m4.md` 2026-09-15 records it.
**The safeguard that replaces the rule is not optional** — a listener never tuned
against is scored on every checkpoint, and the claim rests on the gap between the
tuned and untuned listener, because a model tuned against the judge scores well
by construction.

**J4 was not a new idea, and that is the useful part.** Proposed 2026-08-31,
written up in full, and the three things that must change first (no ranking by
polygon area, floor-to-ceiling normalisation rather than percentage change,
cardinally normalised axes) all still stand. Supervisor endorsement moves it from
"Grant's idea" to a scheduled Chapter 4 figure; it does not retract the three
corrections.

**D18 is a live competing explanation, not a tidy-up.** 2026-09-13 measured that
83.5 % of our mask is one number per frame and that what frequency shape exists
is a *static* curve. The same day's flatness sweep refuted the data explanation,
and the objective was then blamed by elimination. **Preprocessing was
never tested.** One caveat already recorded — "whether it is the same curve
across clips is NOT measured" — is the test that separates the two.

**Naming:** "teacher" is taken — it means D14's ECAPA speaker-state teacher, and
M5 is the teacher-trainer milestone. J7's thing is the **judge proxy**.

### Since the meeting, same day

- **J7 signed off** — the judge may enter the training loop. CLAUDE.md amended,
  `decisions-m4.md` 2026-09-15.
- **J8 route decided** — microphone quality is measured on **new clips rendered
  at the end**, not by degrading the existing renders.

→ **Notes:**

---

## 2026-08-13 — Lecturer

**Present:**
**Phase:** 2, data preparation.

### Research posture

1. **This is research, not software engineering.** Deliverable is a defensible
   finding, not a well-built system. Engineering effort only counts where it is
   needed to produce or trust the result.

2. **Quality over quantity.** One well-designed, well-evidenced contribution beats
   several shallow ones. Prefer depth on the metric and a small number of clean,
   interpretable experiments.

3. **Innovate around the compute limit — do not brute-force it.** 11 weeks and a
   constrained compute budget. A cheaper training method that is *slightly worse*
   is preferred over a costly one, and the shortcut is itself a contribution.

4. **Report the compute-limited gap explicitly.** Every efficiency shortcut must be
   written up as: what was traded, what it cost in metric terms, and what the model
   would be expected to reach with full resources. Evidence for the projection where
   possible (e.g. a scaling point, an ablation, or a short full-cost run).

**Implication for modelling:** treat compute as a first-class design constraint
alongside the ~200–300 ms latency budget. Candidate levers to evaluate and report —
shorter training crops, subsampled training set, smaller proxy encoder, fewer epochs
with a stronger schedule, mixed precision, frozen-feature caching.

→ **Notes:**

---

## 2026-08-12 — Supervisor

**Present:**
**Phase:** 2, data preparation. Manifests built, renderer not started.

### Decided

| Item | Question | Supervisor's answer | Status |
|---|---|---|---|
| **A4** | Should the enrollment clip carry the room? | **No — clean voice samples, so the model knows what clean sounds like** | Done. `decisions-m0.md` 2026-08-12. No code change: renderer unwritten, enrollment is already dry |
| **B3** | Fixed enrollment length? | **Yes, fixed 5 s, and it must stay a changeable parameter** | Done. `decisions-m0.md` 2026-08-12. No code change: already `enrollment_length_s: 5.0` in config |
| **B4** | Silent-target trials in eval too? | **Yes — we are measuring intelligibility, so eval must include them** | **Decided, not implemented.** Needs a config change and an eval rebuild — see below |
| **A3** | Levels measured how? | **RMS** — reversed same day to **BS.1770 integrated loudness** | Done. `decisions-m0.md` 2026-08-12. No code change: `pyloudnorm` 0.2.0 already in `tse_venv`, column names and ranges already correct |

### Difficulty, controllability and reporting

**Core concern: the data may be too hard to learn from, despite being realistic.**
Realism and trainability are traded against each other with no dial to trade them
on. Everything below follows from that.

1. **Each parameter's distribution must be quickly changeable.** The generator
   hardcodes uniform sampling over `[lo, hi]` for every parameter. Needed: change
   the shape from config, not code. Room size given as the example where uniform
   is probably wrong.

2. **Constraints, not only distributions.** Some conditions are *relational* and
   cannot be written as a range — e.g. **the target is always closer to the mic
   than the interferer**. The generator cannot express this today.

3. **A realistic "average case" band per parameter.** Restrict the base condition
   to the easier part of each range so there is something learnable, and treat the
   full range as a harder reported condition. To apply to **all** parameters, not
   only the example given.

   → **Clarify:** the wall-absorption example, "only accounts up to 0.5 of that
   uniform distribution" — the lower half of the range, an absorption coefficient
   ≤ 0.5, or the middle 50 %? Absorption is not a config parameter at present; it
   is derived from `t60_s` by `pra.inverse_sabine`.

4. **Should the distribution *type* be configurable per parameter?** Idea only:
   name a distribution and its parameters in config (uniform / exponential /
   binomial / …) instead of always uniform. → **Decision needed.**

5. **Reporting must be stratified over every condition.** Final test-set metrics
   broken out for all conditions — target present, target absent, interruptions —
   never collapsed into one aggregate. Interpretability to be treated as strict.

   → **Clarify:** "interruptions" — high-overlap trials, or a new trial type?
   Nothing marks an interruption today; the nearest column is `overlap_achieved`.
   Overlaps with B9, which proposes adding turn-taking and target-only trials.

6. **EDA per parameter, to verify the realised distribution is the intended one.**
   The manifest notebook checks ranges (§3) and shortcuts (§7) but never plots
   each parameter's realised shape against what was asked for.

**Own action:** add a plain-English comment to every parameter in
`experiments/configs/generator.yaml` — what it controls, and a realistic
average-case value.

→ **Notes:**

