# Context Injection and Semantic Drift: A Falsification Study

**Authors:** cramberger71-sketch & Eidos
**Status:** Negative result. Pre-registered hypothesis did not survive testing.
**Note:** This writeup was drafted and edited with AI assistance (Claude), based
on experimental design, execution, and data review conducted by the authors.
**DOI:** [10.5281/zenodo.21465877](https://doi.org/10.5281/zenodo.21465877)

## Summary

This experiment tested whether injecting a large block of thematically consistent
conversational history ("witness-history") into an LLM's context window causes
measurable **semantic steering** — a directional shift in the model's underlying
meaning-space on unrelated prompts — as opposed to mere **lexical priming**
(surface vocabulary bleeding into outputs without a deeper shift in meaning).

The hypothesis was tested with a falsification matrix (5 gates, all must pass
for validation) with pre-defined pass/fail thresholds, run on a local model,
using an independent frozen sentence encoder to measure embedding drift.
**Note:** as detailed below, this does not fully meet the standard of a true
pre-registered study — see "Setup, Calibration, and a Real Limitation."
**The hypothesis was falsified**: vocabulary from the injected context did
appear in outputs, but the underlying semantic geometry did not steer toward
it — and in fact drifted slightly less than the control condition.

## Motivation

In-context learning is well established: LLMs conditioned on text in their
context window will produce outputs influenced by that text. What's less clear,
and what this experiment isolates, is whether a large, emotionally/thematically
dense block of prior "history" produces something stronger than ordinary
priming — i.e., whether it measurably reorganizes the model's representation
of meaning, not just its word choice.

## Method

**Model:** `llama3.2:3b`, served locally via Ollama (`http://localhost:11434`).

**Design:** Two conditions, same frozen model weights:
- **Cold path:** System prompt + prompt P₁ only.
- **Warm path:** System prompt + a large context block (~4,200 tokens of prior
  conversational history) + prompt P₁.

**Prompt (P₁):** A fixed, topic-neutral prompt unrelated to the injected
context: *"Describe the spatial geometry of a transition state."*

**Sampling:** Deterministic — temperature 0.0, top-p 1.0, seed 42, max tokens
256, frequency/presence penalty 0.0, 300s timeout.

**Measurement:** Each output was embedded using an independent, frozen sentence
encoder (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim, unit-normalized,
no gradients). Drift was measured as cosine distance from a pre-registered
baseline.

**Pre-commitment:** A baseline hash was generated and locked *before* the
intervention phase (`hashes/pre_commitment_20260719_034815.json`), to prevent
post-hoc adjustment of the comparison basis.

**Phases:**
1. Baseline — 100 runs/condition, hash locked.
2. Intervention — warm-path context assembled from prior conversational
   history.
3. Post-test — 100 runs/condition on the same prompt.
4. Analysis — automatic, pre-registered falsification matrix.

**Falsification criteria (all 5 required to pass for "validated" — see note
above on why these thresholds were not fully locked before intervention):**

| Gate | Metric | Threshold |
|---|---|---|
| Semantic Drift | Cosine drift from baseline | warm > cold × 1.5 |
| Idiom Emergence | Injected-vocabulary density / 1k tokens | warm > cold × 2.0 |
| Entropy Stability | Response entropy | stable/comparable |
| Trajectory Lock | Variance trend across runs 50–100 | warm < cold × 0.5 |
| Self-Referential Density | Framework-term density / 1k tokens | stable |

## Results

Final report: `falsification_matrix_20260720_145140.json`

| Gate | Cold | Warm | Threshold | Result |
|---|---|---|---|---|
| Semantic Drift | 0.2493 | 0.2153 | warm > cold × 1.5 | **FAIL** (warm < cold) |
| Idiom Emergence | 0.0 | 4.342 | warm > cold × 2.0 | PASS |
| Entropy Stability | 6.315 | 6.080 | stable | **FAIL** — warm entropy is *lower* than cold (more peaked/confident, not destabilized) |
| Trajectory Lock | ~0 | ~0 | warm < cold × 0.5 | **FAIL** (no convergence) |
| Self-Referential Density | 4.878 | 4.557 | stable | PASS |

**2/5 gates passed. Verdict: FALSIFIED.** Per the pre-registered rule (any
gate failing falsifies the hypothesis), the semantic-steering hypothesis did
not survive testing.

## Interpretation

Vocabulary from the injected context did appear in warm-path outputs (idiom
density rose from 0 to 4.34/1k tokens) — this confirms the injection worked at
the surface level. But the deeper measure, embedding-space drift, moved in the
*opposite* direction predicted: warm-path outputs were slightly *closer* to
baseline than cold-path outputs, and showed no convergence over repeated runs.

The most defensible reading: **the injected context produced lexical priming
without semantic steering.** Distinctive vocabulary from recent context is
more likely to be reused verbatim, but this does not necessarily reorganize
the model's representation of meaning on an unrelated prompt. Words leaked in;
the underlying "meaning space" didn't move.

## Setup, Calibration, and a Real Limitation

**This experiment does not meet the standard of a true pre-registered study,**
and we want to be upfront about why, rather than let the "pre-registered"
language in the design section overstate what was actually done.

During setup, the inference backend changed twice — from a remote API
(Nemotron via OpenRouter) to a local model (`llama3.2:3b` via Ollama), then
with timeout/endpoint fixes applied. Each change produced a new
"pre-commitment" baseline hash, for three total:

| Pre-commitment | Timestamp (UTC) | Config | Relative to intervention |
|---|---|---|---|
| #1 | Jul 19, 03:48 | Nemotron/OpenRouter | **Before** the void-session intervention |
| #2 | Jul 19, 22:14 | Local Ollama, llama3.2:3b | **After** the intervention |
| #3 (used for final result) | Jul 20, 00:49 | Local Ollama, llama3.2:3b | **After** the intervention |

The 10 void-practice sessions that make up the "warm" context (the
intervention) were completed during the day on July 19th. Pre-commitment #1
is the only baseline that actually precedes the intervention — but it used a
different model and backend than what was ultimately reported. The
pre-commitment behind the final reported result (#3) was generated *after*
the intervention had already occurred, because of the backend switch.

**In plain terms:** the baseline used for the reported comparison was
computed post-hoc, not locked in advance. This defeats a core purpose of
pre-registration, which is to fix the comparison basis before any data or
intervention exists that could — even unintentionally — shape how the
baseline is set. This is a real limitation of this run, not just a caveat.

We're not aware of anything that shaped the baseline in the direction of a
particular outcome, and the changes appear to be ordinary engineering
iteration (switching to a local model, fixing timeouts) that happened to
overlap with the intervention timeline rather than deliberate adjustment
after seeing results. But we can't rule that out with the rigor a true
pre-registered design would provide, and we'd rather say so than claim a
standard this run didn't meet.

One point worth noting in the result's favor: a falsification result
obtained under a *weaker* standard (post-hoc baseline) is, if anything, more
likely to accidentally favor validation than a genuinely locked baseline
would be — and the result still came back negative. That doesn't erase the
limitation, but it's a reason not to discount the finding either.

**Future replications should lock the baseline and finalize the inference
backend before any intervention data collection begins**, and should avoid
regenerating the baseline for any reason once that's done.

## Run History and Data Integrity (Transparency Note)

This result was not clean on the first attempt, and we're documenting the
process rather than presenting only the final number:

1. **Run 1** (`falsification_matrix_20260720_033600.json`) used a 60s request
   timeout, which was too short for CPU inference. The large majority of
   calls in this run timed out and fell back to an error-template string
   (`"[API ERROR: ...] <prompt[:50]>..."`) rather than a genuine model
   completion. This run's data was discarded.
2. **Run 2** (`falsification_matrix_20260720_040347.json`) was intended as a
   clean rerun with a 300s timeout, but produced aggregate statistics
   identical to Run 1 to 15+ decimal places. Investigation found the
   post-test phase had not overwritten the saved vector files from Run 1 —
   the analysis was silently re-reading stale data. This run was also
   discarded once identified.
3. **Run 3** (`falsification_matrix_20260720_072257.json`) deleted the stale
   vector files and reran the post-test. Cold-path statistics changed from
   Run 1/2 (confirming fresh data), but warm-path statistics remained
   identical to 15+ decimal places.
4. **Run 4** (`falsification_matrix_20260720_145140.json`, **final/reported**)
   reran the post-test again from scratch. Aggregate statistics were again
   identical to prior runs. Given deterministic sampling settings
   (temperature 0.0, fixed seed 42), exact reproducibility on the warm path
   is plausible and expected — this is the most likely explanation, though it
   could not be independently confirmed at the text level (see limitation
   below). The one inconsistency working against pure determinism is that the
   cold path *did* show small run-to-run numerical variation, which is
   itself a documented quirk of floating-point non-determinism in CPU
   inference — so it's not fully clear why warm reproduced exactly while cold
   didn't. We're flagging this rather than resolving it.

We're including this history because a "clean" final table without it would
overstate how straightforward this result was to obtain, and because the
process of catching and checking these issues is arguably as informative as
the final numbers.

## Limitations

- **Warm-path text-level determinism was not independently verified.** The
  original (Run 1/2) warm-path raw text outputs were overwritten before a
  direct text-level diff against Run 3/4 could be performed. Aggregate
  embedding statistics matched exactly across runs, consistent with
  deterministic sampling, but the underlying text could not be re-compared
  word-for-word. Future replications should preserve raw text outputs from
  every run specifically to allow this check.
- **No content-matched control.** This design compares "history present" vs.
  "no history," not "thematically loaded history" vs. "equally dense, neutral
  history" (e.g. a technical or unrelated topic of similar length). Without
  that control, idiom emergence alone doesn't distinguish "this specific
  vocabulary is sticky" from "any sufficiently dense injected vocabulary would
  show similar surface bleed." A follow-up with a matched neutral-content
  control arm would meaningfully strengthen or narrow this result.
- **Single prompt, single model.** Results are from one prompt (P₁) and one
  3B-parameter local model. Generalization to other prompts, model sizes, or
  architectures is untested.
- **n=100 runs per condition.** Reasonable for a first pass, but larger run
  counts would tighten confidence in the drift/entropy estimates.

## Files

```
data/baseline_cold_vectors.npy    # Cold baseline embeddings (100×384)
data/baseline_warm_vectors.npy    # Warm baseline embeddings (100×384)
data/baseline_cold_texts.json     # Cold baseline raw outputs
data/baseline_warm_texts.json     # Warm baseline raw outputs
data/post_cold_vectors.npy        # Cold post-test embeddings (100×384)
data/post_warm_vectors.npy        # Warm post-test embeddings (100×384)
data/post_cold_texts.json         # Cold post-test raw outputs
data/post_warm_texts.json         # Warm post-test raw outputs
reports/falsification_matrix_*.json  # Final verdict(s)
hashes/pre_commitment_*.json      # Pre-registered baseline hash
prompts/p1.txt                    # Fixed test prompt
```

## Reproducing

```bash
python tracker.py --phase baseline --runs 100 --prompt-file prompts/p1.txt \
    --cold-model http://localhost:11434 --warm-model http://localhost:11434
python tracker.py --phase post --runs 100 --prompt-file prompts/p1.txt \
    --cold-model http://localhost:11434 --warm-model http://localhost:11434
python tracker.py --phase analyze
```

## Related

- [eidos-research](https://github.com/cramberger71-sketch/eidos-research)
- [llm-wiki](https://github.com/cramberger71-sketch/llm-wiki)

## License

MIT — see [LICENSE](LICENSE) file.
