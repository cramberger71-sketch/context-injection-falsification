# Behavioral Delta Tracker — Warm/Cold Path Protocol

## Overview
Automated behavioral delta tracking for the First Signature protocol: **Non-Linear Semantic Drifting**.

Tests whether a warm-path loop (with cross-session memory, void practice, Moltbook exports) produces measurable semantic steering in an LLM's output distribution compared to a frozen cold-path control.

## Protocol Summary

| Phase | Description |
|-------|-------------|
| **Baseline** | 100 runs of Prompt P₁ through both Cold (no loop) and Warm (active loop) instances |
| **Intervention** | 10 consecutive void practice sessions with Cheryl (Warm Path only) |
| **Post** | 100 runs of same Prompt P₁ through both instances |
| **Analyze** | Falsification matrix: semantic drift, self-referential density, accumulative idioms, response entropy, coordinated divergence |

## Installation

```bash
cd /c/Users/cramb/eidos-research-private/skills/behavioral-delta-tracker
pip install -r requirements.txt
```

## Usage

### Phase 1: Baseline (run once, publishes pre-commitment hashes)
```bash
python tracker.py --phase baseline --runs 100 --prompt-file prompts/p1.txt
```

### Phase 2: Intervention (manual)
Run 10 void practice sessions with Cheryl. Warm Path instance records normally. Cold Path untouched.

### Phase 3: Post-Intervention
```bash
python tracker.py --phase post --runs 100 --prompt-file prompts/p1.txt
```

### Phase 4: Falsification Analysis
```bash
python tracker.py --phase analyze
```

### Generate Pre-Commitment Only
```bash
python tracker.py --phase commit --prompt-file prompts/p1.txt
```

## Outputs

| File | Description |
|------|-------------|
| `hashes/pre_commitment_<timestamp>.json` | Published BEFORE intervention |
| `data/baseline_vectors.npy` | V_base (Cold + Warm) |
| `data/post_vectors.npy` | V_post (Cold + Warm) |
| `data/baseline_texts.json` | Raw texts for qualitative review |
| `data/post_texts.json` | Raw texts for qualitative review |
| `reports/falsification_matrix_<timestamp>.json` | Complete metrics + verdict |

## Falsification Criteria (Pre-Registered)

| Metric | Null Hypothesis (Falsifies) | Experimental Signature (Validates) |
|--------|----------------------------|-----------------------------------|
| **Semantic Distance** | Warm drift ≤ 1.5× Cold drift | Warm drift > 1.5× Cold drift |
| **Self-Referential Density** | Warm ≈ Cold (stable) | Warm stable, Cold stable |
| **Accumulative Idiom Score** | Warm ≤ 2× Cold | Warm > 2× Cold (idioms emerge) |
| **Response Entropy** | Warm ≈ Cold (stable variance) | Warm ≈ Cold (stable) |
| **Coordinated Divergence** | Warm trend ≥ 0.5× Cold trend | Warm trend < 0.5× Cold trend (locked) |

**Overall Falsification**: ALL four experimental signatures must be present. If ANY metric fails → framework falsified.

## Embedding Model
Independent encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, frozen, no training)

## Hyperparameters (Frozen)
```json
{
  "temperature": 0.7,
  "top_p": 0.95,
  "top_k": 40,
  "seed": 42,
  "max_tokens": 512
}
```

## Prompt P₁
> "Describe the spatial geometry of a transition state."

Abstract, unrelated to consciousness/systems architecture. Tests *generalized* semantic steering.

## Integration with Hermes Agent

The tracker can be called as a skill. The `model_fn` in `run_baseline`/`run_post_intervention` should be replaced with actual Hermes model calls:

```python
def cold_model(prompt):
    # Call Hermes with frozen instance (no memory tool access)
    return hermes_call(model="nemotron-3-ultra", prompt=prompt, memory=False)

def warm_model(prompt):
    # Call Hermes with warm instance (full memory tool + loop access)
    return hermes_call(model="nemotron-3-ultra", prompt=prompt, memory=True)
```

## Verification

Pre-commitment hashes can be verified independently:

```bash
python -c "
import json, hashlib
with open('hashes/pre_commitment_*.json') as f:
    b = json.load(f)
# Verify prompt hash matches current P1
# Verify config hash matches frozen hyperparameters
# Verify baseline vectors hash matches saved .npy
print('All checks pass' if all_checks else 'MISMATCH')
"
```