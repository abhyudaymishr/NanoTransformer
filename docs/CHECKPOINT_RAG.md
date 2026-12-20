# Offline checkpoint adaptation and retrieval-conditioned QA

This is a new experiment, separate from the existing corpus language-model training.
It does not use healthcare text, external APIs, downloaded datasets, or an
unverified historical checkpoint.

## Reproduce from the repository root

Use an existing Python environment with NumPy. No BPE tokenizer is needed for
the deliberately symbolic three-token fixture.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s tests -v
for seed in 7 19 31; do
  python -B experiments/checkpoint_rag.py --seed "$seed" \
    --out "artifacts/checkpoint-rag/seed-$seed"
done
```

Each output directory must be new. It contains metrics, predictions with
document IDs and inputs, the generated split, and the base/adapted head
checkpoints (NPZ). In the NumPy backend, the backbone is regenerated from the
saved seed and current implementation. The NPZ heads are not production model
checkpoints or interchangeable with the original BPE-trained model.

### Using the original model in an existing PyTorch environment

```bash
python -B experiments/checkpoint_rag.py --backend torch \
  --out artifacts/checkpoint-rag/torch-fresh
# Optional: use a trusted checkpoint you already have, compatible with train.py:
python -B experiments/checkpoint_rag.py --backend torch \
  --checkpoint checkpoints/best.pt --out artifacts/checkpoint-rag/torch-existing
```

The Torch path obtains features from the real `MiniTransformerLM`, masks the
output to the symbolic vocabulary by copying only its matching head rows,
and freezes the model (including its originally tied embeddings). A separate
output projection is adapted with NumPy Adam. The optional repository-checkpoint
path loads trusted weights with `weights_only=True`, checks the context size,
and reuses the initial token IDs as symbolic experiment slots; it does not
pretend they have the same meanings as the original tokenizer. For the original cloud run, no real
PyTorch checkpoint was available, and no PyTorch run was completed.

## Protocol and controls

- Generate 144 training facts about 48 entities and 48 test facts about
  16 disjoint entities per seed, using three fields and eight balanced
  values. The retrieval store includes the evaluation facts by design,
  as external evidence; the adapter only trains on training entities.
- Bootstrap a frozen, seeded small transformer backbone and fit its output
  head for 80 full-batch steps on a teaching task using a distinct marker.
  Save and reload that head, then update only the output projection for
  120 steps on the evidence-conditioned answer task. This is actual
  **head-only weight adaptation**, not text-prompt editing, soft-prompt
  tuning, or full-model fine-tuning. The NumPy architecture is a small
  independent mirror, not a parity-verified conversion of the PyTorch model.
- Retrieve one structured document by query-term overlap with deterministic
  tie-breaking. Feed its extracted value into `[field, evidence, answer-marker]`,
  then have the frozen transformer plus the updated head predict a single next
  token. The final answer is the model's argmax, not a hard-coded copy; direct
  retrieval-only extraction is measured separately.
- Compare the saved base head with retrieval, the adapted head with retrieval,
  the adapted head without retrieval, the adapted head with an intentionally
  wrong evidence value, and a retrieval-only baseline. Record exact match,
  next-token negative log likelihood, hit@1, abstentions and input/output rows.

## Measured NumPy run

Three seeds, 48 held-out facts each, Python 3.12.16 / NumPy 2.3.5, CPU:

| Condition | Seed 7 | Seed 19 | Seed 31 | Pooled |
|---|---:|---:|---:|---:|
| Base head + retrieved evidence | 28/48 | 28/48 | 6/48 | 62/144 |
| Adapted head + retrieved evidence | 48/48 | 48/48 | 48/48 | 144/144 |
| Adapted head, no evidence (abstained) | 0/48 | 0/48 | 0/48 | 0/144 |
| Adapted head, wrong evidence | 0/48 | 0/48 | 0/48 | 0/144 |
| Direct extraction, no generator | 48/48 | 48/48 | 48/48 | 144/144 |

Top-1 retrieval hit all 144 known queries and abstained on all nine
deliberate unknown queries. The adapted head followed the wrong value on all
144 corrupted-evidence examples. Average per-seed NLL with retrieved evidence
was 3.536 before adaptation and 0.043 after. These are repeated synthetic
fixtures, not independent clinical cases or an estimate of real-world accuracy.

The experiment verifies evidence flow and a change in answer behavior. It does
not show an improvement over retrieval alone, natural-language retrieval,
multi-token generation, robustness to contradictory sources, or clinical
extraction. The three-token context only permits one evidence-value token.
