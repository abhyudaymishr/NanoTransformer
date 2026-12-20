# Full-model evidence conditioning

Run from the project root with PyTorch and NumPy installed. Use fresh output
directories. The recorded run used Miniconda Python 3.13.13, PyTorch 2.13.0
and NumPy 2.5.1 on arm64 CPU with one Torch thread and deterministic algorithms.

```sh
mkdir -p artifacts
python -B -m experiments.torch_rag artifacts/full-torch | tee artifacts/full-torch.log
python -B -m experiments.torch_rag artifacts/full-repeat > artifacts/full-repeat.log
diff -rq artifacts/full-torch artifacts/full-repeat
cmp artifacts/full-torch.log artifacts/full-repeat.log
cmp docs/torch-rag-metrics.json artifacts/full-torch/metrics.json
TMPDIR="$PWD/artifacts" python -B -m unittest discover -s tests -v
```

Both runs produced identical files and logs here. Cross-version or hardware
identity is not guaranteed. Each seed writes two full model state dictionaries
with configuration and vocabulary, training facts and per-query predictions
with input IDs. Only [metrics](torch-rag-metrics.json) are checked in.

## Protocol

No historical weights or tokenizer were available. This uses the repository's
MiniTransformerLM with 2 layers, width 32, 4 heads, FF multiplier 2, tied
embeddings, no dropout, 14 symbols and context 3. It reuses the
[cloud fixture](CHECKPOINT_RAG.md) and lexical index. The NumPy heads play
no role. For each seed exclude color v0/v1, shape v2/v3 and zone v4/v5
from both training phases. This leaves 108 facts over 48 entities.
Train from scratch to predict the supplied value from field, value and
[PRE] for 80 steps. Reload and fine-tune all weights for 120 steps with
[ANS] and 12 additional missing-value examples targeting [NONE].
Both phases use full batches, fresh AdamW at 0.003 with default weight decay
0.01 and gradient norm clipping at 1. No test-based checkpoint selection.

Index the training facts and 48 test facts about 16 separate entities.
Query by entity and field. Insert the retrieved value into the middle slot
and greedily generate one token over all 14 symbols using [ANS] in both
models. Replace the value with [NONE] or rotate it by one modulo eight
for the two interventions. NLL uses the original answer in nats.

| Exact matches | 7 | 19 | 31 | Total | Held-out pairs only |
|---|---:|---:|---:|---:|---:|
| Base + retrieval | 40 | 48 | 6 | 94/144 | 24/36 |
| Tuned + retrieval | 48 | 48 | 48 | 144/144 | 36/36 |
| Tuned without value | 0 | 0 | 0 | 0/144 | 0/36 |
| Tuned with wrong value | 0 | 0 | 0 | 0/144 | 0/36 |
| Direct extraction | 48 | 48 | 48 | 144/144 | 36/36 |

Retrieval hit every target. The tuned model abstained on every missing
value and copied every corrupted value. The base already learned copying
under a different marker. The gain measures adaptation to the answer format.
There are only 24 distinct clean generator inputs per seed, 6 unseen in
training. Repeated facts and seeds are not independent trials. This shows
no gain over extraction and tests neither natural language nor multi-token
generation, source verification or general factual knowledge.
