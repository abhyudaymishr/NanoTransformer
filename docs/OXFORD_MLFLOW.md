# Oxford dictionary experiment in MLflow

The 132,800-parameter MiniTransformerLM reached **12.835 test perplexity**
on held-out pages of the *Oxford Basic American Dictionary* (2011).
The count baseline reached **34.822** on the same tokens. Lower is better.

| Epoch | Training loss | Validation loss | Validation perplexity |
|---:|---:|---:|---:|
| 1 | 3.6943 | 2.7230 | 15.226 |
| 2 | 2.5670 | 2.5760 | 13.145 |
| 3 | 2.4381 | 2.5007 | 12.191 |
| **4** | **2.3712** | **2.4819** | **11.964** |

## Explore the recorded run

From the repository root, validate the [metrics export](oxford-metrics.json)
with the Python standard library. To explore the charts, use a separate
environment with MLflow. The following commands target macOS or Linux
and were designed for Python 3.13.

```bash
python -m experiments.oxford_mlflow --check
python -m venv artifacts/mlflow-env
source artifacts/mlflow-env/bin/activate
python -m pip install mlflow==3.19.0
export MLFLOW_ENABLE_TELEMETRY=false
python -m experiments.oxford_mlflow
mlflow server --backend-store-uri "sqlite:///$PWD/artifacts/oxford-report/mlflow.db" \
  --host 127.0.0.1 --port 5051 --no-serve-artifacts
```

Open http://127.0.0.1:5051 and select **Model training → NanoTransformer-Oxford
→ Oxford 2011 · metrics replay**. Plot `train_loss` and `val_loss` by step.
Each step represents one epoch. The dashboard timestamps reflect the import.
The `seconds` metric records the original epoch durations.

The [importer](../experiments/oxford_mlflow.py) reuses a completed run for
the same report. Only the JSON report is attached. The experiment was
logged after training, and replay requires no PDF, tokenizer or checkpoint.
The private training data and weights are excluded, so this reproduces
the dashboard metrics only.

## Training and evaluation

| Partition | PDF pages, inclusive | Tokens |
|---|---:|---:|
| Training | 15–490 | 1,160,528 |
| Validation | 491–517 | 65,995 |
| Test | 518–544 | 63,521 |

PDFKit extracted the text. Preprocessing removed recurring publisher text
and page numbers. The tokenizer used 768 common training pieces plus
256 fallback bytes. This vocabulary differs from the default BPE setup.

The model trained from scratch on CPU with seed 1234, two layers, width 64,
four heads and a three-token context. AdamW used a peak learning rate of
0.003, 200 warmup steps and a cosine schedule. The lowest validation loss
selected epoch 4. The baseline counted next tokens after the same three
tokens with fixed add-0.1 smoothing.

This is one run on alphabetically ordered pages. Entries can span split
boundaries, and repeated formatting can aid prediction. Perplexity measures
next-token prediction. Definition accuracy and question answering were
not evaluated.
