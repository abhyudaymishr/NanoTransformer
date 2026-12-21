# NanoTransformer

A tiny causal language model in PyTorch. Slide a window over three tokens and predict the fourth.

```mermaid
flowchart LR
    A["Three token IDs"] --> B["Token + position<br/>embeddings"]
    B --> C["4 transformer blocks<br/>4 attention heads each"]
    C --> D["Final layer norm<br/>Last position"]
    D --> E["10,000 next-token<br/>scores"]
    B -. shared token weights .-> E
    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef output fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B input
    class C,D model
    class E output
```

The [default configuration](configs/base.json) has **2,073,728 parameters** and a hidden width of 128.
Each [transformer block](nanotransformer/model.py) uses causal self-attention followed by a feed-forward network.
The output layer reuses the token embedding weights.

[Train on text](#train-on-text) · [Explore retrieval](#retrieval-in-three-tokens) · [Install from PyPI](#pypi-install)

## Oxford dictionary experiment

A smaller, two-layer NanoTransformer trained on **1,160,528 tokens** from
the *Oxford Basic American Dictionary* (2011). On 63,521 held-out tokens,
test perplexity was **12.835** for NanoTransformer and **34.822** for a
count baseline using the same three-token context. Lower is better.

[Explore four epochs in MLflow](docs/OXFORD_MLFLOW.md) · [Recorded metrics](docs/oxford-metrics.json)

## Retrieval in three tokens

How much can a model do with one token of evidence? In this separate synthetic
experiment, a lexical index finds a fact. Only the field, the retrieved value
and an answer marker reach the model. The entity ID stays with the retriever.

Here is one held-out query from seed 7. Each path shows the same fine-tuned
model with a different value in the middle slot.

```mermaid
flowchart LR
    Q["item048 color"] --> R[("Fact index")]
    R -->|Retrieved| A["color · v6 · [ANS]"]
    R -->|Removed| B["color · [NONE] · [ANS]"]
    R -->|Corrupted| C["color · v7 · [ANS]"]
    A --> D["v6 · correct"]
    B --> E["[NONE] · abstained"]
    C --> F["v7 · incorrect"]
    style D fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    style E fill:#f1f5f9,stroke:#64748b,color:#0f172a
    style F fill:#ffe4e6,stroke:#e11d48,color:#881337
```

### What changed after fine-tuning?

Three fresh, two-layer PyTorch models each answered 48 held-out queries.
The retrieval index contained the test facts. Training excluded the test
entities and six field–value pairs.

| Answer method | Exact matches | Held-out pairs only |
|---|---:|---:|
| Base model with retrieval | 94/144 | 24/36 |
| Fine-tuned model with retrieval | **144/144** | **36/36** |
| Direct extraction from the retrieved fact | 144/144 | 36/36 |

The model matched direct extraction. It abstained on all 144 missing-value
queries and copied all 144 corrupted values. The task tests single-token
copying and gives no evidence that the model can verify a source.

[Full PyTorch protocol](docs/TORCH_RAG.md) · [Per-seed metrics](docs/torch-rag-metrics.json) · [Separate head-only experiment](docs/CHECKPOINT_RAG.md)

## Train on text

```mermaid
flowchart LR
    A["UTF-8 text"] --> B["Byte-level BPE"]
    B --> C["Token IDs and splits"]
    C --> D["Train and validate"]
    D --> E["best.pt"]
    E --> F["Loss and perplexity"]
    E --> G["Inference latency"]
    C --> H["Trigram baseline"]
```

Run the following commands from the repository root. The tokenizer, data
and metrics go in `artifacts/`. Model weights go in `checkpoints/`.

### 1. Environment
```bash
python -m venv venv
source venv/bin/activate
python scripts/install_deps.py
```

### 2. Tokenizer and data
Place a UTF-8 corpus at `data/corpus.txt`, or use the optional helper to download 50 MB of English text.

```bash
python scripts/download_corpus.py --out data/corpus.txt --target-mb 50
```

Train the byte-level BPE tokenizer.

```bash
python scripts/train_tokenizer.py --corpus data/corpus.txt --vocab-size 10000 --out artifacts/tokenizer.json
```

Encode the corpus and split the token IDs into training, validation and test sets.

```bash
python scripts/prepare_data.py --corpus data/corpus.txt --tokenizer artifacts/tokenizer.json --out artifacts/data_ids.pt --splits-out artifacts/splits.pt
```

### 3. Train
```bash
python train.py --config configs/base.json
```

### 4. Evaluate
```bash
python eval.py --config configs/base.json --checkpoint checkpoints/best.pt
```

### 5. Trigram baseline (add-k smoothing)
```bash
python baseline_trigram.py --config configs/base.json --k 0.1
```

### 6. Latency
```bash
python measure_latency.py --config configs/base.json --checkpoint checkpoints/best.pt --iters 200 --warmup 10
```

## PyPI install
```bash
pip install nanotransformer
```

Use the installed commands with your own configuration and checkpoint paths.

```bash
nanotransformer-train --config /path/to/config.json
nanotransformer-eval --config /path/to/config.json --checkpoint /path/to/checkpoint.pt
nanotransformer-baseline --config /path/to/config.json --k 0.1
nanotransformer-latency --config /path/to/config.json --checkpoint /path/to/checkpoint.pt
```
