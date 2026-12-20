"""Bounded, offline checkpoint adaptation and retrieval-conditioned next-token QA."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("color", "shape", "zone")
VALUES = tuple(f"v{i}" for i in range(8))
VOCAB = (*FIELDS, *VALUES, "[NONE]", "[PRE]", "[ANS]")
TOK = {name: idx for idx, name in enumerate(VOCAB)}
NONE = TOK["[NONE]"]
WIDTH, HEADS, LAYERS, CONTEXT = 32, 4, 2, 3


@dataclass(frozen=True)
class Fact:
    entity: str
    field: str
    value: str

    @property
    def doc_id(self):
        return f"{self.entity}/{self.field}"

    @property
    def text(self):
        return f"{self.entity} {self.field}: {self.value}"


def facts(seed):
    """Disjoint entity splits; each field has balanced answers within each split."""
    rng = np.random.default_rng(seed)
    splits = []
    for lo, hi in ((0, 48), (48, 64)):
        rows = []
        for field in FIELDS:
            vals = rng.permutation(np.tile(VALUES, (hi - lo) // len(VALUES)))
            rows.extend(Fact(f"item{i:03}", field, str(v)) for i, v in zip(range(lo, hi), vals))
        splits.append(rows)
    return tuple(splits)


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class LexicalIndex:
    def __init__(self, docs):
        self.docs = [(doc, terms(doc.text)) for doc in docs]

    def top1(self, query):
        query_terms = terms(query)
        if not query_terms:
            return None
        # Rank by lexical overlap and break ties deterministically. Require full
        # coverage on this intentionally simple two-term synthetic query schema.
        found = [(len(query_terms & ts), doc.doc_id, doc) for doc, ts in self.docs]
        if not found:
            return None
        hits, _, doc = min(found, key=lambda row: (-row[0], row[1]))
        return doc if hits == len(query_terms) else None


def context(field, evidence, task="[ANS]"):
    """Only the retrieved value, not the gold answer, enters the evidence slot."""
    return [TOK[field], NONE if evidence is None else TOK[evidence.value], TOK[task]]


def wrong_evidence(doc):
    """Counterfactual document: matching query but a different supplied value."""
    return Fact(doc.entity, doc.field, VALUES[(VALUES.index(doc.value) + 1) % len(VALUES)])


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NumpyBackbone:
    """Independent mirror of the project's inference scaffold, not a Torch port.

    Token/position embeddings, causal multi-head attention, pre-norm residual
    blocks, GELU MLP, and final normalization. No production weights are loaded.
    We train an untied output head over the frozen features.
    """
    def __init__(self, seed):
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        self.token = rng.normal(0, 0.5, (len(VOCAB), WIDTH))
        self.pos = rng.normal(0, 0.25, (CONTEXT, WIDTH))
        self.blocks = [
            (rng.normal(0, 1 / WIDTH**0.5, (WIDTH, 3 * WIDTH)),
             rng.normal(0, 1 / WIDTH**0.5, (WIDTH, WIDTH)),
             rng.normal(0, 1 / WIDTH**0.5, (WIDTH, 2 * WIDTH)),
             rng.normal(0, 1 / (2 * WIDTH)**0.5, (2 * WIDTH, WIDTH)))
            for _ in range(LAYERS)
        ]

    @staticmethod
    def norm(x):
        centered = x - x.mean(axis=-1, keepdims=True)
        return centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)

    def features(self, contexts):
        x = self.token[np.asarray(contexts, dtype=np.int64)] + self.pos
        b, t, d = x.shape
        causal_mask = np.triu(np.ones((t, t), dtype=bool), k=1)
        for qkv, out, up, down in self.blocks:
            q, k, v = (a.reshape(b, t, HEADS, d // HEADS).transpose(0, 2, 1, 3)
                       for a in np.split(self.norm(x) @ qkv, 3, axis=-1))
            scores = (q @ k.swapaxes(-1, -2)) / (d // HEADS)**0.5
            scores = np.where(causal_mask, -np.inf, scores)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            x = x + ((weights @ v).transpose(0, 2, 1, 3).reshape(b, t, d) @ out)
            z = self.norm(x) @ up
            x = x + (0.5 * z * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))) @ down
        return self.norm(x[:, -1, :])

    @property
    def initial_head(self):
        return self.token.T.copy()


class TorchBackbone:
    """Use the original MiniTransformerLM when PyTorch is already installed."""
    def __init__(self, seed, checkpoint=None):
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch is not installed. Use --backend numpy or an existing PyTorch environment.") from exc
        from nanotransformer.model import MiniTransformerLM
        self.torch = torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if checkpoint is None:
            self.model = MiniTransformerLM(len(VOCAB), d_model=WIDTH, n_layers=LAYERS,
                                           n_heads=HEADS, ff_mult=2, context_len=CONTEXT)
        else:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            cfg = state["config"]
            if cfg["context_len"] != CONTEXT or cfg["vocab_size"] < len(VOCAB):
                raise ValueError("Checkpoint requires three-token context and enough token IDs.")
            self.model = MiniTransformerLM(**{k: cfg[k] for k in
                                             ("vocab_size", "d_model", "n_layers", "n_heads",
                                              "ff_mult", "context_len", "dropout")})
            self.model.load_state_dict(state["model"], strict=True)
        # Keep the original tied head intact; adapt a separate copy of its rows.
        # External checkpoints reuse only the first len(VOCAB) token IDs as
        # symbolic slots. This is intentionally not language-tokenizer QA.
        self.model.eval().requires_grad_(False)

    def features(self, contexts):
        torch = self.torch
        x = torch.as_tensor(contexts, dtype=torch.long)
        with torch.no_grad():
            pos = torch.arange(x.shape[1])
            h = self.model.embed(x) + self.model.pos(pos)
            for block in self.model.blocks:
                h = block(h)
            return self.model.ln_f(h[:, -1, :]).numpy().astype(np.float64)

    @property
    def initial_head(self):
        return self.model.head.weight.detach()[:len(VOCAB)].numpy().T.astype(np.float64).copy()


def fit_head(x, labels, initial, steps, lr=0.025):
    """Full-batch Adam on the output projection only; don't mutate its input."""
    w = initial.copy()
    m, v = np.zeros_like(w), np.zeros_like(w)
    rows = np.arange(len(labels))
    for t in range(1, steps + 1):
        z = x @ w
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[rows, labels] -= 1
        g = x.T @ p / len(labels)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        w -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return w


def score(logits, gold):
    z = logits - logits.max(axis=1, keepdims=True)
    labels = np.asarray(gold)
    loss = np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(labels)), labels]
    pred = logits.argmax(axis=1)
    return {"exact_match": float(np.mean(pred == labels)), "nll": float(loss.mean()),
            "n": len(labels)}, pred


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run(out, seed=7, warmup=80, tune=120, backend="numpy", checkpoint=None):
    if not (0 <= seed < 2**32 and 1 <= warmup <= 500 and 1 <= tune <= 500):
        raise ValueError("Use seed in [0, 2^32), warmup and tune steps in [1, 500].")
    if checkpoint is not None and backend != "torch":
        raise ValueError("Repository checkpoints require --backend torch.")
    if checkpoint is not None and not checkpoint.is_file():
        raise ValueError("The supplied repository checkpoint is not a readable file.")
    backbone = NumpyBackbone(seed) if backend == "numpy" else TorchBackbone(seed, checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    train, test = facts(seed)
    index = LexicalIndex(train + test)
    gold_train = [TOK[f.value] for f in train]
    # The base checkpoint is a different synthetic task marker. For an external
    # repository checkpoint, start directly from its copied projection instead.
    base = backbone.initial_head
    if checkpoint is None:
        x_pre = backbone.features([context(f.field, f, "[PRE]") for f in train])
        base = fit_head(x_pre, gold_train, base, warmup)
    base_file = out / "base_head.npz"
    np.savez_compressed(base_file, head=base, seed=seed, vocab=VOCAB, backend=backend)
    with np.load(base_file, allow_pickle=False) as saved:
        base = saved["head"]
    x_tune = backbone.features([context(f.field, f) for f in train] +
                              [context(field, None) for field in FIELDS] * 4)
    tuned = fit_head(x_tune, gold_train + [NONE] * (4 * len(FIELDS)), base, tune)
    np.savez_compressed(out / "adapted_head.npz", head=tuned, seed=seed, vocab=VOCAB, backend=backend)

    gold = [TOK[f.value] for f in test]
    retrieved = [index.top1(f"{f.entity} {f.field}") for f in test]
    wrong = [wrong_evidence(f) for f in test]
    a = backbone.features([context(f.field, d) for f, d in zip(test, retrieved)])
    b = backbone.features([context(f.field, None) for f in test])
    c = backbone.features([context(f.field, d) for f, d in zip(test, wrong)])
    runs = {"base_with_retrieval": a @ base, "adapted_with_retrieval": a @ tuned,
            "adapted_without_retrieval": b @ tuned, "adapted_wrong_evidence": c @ tuned}
    report, preds = {}, {}
    for key, logits in runs.items():
        report[key], preds[key] = score(logits, gold)
    wrong_ids = np.array([TOK[f.value] for f in wrong])
    report["wrong_evidence_follow_rate"] = float(np.mean(preds["adapted_wrong_evidence"] == wrong_ids))
    report["retrieval_hit_at_1"] = float(np.mean([d == f for f, d in zip(test, retrieved)]))
    report["retrieval_only_exact_match"] = float(np.mean([d is not None and d.value == f.value
                                                        for f, d in zip(test, retrieved)]))
    unknown = [index.top1(f"item999 {field}") for field in FIELDS]
    report["unknown_retrieval_abstentions"] = sum(d is None for d in unknown)
    report["model_abstained_without_retrieval"] = int(np.sum(preds["adapted_without_retrieval"] == NONE))
    report["head_l2_change"] = float(np.linalg.norm(tuned - base))
    report["run"] = {"seed": seed, "backend": backend, "warmup_steps": warmup if checkpoint is None else 0,
                     "adaptation_steps": tune, "train_facts": len(train), "test_facts": len(test),
                     "train_entities": len({f.entity for f in train}), "test_entities": len({f.entity for f in test}),
                     "base_source": "fresh synthetic warm-up" if checkpoint is None else "supplied project checkpoint",
                     "base_source_sha256": None if checkpoint is None else file_digest(checkpoint),
                     "base_head_sha256": file_digest(base_file),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "torch": getattr(getattr(backbone, "torch", None), "__version__", None),
                     "context_tokens": CONTEXT, "adapted_parameters": int(tuned.size)}
    write_json(out / "metrics.json", report)
    with (out / "predictions.jsonl").open("w") as stream:
        for i, (f, doc) in enumerate(zip(test, retrieved)):
            row = {"query": f"{f.entity} {f.field}", "gold": f.value,
                   "expected_doc": f.doc_id, "retrieved_doc": None if doc is None else doc.doc_id,
                   "retrieved_text": None if doc is None else doc.text,
                   "wrong_evidence_text": wrong[i].text,
                   "context": [VOCAB[t] for t in context(f.field, doc)],
                   "predictions": {key: VOCAB[p[i]] for key, p in preds.items()}}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    write_json(out / "data.json", {"train": [asdict(f) for f in train],
                                  "test": [asdict(f) for f in test]})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new run directory; never overwrites")
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--checkpoint", type=Path, help="optional trusted repository training checkpoint (Torch only)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--tune-steps", type=int, default=120)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    try:
        report = run(args.out, args.seed, args.warmup_steps, args.tune_steps, args.backend, args.checkpoint)
    except (ValueError, RuntimeError, FileExistsError, KeyError) as exc:
        parser.exit(2, f"Experiment not completed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
