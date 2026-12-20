"""Train and reload full MiniTransformerLM checkpoints on symbolic evidence."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from experiments.checkpoint_rag import (
    FIELDS, NONE, TOK, VALUES, VOCAB, LexicalIndex, context, facts, wrong_evidence,
)
from nanotransformer.model import MiniTransformerLM

CONFIG = dict(vocab_size=len(VOCAB), d_model=32, n_layers=2, n_heads=4,
              ff_mult=2, context_len=3, dropout=0.0)
HELD = {(field, value) for i, field in enumerate(FIELDS)
        for value in VALUES[2*i:2*i+2]}


def split(seed):
    train, test = facts(seed)
    return [f for f in train if (f.field, f.value) not in HELD], test


def fit(model, train, marker, steps, path, seed):
    x = [context(f.field, f, marker) for f in train]
    y = [TOK[f.value] for f in train]
    if marker == "[ANS]":
        x.extend([context(field, None) for field in FIELDS] * 4)
        y.extend([NONE] * 12)
    x, y = torch.tensor(x), torch.tensor(y)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = cross_entropy(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 20 == 0:
            print(seed, marker, step, loss.item())
    torch.save(dict(model=model.state_dict(), config=CONFIG, vocab=VOCAB,
                    seed=seed, marker=marker, steps=steps), path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    loaded = MiniTransformerLM(**saved["config"])
    loaded.load_state_dict(saved["model"])
    return loaded.eval()


@torch.no_grad()
def evaluate(model, test, docs, rows, name):
    x = torch.tensor([context(f.field, d) for f, d in zip(test, docs)])
    gold = torch.tensor([TOK[f.value] for f in test])
    logits = model(x)
    pred = logits.argmax(1)
    for row, tokens, p in zip(rows, x.tolist(), pred.tolist()):
        row[name] = dict(input=tokens, prediction=VOCAB[p])
    unseen = torch.tensor([(f.field, f.value) in HELD for f in test])
    return dict(correct=int((pred == gold).sum()), unseen=int((pred[unseen] == gold[unseen]).sum()),
                abstain=int((pred == NONE).sum()), nll=cross_entropy(logits, gold).item(),
                follows=sum(d is not None and TOK[d.value] == int(p) for d, p in zip(docs, pred)))


def run(seed, out):
    torch.manual_seed(seed)
    train, test = split(seed)
    index = LexicalIndex(train + test)
    docs = [index.top1(f"{f.entity} {f.field}") for f in test]
    rows = [dict(query=f.doc_id, gold=f.value, document=d.doc_id, extraction=d.value)
            for f, d in zip(test, docs)]
    base = fit(MiniTransformerLM(**CONFIG), train, "[PRE]", 80, out / f"{seed}-base.pt", seed)
    tuned = fit(base, train, "[ANS]", 120, out / f"{seed}-tuned.pt", seed)
    # fit updates in place, so restore the pre-adaptation state for comparison.
    base.load_state_dict(torch.load(out / f"{seed}-base.pt", weights_only=True)["model"])
    base.eval()
    metrics = dict(hits=sum(d.doc_id == f.doc_id for f, d in zip(test, docs)),
                   extraction=sum(d.value == f.value for f, d in zip(test, docs)))
    for name, model, evidence in [
        ("base", base, docs), ("tuned", tuned, docs),
        ("missing", tuned, [None] * len(test)),
        ("wrong", tuned, [wrong_evidence(d) for d in docs]),
    ]:
        metrics[name] = evaluate(model, test, evidence, rows, name)
    (out / f"{seed}.json").write_text(json.dumps(dict(
        train=[f.text for f in train], predictions=rows, vocab=VOCAB), indent=2))
    print(seed, metrics)
    return metrics


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(platform.python_version(), torch.__version__, np.__version__, platform.machine(), CONFIG)
    results = {seed: run(seed, out) for seed in (7, 19, 31)}
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
