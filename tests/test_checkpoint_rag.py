import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import checkpoint_rag as exp


class DatasetAndRetrievalTests(unittest.TestCase):
    def test_partitions_balance_and_do_not_share_entities(self):
        train, test = exp.facts(7)
        self.assertEqual((len(train), len(test)), (144, 48))
        self.assertFalse({f.entity for f in train} & {f.entity for f in test})
        for rows, expected in ((train, 6), (test, 2)):
            for field in exp.FIELDS:
                for value in exp.VALUES:
                    self.assertEqual(sum(f.field == field and f.value == value for f in rows), expected)

    def test_retrieval_distinguishes_entity_and_field_and_can_abstain(self):
        gold = exp.Fact("item007", "color", "v0")
        docs = [exp.Fact("item008", "color", "v1"), exp.Fact("item007", "shape", "v2"), gold]
        index = exp.LexicalIndex(docs)
        self.assertEqual(index.top1("color item007"), gold)
        self.assertIsNone(index.top1("color item999"))
        self.assertIsNone(index.top1(""))
        self.assertIsNone(exp.LexicalIndex([]).top1("item007 color"))

    def test_retrieved_value_is_the_only_evidence_slot(self):
        f = exp.Fact("item007", "color", "v0")
        a, b, c = (exp.context(f.field, d) for d in (f, None, exp.wrong_evidence(f)))
        self.assertEqual(a[::2], b[::2])
        self.assertEqual(b[::2], c[::2])
        self.assertEqual(len(a), 3)
        self.assertEqual(b[1], exp.NONE)
        self.assertNotEqual(a[1], c[1])


class AdaptationTests(unittest.TestCase):
    def test_fit_changes_head_without_changing_base_or_backbone(self):
        model = exp.NumpyBackbone(7)
        base = model.initial_head
        base_copy = base.copy()
        x = model.features([[0, 3, exp.TOK["[ANS]"]], [1, 4, exp.TOK["[ANS]"]]])
        adapted = exp.fit_head(x, [3, 4], base, 3)
        np.testing.assert_array_equal(base_copy, base)
        np.testing.assert_array_equal(base_copy, model.initial_head)
        self.assertGreater(float(np.linalg.norm(adapted - base)), 0)

    def test_cli_writes_metrics_predictions_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            args = [sys.executable, "-B", "experiments/checkpoint_rag.py", "--out", str(out),
                    "--warmup-steps", "2", "--tune-steps", "3"]
            run = subprocess.run(args, capture_output=True, text=True, check=True)
            report = json.loads(run.stdout)
            self.assertEqual(report["retrieval_hit_at_1"], 1.0)
            self.assertEqual(report["unknown_retrieval_abstentions"], 3)
            self.assertGreater(report["head_l2_change"], 0)
            self.assertEqual(len((out / "predictions.jsonl").read_text().splitlines()), 48)
            self.assertTrue((out / "base_head.npz").is_file())
            self.assertTrue((out / "adapted_head.npz").is_file())
            again = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(again.returncode, 2)


if __name__ == "__main__":
    unittest.main()
