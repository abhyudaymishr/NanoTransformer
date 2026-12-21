import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from experiments.oxford_mlflow import REPORT, replay, validate


class OxfordReportTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(REPORT.read_text())

    def test_history(self):
        validate(self.report)
        self.report["epochs"].pop()
        with self.assertRaises(ValueError):
            validate(self.report)

    def test_inconsistent_scores(self):
        self.report["metrics"]["checkpoint_test_ppl"] = 1
        with self.assertRaises(ValueError):
            validate(self.report)

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "Optional MLflow dependency")
    def test_local_replay(self):
        from mlflow.tracking import MlflowClient

        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp).resolve()
            rid = replay(store)
            self.assertEqual(replay(store), rid)
            client = MlflowClient(tracking_uri=f"sqlite:///{store / 'mlflow.db'}")
            run = client.get_run(rid)
            self.assertEqual(run.info.status, "FINISHED")
            self.assertEqual(run.data.params, self.report["params"])
            for key, value in self.report["metrics"].items():
                self.assertAlmostEqual(run.data.metrics[key], value)
            for key in self.report["epochs"][0]:
                history = client.get_metric_history(rid, key)
                self.assertEqual({m.step: m.value for m in history},
                                 {i: e[key] for i, e in enumerate(self.report["epochs"], 1)})
            self.assertEqual([a.path for a in client.list_artifacts(rid)], [REPORT.name])
