import tempfile
import unittest
from pathlib import Path

import torch

from experiments import torch_rag as rag


class TorchExperimentTests(unittest.TestCase):
    def test_split(self):
        for seed in (7, 19, 31):
            train, test = rag.split(seed)
            self.assertEqual((len(train), len(test)), (108, 48))
            self.assertFalse({f.entity for f in train} & {f.entity for f in test})
            pairs = {(f.field, f.value) for f in train}
            self.assertFalse(pairs & rag.HELD)
            self.assertEqual(sum((f.field, f.value) not in pairs for f in test), 12)

    def test_checkpoint_and_controls(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics = rag.run(7, out)
            def state(stage):
                return torch.load(out / f"7-{stage}.pt", weights_only=True)["model"]
            base, tuned = state("base"), state("tuned")
            for key in ("embed.weight", "blocks.0.attn.mha.in_proj_weight"):
                self.assertFalse(torch.equal(base[key], tuned[key]))
            self.assertTrue(torch.equal(tuned["embed.weight"], tuned["head.weight"]))
            self.assertEqual(metrics["hits"], 48)
            self.assertLess(metrics["tuned"]["nll"], metrics["base"]["nll"])
            self.assertGreater(metrics["tuned"]["unseen"], metrics["wrong"]["unseen"])
            self.assertGreater(metrics["missing"]["abstain"], 40)
