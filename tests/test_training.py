"""Regression tests for paired initialization, inputs, losses and CPU replay."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from src.dataset import group_schedule, make_data, make_replication
from src.metrics import check_spectrum
from src.model import Decoder, load_model, predict, token_logps
from src.objectives import check_losses, loss_for
from src.training import conditions, config, init_lora, run_seed

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.original, cls.meta = make_data()

    def test_configuration_matches_saved_roster_and_data(self):
        replica, new_meta = make_replication()
        seen = set()
        for phase, metadata in [("exploratory", self.meta), ("replication", new_meta)]:
            cfg = config(phase)
            self.assertEqual(cfg["sha256"], {k: v["sha256"] for k, v in metadata.items()})
            for seed in cfg["seeds"]:
                (archive,) = CHECKPOINTS.glob(f"LoRA*_seed_{seed}.zip")
                with ZipFile(archive) as z:
                    arms = {
                        name.split("/")[1]
                        for name in z.namelist()
                        if name.endswith("/done.json")
                    }
                    self.assertEqual(arms, {f"{a}_{r:.0e}" for a, r in conditions(cfg)})
                    schedule = group_schedule(self.original["adapt"][1], 200, 32, seed + 121)
                    saved = np.loadtxt(
                        io.BytesIO(z.read(f"{seed}/schedule.csv")),
                        delimiter=",",
                        dtype=np.int64,
                    )
                    np.testing.assert_array_equal(schedule.numpy(), saved)
                    seen.update((seed, a) for a in arms)
        self.assertEqual(len(seen), 57)
        for k in ("sft", "adapt", "val"):
            self.assertEqual(self.meta[k], new_meta[k])

        def legal(splits):
            seq, mask = splits["test"]
            return set(map(tuple, seq[mask.bool()][:, 7:].tolist()))

        self.assertFalse(legal(self.original) & legal(replica))

    def test_losses_and_paired_initialization(self):
        base = Decoder()
        first = init_lora(base, 11)
        second = init_lora(base, 11)
        for x, y in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(sum(p.numel() for p in first.parameters() if p.requires_grad), 16384)
        seq, y = self.original["adapt"]
        ids = group_schedule(y, 1, 8, 11)[0]
        torch.testing.assert_close(token_logps(first, seq[ids]), token_logps(base, seq[ids]))
        report = check_losses(first, seq[ids], y[ids], token_logps)
        self.assertLess(report["addback_G_grad_max_abs"], 3e-6)
        self.assertLess(report["addback_H_grad_max_abs"], 3e-6)

    def test_direct_shared_prefix_gradient(self):
        # Share the first two token scores throughout each group by construction.
        y = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
        prefix = torch.ones(2, 1, 2, dtype=torch.float64, requires_grad=True)
        lp = torch.cat([prefix.expand(-1, 4, -1), torch.zeros(2, 4, 5, dtype=y.dtype)], -1)
        for arm in "DGH":
            (grad,) = torch.autograd.grad(loss_for(arm, lp, y), prefix, retain_graph=True)
            expected = -1 / 14 if arm == "G" else 0
            torch.testing.assert_close(grad, torch.full_like(grad, expected))

    def test_subspace_and_spectrum(self):
        fixture = check_spectrum()
        self.assertAlmostEqual(fixture["rotated_left"], 0.0)
        self.assertAlmostEqual(fixture["unchanged_right"], 1.0)

    def test_first_step_against_colab(self):
        # Cross-device check of the actual first archived batch and paired factors.
        model = init_lora(load_model(CHECKPOINTS, 11), 11)
        seq, y = self.original["adapt"]
        batch = group_schedule(y, 200, 32, 11 + 121)[0]
        lp = token_logps(model, seq[batch])
        params = [p for p in model.parameters() if p.requires_grad]
        with ZipFile(CHECKPOINTS / "LoRA42_seed_11.zip") as z:
            for arm in "ABCDEFGH":
                with self.subTest(arm=arm):
                    data = z.read(f"11/{arm}_5e-04/train.csv").decode()
                    expected = next(csv.DictReader(io.StringIO(data)))
                    loss = loss_for(arm, lp, y[batch])
                    grads = torch.autograd.grad(loss, params, retain_graph=True)
                    norm = torch.cat([g.flatten() for g in grads]).norm()
                    self.assertAlmostEqual(
                        float(loss.detach()), float(expected["loss"]), delta=2e-5
                    )
                    self.assertAlmostEqual(
                        float(norm), float(expected["grad_norm"]), delta=2e-5
                    )

    def test_saved_example(self):
        for arm, answer in [("D", "073+841"), ("G", "063+841"), ("H", "073+841")]:
            model = load_model(CHECKPOINTS, 109, arm)
            self.assertEqual(predict(model, "904841="), answer)
        with self.assertRaises(ValueError):
            predict(model, "904841")
        with self.assertRaises(ValueError):
            load_model(CHECKPOINTS, 109, "G", lr=5.1e-4)

    def test_smoke_and_resume(self):
        cfg = config("smoke")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_seed(root, cfg, "cpu", 0, selected=[("D", 5e-4)])
            folder = root / "0"
            self.assertFalse((folder / "finished.json").exists())
            branch = folder / "D_5e-04"
            saved = (branch / "adapter_5.pt").read_bytes()
            run_seed(root, cfg, "cpu", 0)
            self.assertTrue((folder / "finished.json").exists())
            self.assertEqual(saved, (branch / "adapter_5.pt").read_bytes())
            self.assertFalse((folder / "test.pt").exists())
            history = json.loads((folder / "sft_history.json").read_text())
            baseline = json.loads((folder / "base.json").read_text())
            self.assertEqual(baseline["step"], min(history, key=lambda x: x["val_nll"])["step"])
            with (branch / "predictions.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(predict(load_model(root, 0, "D"), row["prompt"]), row["response"])


if __name__ == "__main__":
    unittest.main()
