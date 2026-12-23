"""Trace the five figures and the worked example back to data and saved weights."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import VOCAB, make_data
from src.model import load_model, predict, token_logps
from src.verification import token_ids

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


class FindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.runs = pd.read_csv(DATA / "runs57.csv")
        cls.prob = pd.read_csv(DATA / "probability20.csv")
        cls.prompts = pd.read_csv(DATA / "prompts20.csv")

    def test_cancellation_example(self):
        seq, rewards = make_data()[0]["adapt"]
        group = pd.read_csv(DATA / "example_group.csv")
        words = ["".join(VOCAB[i] for i in row) for row in seq[0].tolist()]
        self.assertEqual((group.prompt + group.candidate).tolist(), words)
        np.testing.assert_array_equal(group.reward, rewards[0].numpy())
        self.assertEqual(group.candidate.str[:2].nunique(), 1)
        self.assertGreater(group.candidate.str[:4].nunique(), 1)
        self.assertEqual(group.candidate.str[4:6].nunique(), 1)
        self.assertEqual((group.reward - group.reward.mean()).sum(), 0)

    def test_rank_dynamics_and_interaction(self):
        self.assertEqual(
            self.runs.source.value_counts().to_dict(),
            {"original": 24, "extension": 18, "replication": 15},
        )
        self.assertEqual(
            self.runs.phase.value_counts().to_dict(), {"exploratory": 42, "replication": 15}
        )
        self.assertTrue((self.runs.delta_erank < 0).all())
        curves = pd.read_csv(DATA / "trajectories42.csv")
        ids = ["lr", "seed", "arm"]
        rank = curves[curves.projection == "All"].pivot(
            index=ids, columns="step", values="erank"
        )
        changes = (rank[200] - rank[25]).unstack("arm")
        table = pd.read_csv(ROOT / "tables/table1.csv").set_index(["lr", "arm"])
        means = (rank[200] - rank[25]).groupby(["lr", "arm"]).mean()
        np.testing.assert_allclose(
            means, table.delta_erank.loc[means.index], atol=1e-10, rtol=0
        )
        for rate, wins in [(5e-6, 3), (5e-5, 1), (5e-4, 3)]:
            s = changes.loc[rate]
            self.assertEqual((s.D > s.A).sum(), wins)
        for rate, expected, positive in [(5e-5, 0.0549814, 2), (5e-4, 0.4405339, 3)]:
            s = changes.loc[rate]
            interaction = (s.D - s.C) - (s.B - s.A)
            self.assertAlmostEqual(interaction.mean(), expected, places=6)
            self.assertEqual((interaction > 0).sum(), positive)

    def test_paired_replication(self):
        results = self.prompts.pivot(index=["seed", "prompt"], columns="arm", values="correct")
        self.assertEqual(results.shape, (5120, 4))
        self.assertFalse(results.isna().any().any())
        errors = (1 - results).groupby("seed").sum()
        self.assertEqual(errors.sum().to_dict(), {"D": 41, "G": 6, "H": 38, "SFT": 0})
        self.assertEqual((errors.D - errors.G).to_dict(), {59: 0, 71: 1, 83: 0, 97: 9, 109: 25})
        self.assertFalse((results.G < results.D).any())
        table = pd.read_csv(ROOT / "tables/table2.csv").set_index("arm")
        self.assertEqual(table.errors.to_dict(), errors.sum().to_dict())
        valid = self.prompts.groupby(["seed", "arm"]).valid.mean().unstack()
        gain = 100 * (valid.G - valid.D)
        self.assertTrue((gain > 0).all())
        self.assertEqual((valid.G > valid.H).sum(), 4)
        self.assertTrue((valid.SFT > valid.G).all())
        self.assertAlmostEqual(gain.mean(), 0.97455972)
        self.assertAlmostEqual(100 * (valid.H - valid.D).mean(), 0.16394199)

    def test_first_exit_decomposition(self):
        cols = [f"loss_{j}" for j in range(1, 8)]
        for frame in (self.runs, self.prob):
            np.testing.assert_allclose(
                frame[cols].sum(axis=1) + frame.valid, 1, atol=1e-12, rtol=0
            )
        p = self.prob.set_index(["seed", "arm"])
        prefix = (p.loss_1 + p.loss_2).unstack()
        late = (p.loss_5 + p.loss_6).unstack()
        self.assertTrue((prefix.G < prefix[["D", "H"]].min(axis=1)).all())
        self.assertTrue((late.H < late[["D", "G"]].min(axis=1)).all())
        self.assertAlmostEqual(100 * (prefix.D - prefix.G).mean(), 0.90602081)
        prefix_counts = self.prompts.first_invalid.isin([1, 2]).groupby(self.prompts.arm).sum()
        self.assertEqual(prefix_counts.to_dict(), {"D": 36, "G": 2, "H": 35, "SFT": 0})

    @torch.inference_mode()
    def test_seed_109_case(self):
        prompt = "904841="
        rows = self.prompts[(self.prompts.seed == 109) & (self.prompts.prompt == prompt)]
        legal = token_ids([prompt + s for s in ["063+841", "062+842", "061+843"]])
        for arm in ["SFT", "D", "G", "H"]:
            row = rows.set_index("arm").loc[arm]
            model = load_model(ROOT / "checkpoints", 109, arm)
            self.assertEqual(predict(model, prompt), row.response)
            self.assertEqual(row.response, "073+841" if arm in ("D", "H") else "063+841")
            self.assertEqual(row.first_invalid, 2 if arm in ("D", "H") else 0)
            logp = token_logps(model, legal).double()
            self.assertAlmostEqual(logp.sum(1).exp().sum().item(), row.valid, delta=2e-5)
            self.assertAlmostEqual(1 - logp[0, :2].sum().exp().item(), row.fail2, delta=2e-5)


if __name__ == "__main__":
    unittest.main()
