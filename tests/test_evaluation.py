"""The fast checks need only NumPy, pandas and the shipped archives."""

import importlib.util
import unittest

import pandas as pd

from src.evaluation import (
    CHECKPOINTS,
    compare,
    evaluate,
    first_invalid,
    open_seed,
    sources,
)


class EvaluationTests(unittest.TestCase):
    def test_first_impossible_character(self):
        prompt = "904841="
        self.assertEqual(first_invalid(prompt, "063+841"), ("valid", 0))
        self.assertEqual(first_invalid(prompt, "061+843"), ("valid", 0))
        self.assertEqual(first_invalid(prompt, "073+841"), ("sum", 2))
        self.assertEqual(first_invalid(prompt, "063=841"), ("format", 4))
        self.assertEqual(first_invalid(prompt, "063+911"), ("range", 5))
        self.assertEqual(first_invalid(prompt, "063+842"), ("sum", 7))
        with self.assertRaises(ValueError):
            first_invalid(prompt, "63+841")

    def test_compare_is_keyed_and_sensitive(self):
        data = pd.DataFrame({"seed": [1, 2], "accuracy": [0.90, 0.99]})
        compare(data, data.iloc[::-1], ["seed"])
        with self.assertRaises(ValueError):
            compare(data, data.assign(accuracy=1), ["seed"])
        with self.assertRaises(ValueError):
            compare(data, data.iloc[[0, 0]], ["seed"])
        with self.assertRaises(ValueError):
            compare(data, data.iloc[:1], ["seed"])

    def test_all_archived_metrics(self):
        runs, curves = evaluate()
        self.assertEqual(
            runs.groupby("phase").size().to_dict(), {"exploratory": 42, "replication": 15}
        )
        self.assertEqual(len(curves), 57 * 3 * 7)
        self.assertTrue((runs.n == 1024).all())
        totals = runs[runs.phase == "replication"].groupby("arm").errors.sum()
        self.assertEqual(totals.to_dict(), {"D": 41, "G": 6, "H": 38})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch check")
    def test_uniform_prefix_tree_counts_shared_digits_once(self):
        import torch

        from src.verification import score_grid, test_cases

        with open_seed(59, sources(CHECKPOINTS, 59)[59]) as seed:
            seq = test_cases(seed, seed.table("base_predictions.csv").prompt)
        scores = torch.zeros((2, 3, 7, 12), dtype=torch.float64)
        mass, pos, neg = score_grid(scores, seq[:2])
        self.assertAlmostEqual(mass["valid"], 3 / 12**7, places=14)
        self.assertAlmostEqual(mass["near"], 6 / 12**7, places=14)
        self.assertAlmostEqual(mass["loss_1"], 1 - 1 / 12)
        self.assertAlmostEqual(mass["fail2"], 1 - 1 / 12**2)
        self.assertAlmostEqual(mass["loss_3"], 1 / 12**2 - 3 / 12**3)
        self.assertAlmostEqual(sum(mass[f"loss_{j}"] for j in range(1, 8)) + mass["valid"], 1)
        torch.testing.assert_close(pos, neg)


if __name__ == "__main__":
    unittest.main()
