"""Run with python -m unittest test_demo from the extracted directory."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from eeg_pipeline import COLUMNS, STAGE_1, classify, count_votes, features

DEMO = Path(__file__).resolve().parent / "demo"


class DemoTest(unittest.TestCase):
    def test_examples(self):
        bundle = []
        for i in (1, 2):
            model = XGBClassifier(n_jobs=1)
            model.load_model(DEMO / f"stage{i}.json")
            bundle.extend([model, None])
        expected = [([18, 6], None), ([5, 19], [15, 6, 3]),
                    ([2, 22], [5, 14, 5]), ([0, 24], [1, 8, 15])]
        for i, counts in enumerate(expected, start=1):
            with self.subTest(sample=i):
                frame = pd.read_csv(DEMO / f"sample_{i:02}.csv")
                self.assertEqual(frame.shape, (24, 18))
                self.assertEqual(frame.columns.tolist(), COLUMNS)
                first, second = classify(frame, bundle)
                self.assertEqual(list(first[1].values()), counts[0])
                self.assertEqual(list(second[1].values()) if second else None, counts[1])

    def test_bad_inputs(self):
        for values in [[0]*17, [None]*18, [np.inf]*18, ["text"]*18]:
            with self.assertRaises(ValueError):
                features(pd.DataFrame([values]))

    def test_tie(self):
        label, _ = count_votes([0, 1], STAGE_1, 2)
        self.assertEqual(label, "Inconclusive (tie)")


if __name__ == "__main__":
    unittest.main()

