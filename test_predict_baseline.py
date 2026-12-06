"""Synthetic offline regression tests. Run: python -m unittest test_predict_baseline."""
import io
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd
from evaluate_baseline import COLUMNS, load_data
from predict_baseline import predict, main


class InferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        rows = [[u, c, *rng.normal(c / 60, 1, 24)]
                for u in range(1, 11) for c in range(1, 61)]
        self.training = pd.DataFrame(rows, columns=COLUMNS)
        self.observations = self.training.iloc[:20].copy()
        self.observations["unit"] = 101

    def test_scores_and_order(self):
        result = predict(self.training, self.observations)
        self.assertEqual(list(result.columns), ["unit", "cycle", "near_failure_score"])
        pd.testing.assert_frame_equal(result[["unit", "cycle"]], self.observations[["unit", "cycle"]])
        self.assertTrue(result.near_failure_score.between(0, 1).all())
        pd.testing.assert_frame_equal(result, predict(self.training, self.observations))

    def test_single_class(self):
        with self.assertRaisesRegex(ValueError, "both target classes"):
            predict(self.training[self.training.cycle <= 20], self.observations)

    def test_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.txt"
            path.write_text("1 2\n")
            with self.assertRaisesRegex(ValueError, "26 columns"):
                load_data(path)
            path.write_text(" ".join(["1"] * 25 + ["inf"]) + "\n")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                load_data(path)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.txt"
            obs = Path(directory) / "obs.txt"
            self.training.to_csv(train, sep=" ", header=False, index=False)
            self.observations.to_csv(obs, sep=" ", header=False, index=False)
            output = io.StringIO()
            with patch("sys.argv", ["predict_baseline.py", str(train), str(obs)]), redirect_stdout(output):
                main()
            result = pd.read_csv(io.StringIO(output.getvalue()))
            self.assertEqual(len(result), 20)
            self.assertTrue(result.near_failure_score.between(0, 1).all())
            with patch("sys.argv", ["predict_baseline.py", str(train), str(train)]):
                with self.assertRaises(SystemExit):
                    main()


if __name__ == "__main__":
    unittest.main()
