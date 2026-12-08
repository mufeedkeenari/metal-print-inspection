"""Check the custom planner's contract on region keys, features, and frozen orders."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plan_build.py"
SPEC = importlib.util.spec_from_file_location("plan_build", SCRIPT)
planner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(planner)


class PlanBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        ids = [f"{i:03}" for i in range(80)]
        self.train = pd.DataFrame({
            "build_id": ["A", "B"] * 40, "region_id": ids, "width": np.arange(80) % 7,
            "heat": np.arange(80) % 9, "severity": (np.arange(80) // 4) % 11,
        })
        self.unseen = pd.DataFrame({"build_id": "C", "region_id": ids, "width": 0.5, "heat": 3.0})
        self.train.loc[1, "heat"] = np.nan

    def run_plan(self, *, out="plan", fraction=None, count=7, baseline=None, sensors=None):
        train, unseen = self.folder / "train.csv", self.folder / "unseen.csv"
        self.train.to_csv(train, index=False)
        self.unseen.to_csv(unseen, index=False)
        return planner.plan(train, unseen, baseline or ["width"], sensors or ["heat"], "severity",
                            self.folder / out, fraction=fraction, count=count)

    def test_missing_data_ties_row_order_and_freeze(self):
        self.unseen.loc[self.unseen.region_id == "007", "heat"] = np.nan
        first = self.run_plan()
        csv_path = self.folder / "plan/review_order.csv"
        review = pd.read_csv(csv_path, dtype={"region_id": str})
        self.assertEqual(first["review_order_sha256"], hashlib.sha256(csv_path.read_bytes()).hexdigest())
        self.assertEqual(first["unseen_missing_values"]["heat"], 1)
        self.assertEqual(review.sensor_selected.sum(), 7)
        self.assertEqual(review.baseline_selected.sum(), 7)
        self.assertEqual(review.sort_values("baseline_rank").region_id.to_list(), sorted(self.unseen.region_id))
        self.train = self.train.sample(frac=1, random_state=7)
        self.unseen = self.unseen.sample(frac=1, random_state=9)
        replay = self.run_plan(out="replay")
        self.assertEqual(first["review_order_sha256"], replay["review_order_sha256"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_plan()

    def test_invalid_inputs_leave_no_partial_plan(self):
        for col, value, error in [
            ("build_id", "A", "overlap"), ("region_id", "same", "duplicate"),
            ("unapproved_target", 1, "unapproved"), ("width", "wrong", "nonnumeric"),
            ("heat", np.inf, "infinite"),
        ]:
            with self.subTest(col=col):
                pristine = self.unseen.copy()
                self.unseen[col] = value
                with self.assertRaisesRegex(ValueError, error):
                    self.run_plan()
                self.assertFalse((self.folder / "plan").exists())
                self.unseen = pristine
        for fraction in ["0", "1.1", "NaN", "cat", "0.00001"]:
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                self.run_plan(fraction=fraction, count=None)
        self.assertEqual(planner.budget_count(100, "0.29", None), 29)

    def test_reserved_features_and_target_copy(self):
        for sensors in [["severity"], ["xct_label"], ["groundTruth"], ["postBuildScan"], ["width"]]:
            with self.subTest(sensors=sensors), self.assertRaises(ValueError):
                self.run_plan(sensors=sensors)
        self.train["heat"] = self.train.severity
        with self.assertRaisesRegex(ValueError, "duplicates the target"):
            self.run_plan()
        self.train["heat"] = np.nan
        with self.assertRaisesRegex(ValueError, "No training measurements"):
            self.run_plan()


if __name__ == "__main__":
    unittest.main()
