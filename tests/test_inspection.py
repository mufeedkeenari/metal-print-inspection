"""Regression test for the boundary between predicting and opening the reference."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/inspection.py"
SPEC = importlib.util.spec_from_file_location("inspection", SCRIPT)
inspection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inspection)


class BlindReplayTest(unittest.TestCase):
    def test_freeze_without_held_reference_then_score_and_detect_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results/process").mkdir(parents=True)
            (root / "outputs").mkdir()
            (root / "outputs/indication_review.csv").write_text("part,candidate_id,disposition,reason\n")
            (root / "scripts").mkdir()
            (root / "scripts/inspection.py").write_bytes(SCRIPT.read_bytes())
            (root / "PILOT.md").write_text("fixed comparison")
            spatial = pd.DataFrame({"ix": np.arange(32), "iy": 0, "iz": 0})
            design = spatial.assign(design_inside=1, design_surface_distance_mm=0.1,
                                    design_downskin_distance_mm=0.4)
            design.to_csv(root / "results/design_geometry.csv", index=False)
            features = pd.concat([spatial.assign(part=p, x_mm=(spatial.ix + 0.5) / 4,
                                 y_mm=0.125, z_mm=0.125, n_points=2, power=100.0,
                                 cmd_power_w_mean=100.0, cmd_speed_mm_s_mean=800.0)
                                 for p in range(1, 5)])
            features.to_csv(root / "results/process/regions.csv.gz", index=False)
            (root / "results/process/features.json").write_text(json.dumps(
                ["power", *inspection.BASIC_COMMANDS]))
            candidates = pd.DataFrame({"candidate_id": [1, 2, 3], "local_x_mm": [1, 1.01, 10],
                                       "local_y_mm": 0.1, "local_z_mm": 0.1})
            for part in range(1, 4):
                candidates.assign(part=part).to_csv(
                    root / f"outputs/ct_candidates_part{part}.csv", index=False)
            with patch.object(inspection, "ROOT", root), patch.object(
                    inspection, "__file__", str(root / "scripts/inspection.py")):
                inspection.freeze()
                candidates.assign(part=4).to_csv(root / "outputs/ct_candidates_part4.csv", index=False)
                inspection.score()
                coverage = json.loads((root / "results/coverage.json").read_text())
                self.assertEqual(coverage["excluded_candidates"], 1)
                self.assertEqual(coverage["eligible_candidates"], 2)
                self.assertEqual(coverage["regions_with_candidates"], 1)
                scores = pd.read_csv(root / "results/part4_scores.csv")
                self.assertTrue(scores.query("budget == 0.10").reviewed.eq(3).all())
                ranking = root / "results/part4_ranking.csv"
                ranking.write_bytes(ranking.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "frozen digest"):
                    inspection.score()


if __name__ == "__main__":
    unittest.main()
