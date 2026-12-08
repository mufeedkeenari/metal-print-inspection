"""Check the sign and scale of the CT boundary measurement on controlled profiles."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from surface import RAY, offsets, patches


class SurfaceMeasurementTest(unittest.TestCase):
    def test_known_inward_and_outward_boundaries_and_flat_profile(self):
        displacement = np.array([-.12, .00, .17])
        profiles = 26000 + 10000 / (1 + np.exp((RAY[None, :] - displacement[:, None]) / .012))
        profiles = np.vstack([profiles, np.full(len(RAY), 31000)])
        measured = offsets(profiles, .5)
        np.testing.assert_allclose(measured[:3], displacement, atol=.005)
        self.assertTrue(np.isnan(measured[-1]))

    def test_normal_direction_and_all_patch_centers(self):
        items = list(patches())
        self.assertEqual(len({item["patch"] for item, _, _ in items}), 410)
        for item, centers, normals in items:
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
            self.assertTrue((normals[:, 2] < 0).all())
            if item["surface"] == "wedge":
                np.testing.assert_allclose(centers[:, 1], centers[:, 2])
            else:
                np.testing.assert_allclose(np.linalg.norm(centers[:, 1:] - 2.5, axis=1), 2)
