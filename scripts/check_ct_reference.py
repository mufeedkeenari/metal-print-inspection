"""Positive/negative controls for the 3D CT-connected-component and enclosure screen."""
import json
import numpy as np

from ct_reference import extract_candidates
from ct_registration import ROOT


if __name__ == "__main__":
    rng = np.random.default_rng(4928)
    z, y, x = np.ogrid[:112, :112, :112]
    solid = (z >= 10) & (z < 103) & (y >= 10) & (y < 103) & (x >= 10) & (x < 103)
    enclosed = (z-48)**2 + (y-45)**2 + (x-45)**2 <= 5**2
    small = (z-78)**2 + (y-40)**2 + (x-40)**2 <= 1.5**2
    pocket = (z-48)**2 + (y-78)**2 + (x-72)**2 <= 5**2
    throat = (z-48)**2 + (x-72)**2 <= 1.7**2
    exterior_connected = pocket | (throat & (y >= 78))
    material = solid & ~enclosed & ~small & ~exterior_connected
    volume = (26000 + material*9500 + rng.normal(0,250,material.shape)).astype(np.uint16)
    rows, reject, stats = extract_candidates(0, volume, [0,0,0,1,1,1])
    assert len(rows) == 1, rows
    center = np.array([rows[0][i] for i in ["z_index","row_index","col_index"]])
    assert np.max(np.abs(center - [48,45,45])) < 1, center
    assert reject and any(r["enclosure_detail"].startswith("open_at_window") for r in reject), reject
    output = {"known_injected_interior_spheres_over_size_floor": 1,
              "detected_interior_spheres": len(rows), "undersize_sphere_accepted": False,
              "known_exterior_connected_pocket_rejected": True, "center_index_error_voxels": (center-[48,45,45]).tolist(),
              "scope":"Algorithm implementation check on a synthetic volume; not a scanner detection-limit measurement."}
    path = ROOT / "outputs/ct_synthetic_control.json"
    path.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))
