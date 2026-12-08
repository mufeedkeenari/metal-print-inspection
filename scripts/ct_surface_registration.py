"""Align native TIFF stacks rigidly to non-target external flat-face datums."""
import json

import numpy as np
from scipy import ndimage as ndi

from ct_registration import ROOT, VOXEL_MM, read_volume


def surface_crossings(profiles):
    """Subvoxel local ISO50 crossing, with every line running from air into metal."""
    filtered = ndi.gaussian_filter1d(profiles.astype(np.float32), 1, axis=1)
    # Exclude two terminal voxels to avoid selecting a one-sided derivative.
    gradient = np.diff(filtered, axis=1)
    middle = np.argmax(gradient[:, 2:-2], axis=1) + 2
    row = np.arange(len(middle))
    ai = np.clip(middle[:, None] - np.arange(3, 8), 0, filtered.shape[1] - 1)
    mi = np.clip(middle[:, None] + np.arange(4, 9), 0, filtered.shape[1] - 1)
    air = np.median(filtered[row[:, None], ai], axis=1)
    metal = np.median(filtered[row[:, None], mi], axis=1)
    level = (air + metal) / 2
    candidates = (filtered[:, :-1] <= level[:, None]) & (filtered[:, 1:] > level[:, None])
    idx = np.arange(filtered.shape[1]-1)
    nearest = np.argmin(np.where(candidates, np.abs(idx - middle[:, None]), 1e6), axis=1)
    rise = np.maximum(1, filtered[row, nearest + 1] - filtered[row, nearest])
    coordinate = nearest + (level - filtered[row, nearest]) / rise
    valid = (metal - air > 1200) & candidates.any(axis=1) & (np.abs(nearest-middle) <= 3)
    return coordinate, valid


def flat_datum(volume, face):
    # The x-end stripe lies next to the low-y side, clear of the cylindrical
    # opening and the sloping roof. Both y sides and the top use the central
    # solid spine (3.5 to 5.5 mm x). None uses the target roof or the EDM cut.
    if face in ("x0", "x9"):
        u, v = np.meshgrid(np.arange(90, 327, 4), np.arange(390, 410, 2), indexing="ij")
        lines = volume[u.ravel(), v.ravel(), :]
    elif face in ("y0", "y5"):
        u, v = np.meshgrid(np.arange(90, 327, 4), np.arange(303, 465, 4), indexing="ij")
        lines = volume[u.ravel(), :, v.ravel()]
    else:
        u, v = np.meshgrid(np.arange(67, 368, 5), np.arange(303, 465, 4), indexing="ij")
        lines = volume[:, u.ravel(), v.ravel()].T
    flip = face in ("x9", "y0", "z5")
    profiles = lines[:, ::-1] if flip else lines
    coord, mask = surface_crossings(profiles[:, :65])
    if flip:
        coord = lines.shape[1] - 1 - coord
    # Alternate 32-voxel-wide strips across the face. Use one set to fit and
    # the other to check spatial repeatability.
    held = ((u.ravel() // 32) % 2) == 1
    return coord[mask & ~held], coord[mask & held], int((~mask).sum())


def calibrate(part, volume):
    s = 1 / VOXEL_MM
    measurements = {f: flat_datum(volume, f) for f in ["x0", "x9", "y0", "y5", "z5"]}
    if any(len(a) < 100 or len(b) < 100 for a, b, _ in measurements.values()):
        raise RuntimeError(f"Too few flat-face crossings for part {part}.")
    medians = {f: float(np.median(pair[0])) for f, pair in measurements.items()}
    c0 = (medians["x0"] + medians["x9"] - 9 * s) / 2
    r0 = (medians["y0"] + medians["y5"] + 5 * s) / 2
    z0 = medians["z5"] - 5 * s
    expected = {"x0": c0, "x9": c0+9*s, "y0":r0, "y5":r0-5*s, "z5":z0+5*s}
    qc = {}
    for f, (training, held, invalid) in measurements.items():
        residual = (held - expected[f]) * VOXEL_MM * 1000
        qc[f] = {
            "calibration_points":len(training), "independent_points":len(held), "rejected_crossings": invalid,
            "fitted_face_median_index":medians[f],
            "held_median_minus_fitted_face_um": float((np.median(held)-medians[f])*VOXEL_MM*1000),
            "held_median_minus_nominal_plane_um_index_direction":float(np.median(residual)),
            "held_abs_residual_to_nominal_plane_p95_um":float(np.percentile(np.abs(residual),95)),
        }
    return {
        "surface_parameters_col0_row0_slice0_sx_sy_sz": [c0,r0,z0,s,s,s],
        "axis_convention":"column = c0+sx*x; row = r0-sy*y; slice = z0+sz*z; indices zero-based",
        "voxel_pitch_mm":VOXEL_MM,
        "x_face_spacing_mm": (medians["x9"]-medians["x0"])*VOXEL_MM,
        "y_face_spacing_mm": (medians["y0"]-medians["y5"])*VOXEL_MM,
        "max_held_face_median_shift_um":max(abs(v["held_median_minus_fitted_face_um"]) for v in qc.values()),
        "max_held_surface_p95_abs_residual_um":max(v["held_abs_residual_to_nominal_plane_p95_um"] for v in qc.values()),
        "face_datums": qc,
    }


if __name__ == "__main__":
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    qc = {}
    for p in range(1,5):
        v, _ = read_volume(p)
        qc[str(p)] = calibrate(p, v)
        print(f"Native physical registration part {p}: {qc[str(p)]}", flush=True)
        del v
    (output / "surface_registration.json").write_text(json.dumps(qc, indent=2) + "\n")
