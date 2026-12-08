"""Fit raw CT index coordinates against NIST's independently registered XCT readings."""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[1]
VOXEL_MM = 0.01195
ORIGINS = {1: (-6, 11), 2: (-2, 2), 3: (2, -7), 4: (6, -16)}


def read_volume(part):
    filename = ROOT / "data/raw/ct" / f"OverhangPartX4_Part{part}_Cropped.zip"
    with zipfile.ZipFile(filename) as archive:
        members = {}
        for name in archive.namelist():
            match = re.search(r"(\d{4})\.tif$", name, re.IGNORECASE)
            if match:
                index = int(match[1])
                if index in members:
                    raise ValueError(f"Repeated slice {index} in {filename}.")
                members[index] = name
        order = sorted(members)
        if len(order) != 440 or order != list(range(order[0], order[0] + 440)):
            raise ValueError(f"Missing CT slices in {filename}.")
        volume = np.empty((440, 440, 774), dtype=np.uint16)
        for i, index in enumerate(order):
            with Image.open(io.BytesIO(archive.read(members[index]))) as image:
                frame = np.asarray(image)
                if frame.shape != volume.shape[1:] or frame.dtype.kind != "u" or frame.itemsize != 2:
                    raise ValueError(f"Unexpected TIFF dimensions/depth in {members[index]}.")
                volume[i] = frame
    return volume, order[0]


def samples(part, layers):
    """Columns 3, 4 and 38 (one-based) contain the commanded x,y and the raw registered XCT."""
    name = "part1.zip" if part == 1 else f"part0{part}.zip"
    selected = []
    x0, y0 = ORIGINS[part]
    with zipfile.ZipFile(ROOT / "local-data/process" / name) as archive:
        for layer in layers:
            member = next(n for n in archive.namelist() if n.endswith(f"/L{layer:04d}.csv"))
            a = np.loadtxt(io.BytesIO(archive.read(member)), delimiter=",", usecols=[2, 3, 37,39])
            a = a[np.isfinite(a).all(axis=1)]
            a[:, 0] -= x0
            a[:, 1] -= y0
            # Uniformly cover the available scan triggers, including edges.
            a = a[::4]
            selected.append(np.column_stack([a[:, :2], np.full(len(a), (layer - 0.5) * 0.02), a[:, 2:]]))
    return np.concatenate(selected)


def ct_coords(params, xyz):
    col0, row0, slice0, sx, sy, sz = params
    return np.array([slice0 + sz * xyz[:, 2], row0 - sy * xyz[:, 1], col0 + sx * xyz[:, 0]])


def fit_registration(part, volume):
    train = samples(part, [47, 75, 111, 155, 193, 225])
    validation = samples(part, [63, 98, 137, 179, 214])

    def sample_intensities(params, table):
        return ndi.map_coordinates(volume, ct_coords(params, table), order=1, output=np.float32) / 65535.0

    def rescale(raw, target):
        a, b = raw - raw.mean(), target - target.mean()
        gain = (a @ b) / (a @ a)
        return gain, target.mean() - gain * raw.mean()

    def loss(params):
        raw = sample_intensities(params, train)
        gain, offset = rescale(raw, train[:, 3])
        return np.mean((gain * raw + offset - train[:, 3]) ** 2)

    scale = 1 / VOXEL_MM
    initial = np.array([10., 428., -8., scale, scale, scale])
    # Find a suitable initial z alignment before refining all six parameters.
    best = min(range(-24, 19, 2), key=lambda s: loss([10, 428, s, scale, scale, scale]))
    initial[2] = best
    bounds = [(0, 25), (414, 439), (-45, 30), (80, 87), (80, 87), (76, 88)]
    result = minimize(loss, initial, method="Powell", bounds=bounds, options={"maxiter": 35, "xtol": 0.002})
    # Whole-layer geometry can give shallow local optima along z. With the
    # lateral transform fitted, find the measured best slice on each training
    # layer, then refit around their common slope.
    provisional = result.x
    heights = np.unique(train[:, 2])
    peaks = []
    for height in heights:
        layer = train[train[:, 2] == height]
        expected = provisional[2] + provisional[5] * height
        def layer_error(z):
            trial = np.array(provisional)
            trial[2] = z - trial[5] * height
            raw = sample_intensities(trial, layer)
            gain, offset = rescale(raw, layer[:, 3])
            return np.mean((gain * raw + offset - layer[:, 3]) ** 2)
        peaks.append(min(np.arange(expected-18, expected+18, 0.5), key=layer_error))
    sz, z0 = np.polyfit(heights, peaks, 1)
    aligned = np.array(provisional)
    aligned[2], aligned[5] = z0, sz
    simplex = np.vstack([aligned, aligned + np.diag([0.7, 0.7, 0.7, 0.15, 0.15, 0.15])])
    fine = minimize(loss, aligned, method="Nelder-Mead", bounds=bounds,
                    options={"initial_simplex": simplex, "maxiter": 800, "xatol": 0.0005, "fatol": 1e-10})
    params = min((provisional, fine.x), key=loss)
    gain, offset = rescale(sample_intensities(params, train), train[:, 3])
    pred = gain * sample_intensities(params, validation) + offset
    residual = pred - validation[:, 3]
    # A wrong y reflection is particularly revealing on the asymmetric overhang.
    wrong = validation.copy()
    wrong[:, 1] = 5 - wrong[:, 1]
    # Perimeter and bore shape can yield a deceptively high correlation with
    # other nominally identical parts. Check fine-scale intensity variation on
    # the interior spine where no designed edges are present.
    spine = ((validation[:, 0] > 3.3) & (validation[:, 0] < 5.7) &
             (validation[:, 1] > 0.3) & (validation[:, 1] < 4.7))
    spine_table = validation[spine]
    coords = ct_coords(params, spine_table)
    raw = ndi.map_coordinates(volume, coords, order=1, output=np.float32)
    neighbor_mean = np.zeros_like(raw)
    for axis in range(3):
        for sign in (-1, 1):
            shift = np.zeros((3, 1))
            shift[axis] = 1.5 * sign
            neighbor_mean += ndi.map_coordinates(volume, coords+shift, order=1, output=np.float32) / 6
    texture_r = float(np.corrcoef(raw-neighbor_mean, spine_table[:, 3]-spine_table[:, 4])[0, 1])
    fit_qc = {
        "parameters_col0_row0_slice0_sx_sy_sz": params.tolist(),
        "units": "index intercepts and voxels per local millimeter, y axis decreases with row",
        "fit_layers": [47, 75, 111, 155, 193, 225],
        "independent_check_layers": [63, 98, 137, 179, 214],
        "validation_count": len(validation),
        "validation_pearson_r": float(np.corrcoef(pred, validation[:, 3])[0, 1]),
        "validation_rmse_full_scale": float(np.mean(residual ** 2) ** .5),
        "reflected_y_rmse": float(np.mean((gain * sample_intensities(params, wrong) + offset - wrong[:, 3]) ** 2) ** .5),
        "raw_DN_to_registered_intensity_gain": float(gain / 65535.0),
        "raw_DN_to_registered_intensity_offset": float(offset),
        "held_interior_spine_texture_r": texture_r,
        "interpretation": "Diagnostic only. All physical coordinates use independent external flat-face datums.",
    }
    return params, fit_qc
