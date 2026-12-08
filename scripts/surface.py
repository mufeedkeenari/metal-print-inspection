"""Measure printed overhangs against CAD, freeze review orders, then open the held CT."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ct_registration import ct_coords, read_volume
from inspection import BASIC_COMMANDS, ROOT, digest, ranks


OUT = ROOT / "results/surface"
GEO = ["x_mm", "y_mm", "z_mm", "normal_y", "normal_z", "surface_code"]
METHODS = ["prior_parts", "geometry_commands", "geometry_sensors"]
RAY = np.linspace(-0.60, 0.60, 121)
THRESHOLDS = [40, 50, 60]


def points(surface, x, arc):
    if surface == "wedge":
        side = arc / np.sqrt(2)
        normal = np.stack([np.zeros_like(x), np.full_like(x, 2**-0.5),
                           np.full_like(x, -2**-0.5)], axis=-1)
        return np.stack([x, side, side], axis=-1), normal
    angle = arc / 2
    cy, sz = np.cos(angle), np.sin(angle)
    normal = np.stack([np.zeros_like(x), -cy, -sz], axis=-1)
    return np.stack([x, 2.5 + 2 * cy, 2.5 + 2 * sz], axis=-1), normal


def patches():
    # Each patch is 0.25 mm wide by 0.25 mm of surface arc length.
    grid_x, grid_arc = np.meshgrid(np.linspace(-.1, .1, 5), np.linspace(-.1, .1, 5))
    for surface, start_x, arcs in [
        ("wedge", 6.375, np.arange(.625, 6.50, .25)),
        ("bore", .375, np.arange(1.125, 5.20, .25))
    ]:
        for i in range(10):
            x = start_x + .25 * i
            for j, arc in enumerate(arcs):
                centers, normals = points(surface, x + grid_x.ravel(), arc + grid_arc.ravel())
                center, normal = centers[12], normals[12]
                item = dict(patch=f"{surface}-{i:02}-{j:02}", surface=surface, i=i, j=j,
                            x_mm=center[0], y_mm=center[1], z_mm=center[2],
                            normal_y=normal[1], normal_z=normal[2], surface_code=int(surface=="bore"))
                yield item, centers, normals


def patch_inputs(part, fields):
    process = pd.read_csv(ROOT / "results/process/regions.csv.gz")
    data = process[process.part.eq(part)].set_index(["ix", "iy", "iz"])[fields]
    records = []
    for item, centers, normals in patches():
        indices = np.floor((centers - 0.18 * normals) / .25).astype(int)
        signals = data.reindex(pd.MultiIndex.from_arrays(indices.T))
        if signals.dropna(how="all").empty:
            continue
        records.append({**item, **signals.mean().to_dict(), "part": part})
    return pd.DataFrame(records)


def offsets(profiles, fraction):
    # A crossing must be approached through material and persist into air over 3 samples.
    smooth = ndimage.gaussian_filter1d(profiles, sigma=1, axis=1)
    inside = np.median(smooth[:, (RAY >= -.55) & (RAY <= -.40)], axis=1)
    air = np.median(smooth[:, (RAY >= .40) & (RAY <= .55)], axis=1)
    boundary = air + fraction * (inside - air)
    above = smooth > boundary[:, None]
    transitions = above[:, :-3] & ~above[:, 1:-2] & ~above[:, 2:-1] & ~above[:, 3:]
    transitions[:, (RAY[:-3] < -.40) | (RAY[:-3] > .40)] = False
    valid = (inside - air >= 3000) & transitions.any(axis=1)
    j = transitions.argmax(axis=1)
    row = np.arange(len(profiles))
    a, b = smooth[row, j], smooth[row, j+1]
    t = (a - boundary) / np.where(a == b, 1., a - b)
    return np.where(valid, RAY[j] + .01 * t, np.nan)


def measure(part):
    calibration = json.loads((ROOT / "outputs/surface_registration.json").read_text())
    transform = calibration[str(part)]["surface_parameters_col0_row0_slice0_sx_sy_sz"]
    volume, _ = read_volume(part)
    records, images = [], {}
    for item, centers, normals in patches():
        xyz = centers[:, None, :] + RAY[None, :, None] * normals[:, None, :]
        vals = ndimage.map_coordinates(volume, ct_coords(transform, xyz.reshape(-1, 3)),
                                       output=np.float32, order=1, mode="constant", cval=np.nan)
        profiles = vals.reshape(len(centers), -1)
        result = {"part": part, "patch": item["patch"]}
        for threshold in THRESHOLDS:
            distances = offsets(profiles, threshold / 100)
            finite = np.isfinite(distances)
            result[f"valid_{threshold}"] = int(finite.sum())
            result[f"offset_{threshold}_mm"] = np.median(distances[finite]) if finite.sum() >= 20 else np.nan
        if part == 4:
            # Display the actual 5 nearest-neighbor surface profiles at the middle axial coordinate.
            strip = profiles.reshape(5, 5, -1)[:, 2, :]
            images[item["patch"]] = [[int(round(value)) if np.isfinite(value) else None
                                      for value in line] for line in strip[:, ::2]]
        records.append(result)
    pd.DataFrame(records).to_csv(OUT / f"measurements_part{part}.csv", index=False)
    if images:
        (OUT / "ct_profiles.json").write_text(json.dumps(images, separators=(",", ":")))


def freeze():
    fields = json.loads((ROOT / "results/process/features.json").read_text())
    train = pd.concat([patch_inputs(p, fields).merge(pd.read_csv(OUT / f"measurements_part{p}.csv"),
                                    on=["part", "patch"], validate="one_to_one") for p in (1,2,3)])
    train = train.dropna(subset=["offset_50_mm"])
    hold = patch_inputs(4, fields).sort_values("patch", ignore_index=True)
    threshold = max(0.05, float(train.offset_50_mm.quantile(.8)))
    prior = train.groupby("patch").offset_50_mm.mean()
    values = hold.patch.map(prior).fillna(train.offset_50_mm.mean())
    tie = np.random.default_rng(1709).permutation(len(hold))
    hold[METHODS[0]] = ranks(values, tie)
    for method, columns in zip(METHODS[1:], [GEO + BASIC_COMMANDS, GEO + fields]):
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=80, max_leaf_nodes=7,
                    learning_rate=.05, min_samples_leaf=20, l2_regularization=1, early_stopping=False,
                    random_state=1709)
        with threadpool_limits(limits=1):
            model.fit(train[columns], train.offset_50_mm)
            predicted = model.predict(hold[columns])
        hold[method] = ranks(predicted, tie)
    path = OUT / "part4_ranking.csv"
    hold.to_csv(path, index=False)
    record = dict(development_patches=len(train), held_patches=len(hold), excess_threshold_mm=threshold,
                  ranking_sha256=digest(path), protocol_sha256=digest(ROOT / "SURFACE.md"),
                  development_parts=[1,2,3], held_part=4, engine_sha256=digest(Path(__file__)))
    (OUT / "freeze.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


def score():
    frozen = json.loads((OUT / "freeze.json").read_text())
    path = OUT / "part4_ranking.csv"
    if digest(path) != frozen["ranking_sha256"]:
        raise ValueError("Surface ranking differs from the frozen file")
    measure(4)
    hold = pd.read_csv(path).merge(pd.read_csv(OUT / "measurements_part4.csv"),
                                  on=["part", "patch"], how="left", validate="one_to_one")
    records = []
    for boundary in THRESHOLDS:
        y = hold[f"offset_{boundary}_mm"]
        positive = y.ge(frozen["excess_threshold_mm"])
        for budget in [.05, .10, .20]:
            k = int(len(hold) * budget)
            for method in METHODS:
                chosen = hold[method].le(k)
                found = int((chosen & positive).sum())
                records.append(dict(boundary_pct=boundary, budget=budget, method=method,
                                    reviewable=len(hold), reviewed=k, measurable=int(y.notna().sum()),
                                    excess=int(positive.sum()), found=found,
                                    missed=int(positive.sum())-found, unreadable_selected=int((chosen & y.isna()).sum()),
                                    recall=found/positive.sum() if positive.any() else np.nan))
    scores = pd.DataFrame(records)
    scores.to_csv(OUT / "part4_scores.csv", index=False)
    print(scores.query("boundary_pct == 50 and budget == .10").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "freeze", "score"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "development":
        for part in (1, 2, 3):
            measure(part)
    elif args.stage == "freeze":
        freeze()
    else:
        score()
