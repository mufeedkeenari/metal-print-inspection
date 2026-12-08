"""Fit and freeze a part-4 inspection ranking, then score it against CT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
KEY = ["ix", "iy", "iz"]
WIDTH = 0.25
SEED = 1709
GEOMETRY = ["x_mm", "y_mm", "z_mm", "design_surface_distance_mm",
            "design_downskin_distance_mm"]
METHODS = ["edge_and_overhang", "geometry_model", "geometry_and_commands", "geometry_and_sensors"]
BASIC_COMMANDS = ["cmd_power_w_mean", "cmd_speed_mm_s_mean"]
BUDGETS = [0.05, 0.10, 0.20]
MODEL = dict(loss="poisson", max_iter=80, learning_rate=0.05, max_leaf_nodes=7,
             min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
             random_state=SEED)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(part):
    path = ROOT / "outputs" / f"ct_candidates_part{part}.csv"
    refs = pd.read_csv(path)
    if refs["candidate_id"].duplicated().any() or not refs["part"].eq(part).all():
        raise ValueError(f"Invalid part or duplicate candidate in {path}")
    review = pd.read_csv(ROOT / "outputs/indication_review.csv")
    excluded = review.loc[review.part.eq(part) & review.disposition.eq("exclude"), "candidate_id"]
    if not set(excluded).issubset(refs["candidate_id"]):
        raise ValueError("Audit references a missing indication")
    refs = refs[~refs.candidate_id.isin(excluded)].copy()
    xyz = refs[["local_x_mm", "local_y_mm", "local_z_mm"]].to_numpy(dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Nonfinite candidate center in {path}")
    refs[KEY] = np.floor(xyz / WIDTH).astype(int)
    return refs


def eligible_regions():
    process = pd.read_csv(ROOT / "results/process/regions.csv.gz")
    design = pd.read_csv(ROOT / "results/design_geometry.csv")
    if design.duplicated(KEY).any() or process.duplicated(["part", *KEY]).any():
        raise ValueError("Duplicate spatial region in input")
    spatial = design[[*KEY, "design_inside", *GEOMETRY[-2:]]]
    rows = process.merge(spatial, on=KEY, how="left", validate="many_to_one")
    if rows["design_inside"].isna().any():
        raise ValueError("Missing design geometry for process region")
    rows = rows[rows.design_inside.eq(1) & rows.n_points.gt(0)].copy()
    rows[GEOMETRY[-2:]] = rows[GEOMETRY[-2:]].replace(np.inf, 100.0)
    return rows.sort_values(["part", *KEY], ignore_index=True)


def count_candidates(rows, refs):
    counts = refs.groupby(["part", *KEY]).size().rename("candidates")
    return rows.join(counts, on=["part", *KEY])["candidates"].fillna(0).astype(int)


def ranks(scores, tie_break):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ranking score")
    order = np.lexsort((tie_break, -np.asarray(scores)))
    rank = np.empty(len(scores), dtype=int)
    rank[order] = np.arange(1, len(scores) + 1)
    return rank


def freeze():
    rows = eligible_regions()
    train = rows[rows.part.isin([1, 2, 3])]
    hold = rows[rows.part.eq(4)]
    if set(train.part) != {1, 2, 3} or hold.empty:
        raise ValueError("All four parts must have eligible regions")
    features = json.loads((ROOT / "results/process/features.json").read_text())
    reserved = {"part", *KEY, *GEOMETRY}
    if (not features or len(features) != len(set(features))
            or any(c in reserved or any(s in c.lower() for s in ("ct_", "xct", "pore", "candidate", "label"))
                   for c in features)):
        raise ValueError("Unexpected field in the print-time predictor list")
    if train[features].isna().all().all():
        raise ValueError("All training sensor measurements are missing")
    refs = pd.concat([reference(i) for i in [1, 2, 3]], ignore_index=True)
    counts = count_candidates(train, refs)
    output = hold[["part", *KEY, *GEOMETRY]].copy()
    tie = np.random.default_rng(SEED).permutation(len(hold))
    engineering_score = -np.minimum(hold[GEOMETRY[-2]], hold[GEOMETRY[-1]] / 2)
    output[METHODS[0]] = ranks(engineering_score, tie)
    for method, columns in zip(METHODS[1:], [GEOMETRY, GEOMETRY + BASIC_COMMANDS, GEOMETRY + features]):
        if counts.sum() == 0:
            output[method] = np.nan
            continue
        estimator = HistGradientBoostingRegressor(**MODEL)
        with threadpool_limits(limits=1):
            estimator.fit(train[columns], counts)
            scores = estimator.predict(hold[columns])
        output[method] = ranks(scores, tie)
    path = ROOT / "results/part4_ranking.csv"
    output.to_csv(path, index=False)
    manifest = {
        "ranking_sha256": digest(path), "training_parts": [1, 2, 3], "held_part": 4,
        "development_regions": len(train), "development_candidates_eligible": int(counts.sum()),
        "development_candidates_total": len(refs), "held_regions": len(hold),
        "supervised_status": "fitted" if counts.sum() else "no eligible training candidates",
        "geometry_features": GEOMETRY, "additional_sensor_features": features,
        "model": MODEL, "budget_fractions": BUDGETS,
        "input_sha256": {str(p.relative_to(ROOT)).replace(chr(92), "/"): digest(p) for p in [
            ROOT / "results/process/regions.csv.gz", ROOT / "results/process/features.json",
            ROOT / "results/design_geometry.csv", ROOT / "PILOT.md", ROOT / "outputs/indication_review.csv",
            Path(__file__).resolve(),
            *(ROOT / "outputs" / f"ct_candidates_part{i}.csv" for i in [1, 2, 3])]},
    }
    (ROOT / "results/freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("ranking_sha256", "development_regions",
                     "development_candidates_eligible", "held_regions")}, indent=2))


def score():
    ranking = ROOT / "results/part4_ranking.csv"
    frozen = json.loads((ROOT / "results/freeze.json").read_text())
    if digest(ranking) != frozen["ranking_sha256"]:
        raise ValueError("Ranking differs from frozen digest")
    rows = pd.read_csv(ranking)
    refs = reference(4)
    counts = count_candidates(rows, refs)
    total = int(counts.sum())
    records = []
    for budget in BUDGETS:
        k = int(np.floor(budget * len(rows)))
        if not k:
            raise ValueError("Review budget too small for held part")
        for method in METHODS:
            if rows[method].isna().all():
                continue
            selected = rows[method] <= k
            if selected.sum() != k or rows[method].nunique() != len(rows):
                raise ValueError(f"Invalid ranks for {method}")
            hits = int(counts[selected].sum())
            occupied = int(counts[selected].gt(0).sum())
            records.append(dict(method=method, budget=budget, reviewed=k,
                                eligible_regions=len(rows), eligible_candidates=total,
                                found=hits, missed=total-hits, recall=hits / total if total else np.nan,
                                regions_with_candidate=occupied, region_yield=occupied / k,
                                uniform_expected_recall=k / len(rows)))
    result = pd.DataFrame(records)
    result.to_csv(ROOT / "results/part4_scores.csv", index=False)
    audit = dict(part=4, ranking_sha256=digest(ranking),
                 reference_sha256=digest(ROOT / "outputs/ct_candidates_part4.csv"),
                 reference_total=len(refs), eligible_candidates=total,
                 excluded_candidates=len(refs)-total, eligible_regions=len(rows),
                 regions_with_candidates=int(counts.gt(0).sum()))
    (ROOT / "results/coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(result[["method", "budget", "reviewed", "found", "missed", "recall"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    args = parser.parse_args()
    {"freeze": freeze, "score": score}[args.stage]()
