"""Render a self-contained interactive replay of a frozen part-4 inspection."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
XYZ = ["ix", "iy", "iz"]
METHODS = {
    "edge_and_overhang": "Edge and overhang rule",
    "geometry_model": "Geometry model",
    "geometry_and_commands": "Geometry + commands",
    "geometry_and_sensors": "Geometry + sensors",
}
SIGNALS = [
    ("n_points", "Laser trigger samples", "", 0),
    ("power_w_mean", "Mean measured power", "W", 1),
    ("speed_mm_s_mean", "Mean measured scan speed", "mm/s", 0),
    ("mp_area_mm2_mean", "Mean optical melt-pool area", "mm²", 4),
    ("mp_zero_fraction", "Zero-area melt-pool fraction", "", 3),
    ("exposure_b_dl_mean", "Mean post-scan light level · LED B", "DL", 1),
]
BUDGETS = (5, 10, 20)
CELL_MM = 0.25


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_payload(root):
    results = root / "results"
    rank_file = results / "part4_ranking.csv"
    signal_names = [s[0] for s in SIGNALS]
    process = pd.read_csv(results / "process/regions.csv.gz", usecols=["part", *XYZ, *signal_names])
    held = process.loc[process.part.eq(4)].copy()
    if rank_file.exists():
        rank = pd.read_csv(rank_file)
    else:
        # A failed reference audit can prevent fitting, while the actual print remains explorable.
        design = pd.read_csv(results / "design_geometry.csv", usecols=[*XYZ, "design_inside"])
        inside = design.design_inside.astype(str).str.lower().isin(["true", "1"])
        rank = held.loc[held.n_points.gt(0), XYZ].merge(design.loc[inside, XYZ], on=XYZ,
                                                       validate="one_to_one")
    if rank.empty or rank.duplicated(XYZ).any():
        raise ValueError("Ranking requires unique, nonempty inspection regions")
    limits = np.array([36, 20, 20])
    coords = rank[XYZ].to_numpy()
    if not ((coords == coords.astype(int)) & (coords >= 0) & (coords < limits)).all():
        raise ValueError("Ranking includes coordinates outside the designed part grid")
    n = len(rank)
    available = [k for k in METHODS if k in rank and rank[k].notna().any()]
    for key in available:
        if not np.array_equal(np.sort(rank[key]), np.arange(1, n + 1)):
            raise ValueError(f"Invalid ranks for {key}")
    for key in set(METHODS) - set(available):
        rank[key] = np.nan
    merged = rank[[*XYZ, *METHODS]].merge(held, on=XYZ, validate="one_to_one", how="left", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Ranked region has no matching held-part print-time data")
    cells = []
    for row in merged[[*XYZ, *METHODS, *signal_names]].itertuples(index=False, name=None):
        values = [round(float(v), 6) if math.isfinite(v) else None for v in row[7:]]
        ranks = [int(v) if math.isfinite(v) else None for v in row[3:7]]
        cells.append([*map(int, row[:3]), *ranks, *values])
    payload = {
        "methods": list(METHODS.values()), "signals": [list(s[1:]) for s in SIGNALS],
        "available": [k in available for k in METHODS], "budgets": list(BUDGETS),
        "cells": cells, "candidates": None, "coverage": None, "scores": {},
    }
    freeze_file = results / "freeze.json"
    if freeze_file.is_file():
        freeze = json.loads(freeze_file.read_text(encoding="utf-8"))
        if rank_file.is_file() and freeze["ranking_sha256"] != digest(rank_file):
            raise ValueError("Frozen manifest and replay ranking differ")
        if freeze.get("supervised_status") == "no eligible training candidates":
            payload["model_note"] = (
                "The three development parts contained no eligible CT candidates after review. "
                "Only the fixed edge and overhang rule supplies a ranking."
            )
    frames = results / "process/part4_layers.json"
    if frames.exists():
        layers = json.loads(frames.read_text(encoding="utf-8"))
        if (layers["part"], layers["layers"], layers["rows"], layers["cols"]) != (4, 250, 20, 36):
            raise ValueError("Unexpected print-layer array dimensions")
        if (len(base64.b64decode(layers["bytes_base64"], validate=True)) != 250 * 20 * 36
                or len(layers["layer_mean_mm2"]) != 250 or not np.isfinite(layers["max_mm2"])
                or layers["max_mm2"] <= 0):
            raise ValueError("Incomplete or invalid print-layer data")
        payload["layers"] = layers
    ct_file = root / "outputs/ct_candidates_part4.csv"
    coverage_file = results / "coverage.json"
    if not ct_file.exists() or not coverage_file.exists():
        return payload
    coverage = json.loads(coverage_file.read_text(encoding="utf-8"))
    if rank_file.exists() and coverage.get("ranking_sha256") != digest(rank_file):
        raise ValueError("Replay ranking does not match the scored ranking hash")
    if coverage["reference_sha256"] != digest(ct_file):
        raise ValueError("Replay reference does not match the scored reference hash")
    refs = pd.read_csv(ct_file)
    if "part" in refs and not refs.part.eq(4).all():
        raise ValueError("Reference includes another part")
    if "candidate_id" in refs and refs.candidate_id.duplicated().any():
        raise ValueError("Duplicate candidate identifier")
    centers = refs[["local_x_mm", "local_y_mm", "local_z_mm"]].to_numpy(dtype=float)
    if not np.isfinite(centers).all():
        raise ValueError("Nonfinite reference coordinates")
    indices = {tuple(row): idx for idx, row in enumerate(coords)}
    eligible = []
    hits = np.zeros(n, dtype=int)
    for xyz in centers:
        grid = xyz / CELL_MM
        key = np.floor(grid).astype(int)
        idx = indices.get(tuple(key))
        if idx is not None:
            hits[idx] += 1
            # Keep fractional XY coordinates for the marker inside the correct source cell.
            eligible.append([idx, round(grid[0] - key[0], 4), round(grid[1] - key[1], 4)])
    counts = {
        "part": 4, "eligible_regions": n, "reference_total": len(centers),
        "eligible_candidates": len(eligible), "excluded_candidates": len(centers) - len(eligible),
        "regions_with_candidates": int(np.count_nonzero(hits)),
    }
    if any(coverage[key] != value for key, value in counts.items()):
        raise ValueError("Candidate counts differ from the scored coverage audit")
    payload.update(candidates=eligible, coverage=counts)
    scores_file = results / "part4_scores.csv"
    published = pd.read_csv(scores_file).set_index(["budget", "method"]) if scores_file.is_file() else None
    if eligible and available and published is None:
        raise ValueError("Eligible reference and ranked methods require a scored comparison table")
    for budget in BUDGETS:
        reviewed = n * budget // 100
        scores = []
        for key in METHODS:
            if key not in available:
                scores.append(None)
                continue
            found = int(hits[rank[key].to_numpy() <= reviewed].sum())
            if published is not None:
                score = published.loc[(budget / 100, key)]
                if not (score["reviewed"] == reviewed and score["found"] == found and
                        score["eligible_candidates"] == len(eligible) and score["missed"] == len(eligible) - found):
                    raise ValueError(f"Replay differs from the scored table for {key}/{budget}%")
            scores.append(found)
        payload["scores"][str(budget)] = scores
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="defaults to docs/interior.html")
    args = parser.parse_args()
    payload = json.dumps(make_payload(args.root), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8")
    out = args.output or args.root / "docs/interior.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial")
    temp.write_text(template.replace("{{DATA}}", payload), encoding="utf-8")
    temp.replace(out)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
