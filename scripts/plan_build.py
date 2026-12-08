"""Freeze an inspection order for equal-cost regions of a new build."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


KEY = ["build_id", "region_id"]
MODEL = dict(loss="squared_error", max_iter=80, learning_rate=0.05, max_leaf_nodes=7,
             min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=1709)
OUTCOME = re.compile(r"(?:^|[^a-z0-9])(?:label|outcome|severity|target|ct|xct|ground.?truth|post.?build|post.?print|ex.?situ)(?:$|[^a-z0-9])")
NIST_BASE = ["x_mm", "y_mm", "z_mm", "normal_y", "normal_z", "surface_code"]
NIST_ADDED = ["mp_area_mm2_mean", "power_w_mean"]


def schema(baseline, sensors, target):
    features = [*baseline, *sensors]
    names = [*KEY, target, *features]
    if any(not key or key != key.strip() for key in names):
        raise ValueError("Column names must be nonempty and free of outer whitespace")
    if not baseline or not sensors or len(set(k.casefold() for k in names)) != len(names):
        raise ValueError("Provide distinct IDs, target, baseline fields and added sensor fields")
    for name in features:
        words = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
        if OUTCOME.search(words):
            raise ValueError(f"Outcome or post-build field cannot be a predictor: {name}")
    return features


def read_regions(path, fields, *, strict, target=None):
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, [])
    if not header or any(not col or col != col.strip() for col in header):
        raise ValueError(f"{path.name}: missing header or noncanonical column name")
    if len(header) != len(set(col.casefold() for col in header)):
        raise ValueError(f"{path.name}: duplicate column names")
    expected = [*KEY, *fields] + ([target] if target else [])
    missing = set(expected) - set(header)
    extra = set(header) - set(expected)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if strict and extra:
        raise ValueError(f"{path.name}: unseen CSV contains unapproved columns {sorted(extra)}")
    indices = [header.index(field) for field in expected]
    records = []
    for line, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"{path.name}, row {line}: expected {len(header)} cells")
        records.append([row[i].strip() for i in indices])
    if not records:
        raise ValueError(f"{path.name}: no regions")
    result = pd.DataFrame(records, columns=expected)
    if result[KEY].eq("").any().any() or result.duplicated(KEY).any():
        raise ValueError(f"{path.name}: blank or duplicate build/region key")
    for column in expected[len(KEY):]:
        values = result[column].replace({"": np.nan})
        try:
            numbers = pd.to_numeric(values, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: nonnumeric value in {column}; use empty cells for missing values") from exc
        if np.isinf(numbers).any():
            raise ValueError(f"{path.name}: infinite value in {column}")
        if column == target and numbers.isna().any():
            raise ValueError(f"{path.name}: missing training target")
        result[column] = numbers
    return result.sort_values(KEY, ignore_index=True), hashlib.sha256(raw).hexdigest()


def budget_count(total, fraction, count):
    if (fraction is None) == (count is None):
        raise ValueError("Specify exactly one of --budget or --count")
    if fraction is not None:
        try:
            value = Decimal(str(fraction))
        except InvalidOperation as exc:
            raise ValueError("--budget must be a fraction in (0, 1]") from exc
        if not value.is_finite() or not 0 < value <= 1:
            raise ValueError("--budget must be a fraction in (0, 1]")
        count = int(value * total)
    if not isinstance(count, int) or not 1 <= count <= total:
        raise ValueError(f"Review budget must select at least 1 and at most {total} regions")
    return count


def plan(train_csv, unseen_csv, baseline, sensors, target, output, *, fraction=None, count=None):
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    fields = schema(baseline, sensors, target)
    train, train_hash = read_regions(train_csv, fields, strict=False, target=target)
    unseen, unseen_hash = read_regions(unseen_csv, fields, strict=True)
    if unseen.build_id.nunique() != 1:
        raise ValueError("Unseen CSV must describe exactly one build")
    if unseen.build_id.iat[0] in set(train.build_id):
        raise ValueError("Training and unseen build IDs overlap")
    k = budget_count(len(unseen), fraction, count)
    if train[target].nunique() < 2:
        raise ValueError("Training target has no variation")
    for column in fields:
        if train[column].isna().all():
            raise ValueError(f"No training measurements for {column}")
        if train[column].equals(train[target]):
            raise ValueError(f"Training predictor exactly duplicates the target: {column}")
    order = unseen[KEY].copy()
    for method, columns in [("baseline", baseline), ("sensor", fields)]:
        estimator = HistGradientBoostingRegressor(**MODEL)
        with threadpool_limits(limits=1):
            estimator.fit(train[columns], train[target])
            scores = estimator.predict(unseen[columns])
        if not np.isfinite(scores).all():
            raise ValueError(f"{method} produced nonfinite estimates")
        # Rows are already sorted lexicographically by region ID. A stable
        # descending score sort retains that order for equal predictions.
        permutation = np.argsort(-scores, kind="stable")
        order[method + "_rank"] = np.argsort(permutation) + 1
        order[method + "_score"] = scores
        order[method + "_selected"] = order[method + "_rank"] <= k
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "plan"
        staged.mkdir()
        review_file = staged / "review_order.csv"
        order.sort_values("sensor_rank").to_csv(review_file, index=False, lineterminator="\n")
        manifest = {
            "training_sha256": train_hash, "unseen_sha256": unseen_hash,
            "training_builds": sorted(train.build_id.unique().tolist()),
            "unseen_build": unseen.build_id.iat[0], "training_regions": len(train),
            "available_regions": len(unseen), "selected_regions_per_method": k,
            "requested_fraction": str(fraction) if fraction is not None else None,
            "requested_count": count, "target": target, "baseline_features": baseline,
            "additional_sensor_features": sensors, "unseen_missing_values": unseen[fields].isna().sum().to_dict(),
            "distinct_estimated_scores": {method: int(order[method + "_score"].nunique())
                                          for method in ["baseline", "sensor"]},
            "sort": "descending severity estimate; tied scores sorted by region ID as text",
            "feature_requirement": "available at inspection planning time",
            "model": MODEL, "scikit_learn_version": sklearn.__version__,
            "review_order_sha256": hashlib.sha256(review_file.read_bytes()).hexdigest(),
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return manifest


def example_tables(output):
    """Build demonstration inputs from measured NIST training parts and part-4 sensors."""
    from surface import OUT, patch_inputs

    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    tables = []
    for part in (1, 2, 3, 4):
        regions = patch_inputs(part, NIST_ADDED)
        regions = regions.rename(columns={"patch": "region_id"}).assign(build_id=f"NIST-part-{part}")
        if part < 4:
            observed = pd.read_csv(OUT / f"measurements_part{part}.csv", usecols=["patch", "offset_50_mm"])
            regions = regions.merge(observed.rename(columns={"patch": "region_id"}), on="region_id", validate="one_to_one")
            regions = regions.dropna(subset=["offset_50_mm"])
        tables.append(regions[[*KEY, *NIST_BASE, *NIST_ADDED] + (["offset_50_mm"] if part < 4 else [])])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "example"
        staged.mkdir()
        pd.concat(tables[:3]).to_csv(staged / "train.csv", index=False, lineterminator="\n")
        tables[3].to_csv(staged / "unseen.csv", index=False, lineterminator="\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("example-tables", help="write small CSVs from the included NIST surface case")
    demo.add_argument("--out", required=True, type=Path)
    apply = commands.add_parser("rank", help="train matched regressors and write a frozen regional order")
    apply.add_argument("--train", required=True, type=Path)
    apply.add_argument("--unseen", required=True, type=Path)
    apply.add_argument("--baseline", required=True, nargs="+")
    apply.add_argument("--sensors", required=True, nargs="+")
    apply.add_argument("--target", required=True)
    cost = apply.add_mutually_exclusive_group(required=True)
    cost.add_argument("--budget", help="fraction of unseen regions in (0, 1], rounded down")
    cost.add_argument("--count", type=int, help="exact number of unseen regions to review")
    apply.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        if args.command == "example-tables":
            example_tables(args.out)
            print(f"Example inputs written to {args.out}")
        else:
            manifest = plan(args.train, args.unseen, args.baseline, args.sensors, args.target,
                            args.out, fraction=args.budget, count=args.count)
            print(f"Review {manifest['selected_regions_per_method']} of {manifest['available_regions']} "
                  f"regions. Frozen orders in {args.out / 'review_order.csv'}")
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
