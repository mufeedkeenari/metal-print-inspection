"""Rank and independently score a withheld stripe of a measured Ti–6Al–4V wall."""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "results/thermal"
FILES = json.loads((CASE / "sources.json").read_text(encoding="utf-8"))["files"]
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
FIELDS = {
    "A": "Frame", "C": "Y (mm)", "D": "Z (mm)", "E": "Layer",
    "F": "MP Area", "G": "MP Eccentricity", "H": "Tmax", "I": "Row",
    "J": "Column", "K": "Porosity Label",
}
POSITION = ["Y (mm)", "Z (mm)"]
THERMAL = ["MP Area", "MP Eccentricity", "Tmax", "Row", "Column"]
LABEL = "Porosity Label"
METHODS = ["location", "location_thermal"]
SEED = 417


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(key, cache):
    spec = FILES[key]
    path = cache / spec["name"]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as target:
            temporary = Path(target.name)
        try:
            with urlopen(spec["url"], timeout=120) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            if digest(temporary) != spec["sha256"]:
                raise ValueError(f"Download checksum mismatch for {path.name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
        raise ValueError(f"Invalid source file: {path}")
    return path


def read_table(path, columns, allowed_ids=None):
    """Read numeric cells from the fixed released OOXML schema, by allowlist."""
    with ZipFile(path) as archive:
        strings = ["".join(item.itertext()) for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = sheet.find(f"{XML}sheetData")
    letters = {key: name for key, name in FIELDS.items() if name in columns}
    headers = {cell.get("r")[:-1]: strings[int(cell.findtext(f"{XML}v"))] for cell in rows[0]}
    if any(headers[key] != name for key, name in letters.items()):
        raise ValueError("Unexpected source column headings")
    records = []
    for row in rows[1:]:
        cells = {re.match("[A-Z]+", cell.get("r"))[0]: cell for cell in row}
        frame_id = int(cells["A"].findtext(f"{XML}v"))
        if allowed_ids is not None and frame_id not in allowed_ids:
            continue
        record = {"Frame": frame_id}
        for key, name in letters.items():
            raw = cells.get(key)
            value = None if raw is None else raw.findtext(f"{XML}v")
            record[name] = np.nan if value is None else float(value)
        records.append(record)
    result = pd.DataFrame(records).set_index("Frame").sort_index()
    if not result.index.is_unique:
        raise ValueError("Duplicate source frame ID")
    if allowed_ids is not None and set(result.index) != set(allowed_ids):
        raise ValueError("Requested frame IDs not found in source")
    return result


def partitions(frame):
    y = frame["Y (mm)"]
    lo, hi = y.min() + (y.max() - y.min()) * np.array([0.375, 0.625])
    test = (y >= lo) & (y <= hi)
    train = (y < lo - 1.0) | (y > hi + 1.0)
    return train, test, float(lo), float(hi)


def rank(path, output):
    frame = read_table(path, POSITION + ["Layer"] + THERMAL)
    train, test, lo, hi = partitions(frame)
    labels = read_table(path, [LABEL], set(frame.index[train]))[LABEL]
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Training labels must contain both classes")
    df = frame.loc[test, POSITION + ["Layer"]].copy()
    worst_distance = cKDTree(frame.loc[train, POSITION]).query(df[POSITION])[0].min()
    if worst_distance <= 1.0 or frame[POSITION].isna().any().any():
        raise ValueError("Invalid geometry or overlapping registration neighborhoods")
    tiebreak = np.random.default_rng(SEED).permutation(len(df))
    for method, fields in zip(METHODS, [POSITION, POSITION + THERMAL]):
        clf = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=30,
            l2_regularization=1, early_stopping=False, random_state=SEED,
        )
        with threadpool_limits(limits=1):
            clf.fit(frame.loc[train, fields], labels)
            scores = clf.predict_proba(frame.loc[test, fields])[:, 1]
        df[method + "_score"] = scores
        order = np.lexsort((tiebreak, -scores))
        df[method + "_rank"] = np.argsort(order) + 1
    df.to_csv(output / "rankings.csv", lineterminator="\n")
    save_json(output / "split.json", {
        "test_y_bounds_mm": [lo, hi], "buffer_mm": 1.0,
        "closest_train_test_centers_mm": float(worst_distance),
        "source_frames": len(frame), "source_layers": int(frame["Layer"].nunique()),
        "training_frames": int(train.sum()), "training_positive": int(labels.sum()),
        "buffer_frames": int((~(train | test)).sum()), "held_frames": int(test.sum()),
        "held_layers": int(df["Layer"].nunique()), "missing_predictor_values": int(frame.isna().sum().sum()),
        "ranking_sha256": digest(output / "rankings.csv"),
    })


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score(path, output):
    rankings = output / "rankings.csv"
    split = json.loads((output / "split.json").read_text())
    if digest(rankings) != split["ranking_sha256"]:
        raise ValueError("Rankings changed after prediction")
    df = pd.read_csv(rankings, index_col="Frame")
    geometry = read_table(path, POSITION)
    _, test, _, _ = partitions(geometry)
    if not df.index.equals(geometry.index[test]):
        raise ValueError("Ranking IDs differ from the declared holdout")
    for method in METHODS:
        if sorted(df[method + "_rank"]) != list(range(1, len(df) + 1)):
            raise ValueError(f"Incomplete {method} rankings")
    df[LABEL] = read_table(path, [LABEL], set(df.index))[LABEL]
    if df[LABEL].isna().any() or not set(df[LABEL].unique()) <= {0, 1}:
        raise ValueError("Unlabeled or invalid source frame in holdout")
    total = int(df[LABEL].sum())
    primary_limit = len(df) // 10
    positive = df[df[LABEL] == 1]
    extra = positive[(positive.location_thermal_rank <= primary_limit) & (positive.location_rank > primary_limit)]
    budgets = []
    for percent in [5, 10, 20]:
        n = len(df) * percent // 100
        results = {}
        for method in METHODS:
            hits = int(df.loc[df[method + "_rank"] <= n, LABEL].sum())
            results[method] = {
                "positive_frames_found": hits, "positive_frames_missed": total - hits,
                "recall": hits / total if total else None, "yield": hits / n if n else None,
            }
        budgets.append({
            "budget_percent": percent, "reviewed": n, "uniform_expected_found": total*n/len(df),
            "uniform_expected_recall": n/len(df) if total else None, "methods": results,
        })
    save_json(output / "score.json", {
        "unit": "XCT-labeled thermal frame",
        "held_total": len(df), "held_positive": total, "held_negative": len(df)-total,
        "held_positive_by_layer": {str(int(layer)): int(count) for layer, count in
                                  df[df[LABEL] == 1].groupby("Layer").size().items()},
        "held_first_three_layers_found_by_location_at_10pct": int(
            ((positive.Layer <= 3) & (positive.location_rank <= primary_limit)).sum()),
        "thermal_only_frame_ids_at_10pct": list(map(int, extra.index)),
        "thermal_only_layers_at_10pct": sorted(set(map(int, extra.Layer))),
        "ranking_sha256": digest(rankings), "budgets": budgets,
    })
    return df


def illustrate(cache, path, df, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    frame = read_table(path, POSITION + ["Tmax"])
    train, test, _, _ = partitions(frame)
    n = len(df) // 10
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    ax.scatter(*frame.loc[train, POSITION].to_numpy().T, s=4, c="#bfcad0", linewidths=0)
    ax.scatter(*frame.loc[test, POSITION].to_numpy().T, s=6, c="#9ca199", linewidths=0)
    selected = df[df.location_thermal_rank <= n]
    ax.scatter(*selected[POSITION].to_numpy().T, s=17, c="#167c80", linewidths=0)
    pos = df[df[LABEL] == 1]
    ax.scatter(*pos[POSITION].to_numpy().T, s=46, facecolors="none", edgecolors="#b84222", linewidths=1)
    ax.set(xlabel="Distance along wall, Y (mm)", ylabel="Build height, Z (mm)", title="Spatial holdout across all layers")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, color=color, label=label)
               for color, label in [("#bfcad0", "Training"), ("#9ca199", "Held frames"), ("#167c80", "Selected 10%")]]
    handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="#b84222", label="XCT positive"))
    ax.legend(handles=handles, ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5,-.2), frameon=False)
    with ZipFile(source_file("pyrometer", cache)) as archive:
        ids = {int(name.rsplit("_", 1)[1]) for name in archive.namelist()}
        if ids != set(frame.index):
            raise ValueError("Raw thermal frame IDs do not match workbook")
        extra = df[(df[LABEL] == 1) & (df.location_thermal_rank <= n) & (df.location_rank > n)]
        example = int(extra.index.min()) if len(extra) else int(df.index[len(df)//2])
        samples = sorted({int(frame.index[0]), int(frame.index[len(frame)//2]), int(frame.index[-1]),
                          example, *map(int, extra.index)})
        checks = []
        for index in samples:
            with archive.open(f"cropped_thinwall_CSV_pyrometer/Frame_{index}") as source:
                temperatures = pd.read_csv(source, index_col=0).to_numpy()
            maximum = float(np.max(temperatures))
            recorded = float(frame.at[index, "Tmax"])
            if maximum != recorded:
                raise ValueError(f"Raw peak temperature disagrees with workbook for frame {index}")
            checks.append({"frame": index, "raw_peak": maximum, "table_peak": recorded, "shape": list(temperatures.shape)})
            if index == example:
                view = heat.imshow(np.ma.masked_less(temperatures, 1000), cmap="inferno", origin="upper")
                heat.set(title=f"Pyrometer frame {index}", xlabel="Column (pixels)", ylabel="Row (pixels)")
                fig.colorbar(view, ax=heat, shrink=.72, label="Temperature (°C)")
        save_json(output / "raw_frame_check.json", {"frame_keys_match": True, "raw_frames": len(ids),
                                                  "figure_frame": example, "peak_checks": checks})
    fig.subplots_adjust(left=.08,right=.96,bottom=.24,top=.88,wspace=.33)
    fig.savefig(output / "thermal_inspection.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rank", "score", "all"], nargs="?", default="all")
    parser.add_argument("--cache", type=Path, default=ROOT / "local-data/thermal-porosity")
    parser.add_argument("--out", type=Path, default=CASE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = source_file("workbook", args.cache)
    if args.stage in {"rank", "all"}:
        rank(path, args.out)
    if args.stage in {"score", "all"}:
        df = score(path, args.out)
        if args.stage == "all":
            illustrate(args.cache, path, df, args.out)


if __name__ == "__main__":
    main()
