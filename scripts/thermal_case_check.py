"""Verify the spatial split, frame-level scores, and held-label isolation."""
import argparse
import io
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from thermal_case import CASE, LABEL, POSITION, ROOT, XML, digest, rank, read_table, save_json, source_file


def verify(cache, results):
    source = source_file("workbook", cache)
    table = read_table(source, POSITION + [LABEL])
    predictions = pd.read_csv(results / "rankings.csv", index_col="Frame")
    split = json.loads((results / "split.json").read_text())
    metrics = json.loads((results / "score.json").read_text())
    held = set(predictions.index)
    lo, hi = split["test_y_bounds_mm"]
    y = table["Y (mm)"]
    if set(table.index[(y >= lo) & (y <= hi)]) != held:
        raise ValueError("Held frame IDs differ from source coordinates")
    all_yz = table[POSITION].to_numpy()
    is_train = (y < lo - 1.0) | (y > hi + 1.0)
    is_test = table.index.isin(held)
    differences = all_yz[is_train, None, :] - all_yz[None, is_test, :]
    distance = float(np.sqrt((differences**2).sum(axis=2).min()))
    if not np.isclose(distance, split["closest_train_test_centers_mm"]):
        raise ValueError("Nearest held/training distance differs from reported distance")
    for budget in metrics["budgets"]:
        for method, expected in budget["methods"].items():
            ids = predictions.nsmallest(budget["reviewed"], method + "_rank").index
            if int(table.loc[ids, LABEL].sum()) != expected["positive_frames_found"]:
                raise ValueError(f"Source totals disagree for {method}")
    # Flip every held reference label in a new workbook. The ranking routine
    # must produce the exact original bytes using this intentionally altered input.
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        modified = scratch / "flipped.xlsx"
        with ZipFile(source) as original, ZipFile(modified, "w", ZIP_DEFLATED) as altered:
            for name in original.namelist():
                blob = original.read(name)
                if name == "xl/worksheets/sheet1.xml":
                    sheet = ET.parse(io.BytesIO(blob))
                    for row in list(sheet.getroot().find(f"{XML}sheetData"))[1:]:
                        frame_id = int(row.findtext(f"{XML}c/{XML}v"))
                        if frame_id in held:
                            cell = row.find(f"{XML}c[@r='K{row.get('r')}']/{XML}v")
                            cell.text = str(1 - int(float(cell.text)))
                    blob = ET.tostring(sheet.getroot(), encoding="utf-8")
                altered.writestr(name, blob)
        rank(modified, scratch)
        changed = digest(scratch / "rankings.csv")
    expected_hash = digest(results / "rankings.csv")
    if changed != expected_hash:
        raise ValueError("Perturbing held labels changed one or more previously saved predictions")
    unique, counts = np.unique(table[LABEL].to_numpy(int), return_counts=True)
    save_json(results / "verification.json", {
        "source_class_counts": dict(zip(map(str, unique), map(int, counts))),
        "all_six_budget_and_model_hit_counts_verified": True,
        "nearest_train_test_distance_mm_by_pairwise_check": distance,
        "held_labels_flipped": len(held), "rankings_sha256_after_held_labels_flipped": changed,
        "unchanged_rankings": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "local-data/thermal-porosity")
    parser.add_argument("--results", type=Path, default=CASE)
    args = parser.parse_args()
    verify(args.cache, args.results)
