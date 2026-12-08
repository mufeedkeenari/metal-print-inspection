"""Check fixed review lists under CT shifts and an interior-only review budget."""
import json

import numpy as np
import pandas as pd

from inspection import ROOT, METHODS, WIDTH, count_candidates, digest, reference


def main():
    path = ROOT / "results/part4_ranking.csv"
    record = json.loads((ROOT / "results/coverage.json").read_text())
    if digest(path) != record["ranking_sha256"]:
        raise ValueError("Ranking must match the scored artifact")
    rows = pd.read_csv(path)
    available = [m for m in METHODS if rows[m].notna().all()]
    refs = reference(4)
    limit = len(rows) // 10
    results = []
    for axis in "xyz":
        for shift in [-0.025, 0.025]:
            shifted = refs.copy()
            shifted["i" + axis] = np.floor((refs[f"local_{axis}_mm"] + shift) / WIDTH).astype(int)
            counts = count_candidates(rows, shifted)
            total = int(counts.sum())
            for method in available:
                found = int(counts[rows[method] <= limit].sum())
                results.append({"axis": axis, "shift_mm": shift, "method": method,
                                "reviewed": limit, "eligible": total, "found": found,
                                "recall": found / total if total else np.nan})
    pd.DataFrame(results).to_csv(ROOT / "results/placement_check.csv", index=False)
    inner = rows[rows.design_surface_distance_mm >= 0.40]
    counts = count_candidates(inner, refs)
    total = int(counts.sum())
    limit = len(inner) // 10
    results = []
    for method in available:
        chosen = inner.nsmallest(limit, method)
        hits = int(counts.loc[chosen.index].sum())
        results.append({"method": method, "min_design_surface_mm": 0.40, "eligible_regions": len(inner),
                        "reviewed": limit, "eligible_candidates": total, "found": hits,
                        "recall": hits / total if total else np.nan})
    pd.DataFrame(results).to_csv(ROOT / "results/interior_scores.csv", index=False)


if __name__ == "__main__":
    main()
