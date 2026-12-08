"""Package the scored surface inspection case into a self-contained HTML file."""
import json
from pathlib import Path

import pandas as pd

from inspection import ROOT, digest
from surface import METHODS, OUT


def main():
    freeze = json.loads((OUT / "freeze.json").read_text())
    ranking = OUT / "part4_ranking.csv"
    if digest(ranking) != freeze["ranking_sha256"]:
        raise ValueError("Demo requires the frozen part-4 ranking")
    rows = pd.read_csv(ranking).merge(pd.read_csv(OUT / "measurements_part4.csv"), on=["part","patch"],
                                     how="left", validate="one_to_one")
    signals = ["power_w_mean", "mp_area_mm2_mean", "speed_mm_s_mean"]
    fields = ["patch", "surface", "i", "j", "x_mm", "y_mm", "z_mm", *METHODS, *signals,
              "valid_50", "offset_50_mm"]
    payload = dict(rows=json.loads(rows[fields].round(6).to_json(orient="records")),
                   profiles=json.loads((OUT / "ct_profiles.json").read_text()),
                   threshold=freeze["excess_threshold_mm"])
    template = Path(__file__).with_name("surface_view.html").read_text(encoding="utf-8")
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(template.replace("__PAYLOAD__", json.dumps(
        payload, separators=(",", ":"), allow_nan=False)), encoding="utf-8")


if __name__ == "__main__":
    main()
