"""Independently verify published ranks, outcome counts, controls and demo navigation."""
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def verify_digest(name, expected):
    actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Digest mismatch for {name}")


def verify_surface():
    manifest = read_json("results/surface/freeze.json")
    verify_digest("results/surface/part4_ranking.csv", manifest["ranking_sha256"])
    verify_digest("SURFACE.md", manifest["protocol_sha256"])
    rank = pd.read_csv(ROOT / "results/surface/part4_ranking.csv")
    truth = pd.read_csv(ROOT / "results/surface/measurements_part4.csv")
    joined = rank.merge(truth, on=["part", "patch"], validate="one_to_one")
    assert len(joined) == len(rank) == len(truth) == 410
    scores = pd.read_csv(ROOT / "results/surface/part4_scores.csv")
    assert len(scores) == 27
    for row in scores.itertuples():
        y = joined[f"offset_{row.boundary_pct}_mm"]
        selected = joined.nsmallest(int(len(rank)*row.budget), row.method)
        assert set(joined[row.method]) == set(range(1, len(rank)+1))
        positive = y >= manifest["excess_threshold_mm"]
        assert (row.excess, row.found, row.unreadable_selected) == (
            positive.sum(), positive.loc[selected.index].sum(), y.loc[selected.index].isna().sum())
        assert row.missed == row.excess - row.found
    primary = scores.query("budget == .1 and boundary_pct == 50").set_index("method")
    assert primary.found.to_dict() == {"prior_parts":23, "geometry_commands":15, "geometry_sensors":23}
    assert primary.excess.eq(55).all() and primary.measurable.eq(297).all()


def verify_pores():
    coverage = read_json("results/coverage.json")
    verify_digest("results/part4_ranking.csv", coverage["ranking_sha256"])
    verify_digest("outputs/ct_candidates_part4.csv", coverage["reference_sha256"])
    assert coverage["reference_total"] == coverage["eligible_candidates"] == 0
    counts = [len(pd.read_csv(ROOT / f"outputs/ct_candidates_part{i}.csv")) for i in range(1,5)]
    assert counts == [0,0,2,0]
    review = pd.read_csv(ROOT / "outputs/indication_review.csv")
    assert set(review.candidate_id) == {"P3-0001","P3-0002"}
    scores = pd.read_csv(ROOT / "results/part4_scores.csv")
    assert scores.recall.isna().all() and set(scores.method) == {"edge_and_overhang"}
    control = read_json("outputs/ct_synthetic_control.json")
    assert control["known_exterior_connected_pocket_rejected"] and control["detected_interior_spheres"] == 1
    layers = read_json("results/process/part4_layers.json")
    assert layers["layers"] == 250 and layers["source_points"] == 1187088
    assert len(base64.b64decode(layers["bytes_base64"], validate=True)) == 250 * 36 * 20


def verify_thermal():
    result = read_json("results/thermal/score.json")
    check = read_json("results/thermal/verification.json")
    verify_digest("results/thermal/rankings.csv", result["ranking_sha256"])
    assert result["ranking_sha256"] == check["rankings_sha256_after_held_labels_flipped"]
    assert check["all_six_budget_and_model_hit_counts_verified"] and check["held_labels_flipped"] == 469
    primary = next(r for r in result["budgets"] if r["budget_percent"] == 10)
    assert primary["reviewed"] == 46 and result["held_positive"] == 18
    assert primary["methods"]["location"]["positive_frames_found"] == 15
    assert primary["methods"]["location_thermal"]["positive_frames_found"] == 18


class DocumentLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and "href" in values:
            self.links.append(values["href"])


def verify_site():
    for filename in ["index.html", "thermal.html", "interior.html"]:
        path = ROOT / "docs" / filename
        doc = path.read_text(encoding="utf-8")
        assert "__PAYLOAD__" not in doc and "{{DATA}}" not in doc
        parser = DocumentLinks()
        parser.feed(doc)
        for url in parser.links:
            if url.startswith(("https:", "http:", "#", "mailto:")):
                continue
            local = path.parent / url.partition("#")[0]
            if not local.exists():
                raise ValueError(f"Broken local link {url} in {filename}")
    print("Three public case pages verified.")


if __name__ == "__main__":
    verify_surface()
    verify_pores()
    verify_thermal()
    verify_site()
    print("Verified 27 surface comparisons, the interior-pore audit, and the thermal result.")
