"""Render an offline thermal-inspection case page from measured results."""
import argparse
from base64 import b64encode
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STYLE = """
:root{color-scheme:light;--ink:#18332f;--muted:#45635c;--line:#cddbd4;--paper:#f8faf6}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:system-ui,sans-serif;
line-height:1.55}main{max-width:900px;margin:auto;padding:28px clamp(16px,5vw,60px) 64px}a{color:#135c52}
header{margin:30px 0 20px}h1,h2{line-height:1.16;letter-spacing:-.03em}h1{font:600 clamp(34px,6vw,56px)/1.08 Georgia,serif;
max-width:790px;margin:12px 0 15px}h2{margin:36px 0 12px;font-size:23px}p{max-width:76ch}header p{font-size:18px}
figure{margin:23px 0;background:white;border:1px solid var(--line);padding:9px 10px 14px;border-radius:8px}
figure img{width:100%;height:auto;display:block}figcaption{font-size:14px;color:var(--muted);padding:8px 8px 0}
table{border-collapse:collapse;width:100%}th,td{text-align:left;border-bottom:1px solid var(--line);padding:11px 6px}
th{font-size:13px;color:var(--muted)}td:not(:first-child){font-variant-numeric:tabular-nums}footer{margin-top:32px;
border-top:1px solid var(--line);padding-top:14px;color:var(--muted);font-size:14px}
@media(max-width:550px){main{padding:16px 12px 36px}header p{font-size:16px}th,td{padding:8px 3px;font-size:13px}
figure{padding:3px 3px 9px}}
"""


def render(data_dir, destination):
    def read(name):
        return json.loads((data_dir / name).read_text(encoding="utf-8"))

    score, split, raw = read("score.json"), read("split.json"), read("raw_frame_check.json")
    by_budget = {row["budget_percent"]: row for row in score["budgets"]}
    primary = by_budget[10]
    position = primary["methods"]["location"]["positive_frames_found"]
    thermal = primary["methods"]["location_thermal"]["positive_frames_found"]
    positive = score["held_positive"]
    first = sum(score["held_positive_by_layer"].get(str(k), 0) for k in [1, 2, 3])
    early_hits = score["held_first_three_layers_found_by_location_at_10pct"]
    extra = len(score["thermal_only_frame_ids_at_10pct"])
    extra_layers = ", ".join(map(str, score["thermal_only_layers_at_10pct"]))
    rows = []
    for pct, row in by_budget.items():
        first_model = row["methods"]["location"]["positive_frames_found"]
        second_model = row["methods"]["location_thermal"]["positive_frames_found"]
        rows.append(f"<tr><td>{pct}%</td><td>{row['reviewed']}</td><td>{first_model}</td>"
                    f"<td>{second_model}</td><td>{row['uniform_expected_found']:.2f}</td></tr>")
    picture = b64encode((data_dir / "thermal_inspection.png").read_bytes()).decode("ascii")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thermal inspection of a titanium wall | Metal print inspection</title><style>{STYLE}</style></head>
<body><main><nav aria-label="Project"><a href="index.html">← Inspection overview</a></nav>
<header><h1>Thermal inspection of a titanium wall</h1>
<p>Can a thermal camera help prioritize where to inspect a print? In a withheld section of a Ti–6Al–4V wall,
reviewing {primary['reviewed']} of {score['held_total']} frames recovered {thermal} of {positive} XCT-positive frames
with thermal measurements and {position} using position alone.</p></header>
<figure><img src="data:image/png;base64,{picture}" alt="Measured wall positions, held positive frames and
selected frames, alongside a measured thermal image of the melt pool.">
<figcaption>Left, each point locates a pyrometer frame taken during deposition. Rings mark the authors’ XCT matches.
Right, the raw temperature field in frame {raw['figure_frame']}.</figcaption></figure>
<h2>What each review budget found</h2><p>The final three columns count positive frames recovered.
The uniform column gives the expected count for a random sample of the same size.</p>
<table><thead><tr><th>Budget</th><th>Frames reviewed</th><th>Position</th><th>Position + thermal</th>
<th>Uniform</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>How the comparison works</h2>
<p>The authors printed a single wall by directed energy deposition and matched thermal frames to post-build
X-ray computed tomography (XCT) within 0.5 mm. The two models used the same classifier. Both received
the coordinates of each frame. The thermal model also received melt-pool area, eccentricity, peak
temperature, and the pixel location of that peak.</p>
<p>The entire middle quarter of the wall length was held out across all {split['source_layers']} layers.
Training used {split['training_frames']} frames outside a 1.0 mm buffer. The closest training and
test centers were {split['closest_train_test_centers_mm']:.2f} mm apart. The rankings were saved before scoring.</p>
<h2>Why position matters</h2><p>{first} of the {positive} held positive frames came from the first three layers.
Position alone found {early_hits} of those early frames at the 10% budget. Thermal measurements added
{extra} detections in later layers ({extra_layers}). Several frames can match one physical pore. These counts describe annotated
frames in one wall, with transfer to another build still untested.</p>
<footer>Data from Zamiela, Tian, Guo and Bian, Harvard Dataverse version 1.0, CC0 1.0.
<a href="https://doi.org/10.7910/DVN/BWHYEH">Source data</a> ·
<a href="https://doi.org/10.1016/j.dib.2023.109722">Experimental methods</a>.</footer>
</main></body></html>"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/thermal")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/thermal.html")
    args = parser.parse_args()
    render(args.data, args.out)
