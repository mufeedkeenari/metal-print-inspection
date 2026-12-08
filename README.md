# Metal print inspection

If you can review only 10% of a metal print, where should you look first? This project ranks inspection regions using measurements available during fabrication and checks those choices against post-build X-ray computed tomography (CT).

**[Open the interactive inspection planner](https://mufeedkeenari.github.io/metal-print-inspection/)** · [Reproduce the measurements](REPRODUCE.md)

[![Interactive inspection planner showing the printed overhang and its review patches](docs/preview.png)](https://mufeedkeenari.github.io/metal-print-inspection/)

Rotate the design, select a review budget and compare strategies, or pick your own patches. Reveal CT to inspect the measured boundary and the above-threshold patches each review list missed. The interior-pore case also lets you replay the original print layers. The demonstrations run locally by opening `docs/index.html`.

To generate review lists for your own measured builds, use the [custom-data command](CUSTOM_DATA.md).

## What the measurements support

| Inspection decision | What a 10% review budget recovered | What can be concluded |
|---|---|---|
| **Find excess material on the overhangs of an unseen nickel-alloy part** | Adding printer sensors to geometry and commands found **23 of 55** measurable above-threshold patches, up from **15**. Reviewing the historically worst locations also found **23**. Each strategy selected 41 of 410 patches. | Sensors helped relative to the design-and-command model. Earlier prints of the same design supplied an equally effective ranking on this part. |
| **Find CT-positive thermal frames from a titanium wall** | Reviewing 46 of 469 held frames found **18 of 18** author-labeled positives with thermal features and **15 of 18** with position alone. | All three additional detections came from later layers. The frames belong to a single wall, and several frames may correspond to one pore. |
| **Find enclosed interior pores in the nickel-alloy build** | The held part had **zero qualifying indications**. Eight of ten provisional indications across the four parts connected to air. The two remaining indications resembled CT reconstruction artifacts. | The held-part pore recall is undefined. The replay retains the geometry inspection rule and shows why a supervised pore model was withheld. |

## Overhang surface measurements

The NIST build contains four nominally identical IN625 parts with 250 layers per part. We grouped 4,748,352 print-time records into spatial cells and combined them with the nominal CAD. Parts 1–3 supplied training data and the excess-material threshold. The fourth part provided the test. The [frozen ranking](results/surface/freeze.json) was committed before measuring its target surfaces.

Each 0.25 × 0.25 mm patch on the wedge underside or bore roof has 25 CT measurements along the local surface normal. The primary threshold was **186.5 µm** of signed excess material. On part 4, the CT boundary passed the measurement checks on **297 of 410** patches. Of the 41 sensor-selected patches, **17** were unreadable. Historic-location selection included **10** unreadable patches. The scores count measurable positives. An unreadable patch remains unknown.

The surface analysis uses the scanner's physical voxel pitch and exterior flat-face datums. It preserves local dimensional deviations. Changing the CT boundary from 50% to 40% or 60% of local contrast yielded sensor and historical hit counts of 24 versus 25, and 23 versus 23, respectively. [Surface protocol](SURFACE.md) · [All review budgets and CT boundaries](results/surface/part4_scores.csv) · [CT calibration and artifact audit](outputs/CT_REFERENCE.md)

## Thermal measurements and interior inspection

The second study uses laser directed energy deposition of a Ti–6Al–4V thin wall. Its public workbook links thermal frames to the authors' CT observations. The middle quarter of the wall length was held out across all layers, with a buffer on either side. Fifteen of the 18 held positive frames occurred in the first three layers. The three extra detections with thermal data occurred in layers 40, 49 and 58. Flipping every held label left the ranking unchanged. This is a within-wall test on a different manufacturing process. [Thermal study](https://mufeedkeenari.github.io/metal-print-inspection/thermal.html) · [Spatial split and scoring](results/thermal/PROTOCOL.md) · [Results](results/thermal/score.json)

For the nickel-alloy interior, the pipeline tested local CT contrast, 3D extent and connectivity to exterior air. The remaining two enclosed indications in part 3 showed paired dark and bright streaks in the reconstruction plane. The release records the exclusions and a synthetic implementation check. [Interior inspection replay](https://mufeedkeenari.github.io/metal-print-inspection/interior.html) · [Original pore pilot](PILOT.md) · [Reviewed CT indications](outputs/indication_review.csv)

## Data and software

- The nickel-alloy measurements come from NIST's Additive Manufacturing Metrology Testbed. The underlying process, CT and CAD data retain the terms published with their source records. [Registered measurements](https://data.nist.gov/od/id/mds2-3761) · [Original CT and CAD](https://data.nist.gov/od/id/mds2-2291) · [Registration methods](https://doi.org/10.6028/NIST.AMS.100-69) · [NIST open-data license](https://www.nist.gov/open/license)
- The titanium data were released by Christian Zamiela, Wenmeng Tian, Shenghan Guo and Linkan Bian under CC0 1.0. [Harvard Dataverse](https://doi.org/10.7910/DVN/BWHYEH) · [Data paper](https://doi.org/10.1016/j.dib.2023.109722)
- The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner. Copies previously distributed under the [MIT license](licenses/MIT.txt), including [release v1.0.0](https://github.com/mufeedkeenari/metal-print-inspection/releases/tag/v1.0.0), retain those terms. [Previous revision](https://github.com/mufeedkeenari/metal-print-inspection/tree/ea0d46913812b718b04e0a9a80df712543fa2c31)
