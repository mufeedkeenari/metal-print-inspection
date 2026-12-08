# Ti–6Al–4V thin-wall inspection

At the 10% budget, the thermal and position model found 18 of 18 XCT-positive frames among 46 selected. Position alone found 15. Those 15 came from the first three layers. The thermal data added frames 1071, 1294 and 1510, from layers 40, 49 and 58. Uniform sampling of 46 from the same 469 frames would find 1.77 positives on average.

Each observation is a melt-pool frame matched by the authors to XCT porosity within 0.5 mm. This is one wall, and adjacent observations can refer to the same pore. The measured gain applies to the held section of that wall. The archived workbook contains 1,564 frames, with 71 positives. Table 2 in the paper lists 1,560 frames and 70 positives. The analysis uses the counts in the version 1.0 workbook. [Dataset](https://doi.org/10.7910/DVN/BWHYEH) · [Data article](https://doi.org/10.1016/j.dib.2023.109722)

The [protocol](PROTOCOL.md) defines the split and model settings. [Source information](sources.json) identifies the two CC0 files and their fixed checksums. [Splits](split.json), [frame rankings](rankings.csv), and [budget results](score.json) record the comparison. The [raw-frame check](raw_frame_check.json) reproduces the peak temperature of six original thermal images. [Verification](verification.json) recounts every budget, checks the spatial gap, and flips every withheld label in a temporary workbook to confirm identical predictions.

From the repository root, with the project dependencies installed, run:

```sh
python scripts/thermal_case.py all
python scripts/thermal_case_check.py
python scripts/thermal_case_site.py
```

The ranking and scoring stages also run separately with `rank` and `score` in place of `all`. Those two stages need only the 122 kB workbook. The `all` stage also downloads the 54.6 MB pyrometer archive to verify the original signals and render the figure. Source files remain in the local cache. The recorded ranking used scikit-learn 1.9.1, NumPy 2.5.5 and pandas 3.1.2.
