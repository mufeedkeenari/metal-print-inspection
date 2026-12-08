# Reproducing the inspection planner

## Quick check

Open `docs/index.html` directly in a browser. The three case pages contain their own graphics and data. For a computational check, create a Python 3.12 environment, then run these commands from the repository root.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify_release.py
```

The release includes the regions, candidate tables, extracted surface offsets, frozen predictions and score tables. The verifier independently recounts the surface outcomes from the saved ranks and measurements, checks the undefined pore denominator, and checks the thermal hit counts and leakage-control result.

## Raw NIST replay

The four process archives and the four original CT stacks total about 1.35 GB of downloads. The scripts verify the input checksums and reuse the local data cache. CT processing decodes one 440-slice volume at a time. Run the following stages sequentially to keep memory use bounded. The build was tested with 64-bit Python.

```shell
python scripts/process_data.py
python scripts/print_layers.py
python scripts/design_geometry.py
python scripts/fetch_ct.py
python scripts/ct_surface_registration.py
python scripts/ct_reference.py
python scripts/check_ct_reference.py
python scripts/inspection.py freeze
python scripts/inspection.py score
python scripts/placement_check.py
python scripts/surface.py development
python scripts/surface.py freeze
python scripts/surface.py score
python scripts/build_demo.py
python scripts/render_replay.py
```

The geometry comes from the as-designed STL. The print feature table has an explicit allowlist of machine and sensor columns. The CT registration and reference stages use post-build data. Geometry calibration uses flat faces away from the two scored surfaces. The surface freeze reads only the first three parts' offsets and all four parts' print-time inputs. Its score step opens the held volume and calculates measurements for the target patches. The interior study uses the recorded visual dispositions in `outputs/indication_review.csv`.

The software records source digests, ranking digests, patch measurements, alternative CT-boundary results and cases with unreadable references. Different numerical-library versions may give slightly different tree rankings. The frozen release artifacts preserve the published comparison. The local test environment used Python 3.12.14, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.9.1.

## Raw titanium-wall replay

```shell
python scripts/thermal_case.py all
python scripts/thermal_case_check.py
python scripts/thermal_case_site.py
```

The workbook is about 122 KB. The original thermal frames add about 55 MB. Each file is checked against its recorded digest. The ranking step consumes held-position and print-time features. A separate scoring step joins the authors' CT labels. The independent check changes every held label in a disposable copy and repeats the ranking. [Data sources and checksums](results/thermal/sources.json)
