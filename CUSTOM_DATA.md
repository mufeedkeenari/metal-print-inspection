# Plan an inspection with your own region tables

Use this command when each region costs roughly the same to review and a larger measured target means a higher inspection priority. Two regression models rank a new build. The first uses your baseline inputs, such as geometry and commanded settings. The second adds print-time sensor measurements. Both estimate the measured target in its original units.

## Prepare two UTF-8 CSVs

| Column | Training builds | New build |
| --- | --- | --- |
| `build_id`, `region_id` | Text keys that identify a region within a build | One previously unseen build ID, with one row per region |
| Baseline fields | Numeric geometry or acquisition settings | Same column names and units |
| Added sensor fields | Numeric observations available before the inspection | Same column names and units |
| Target field | Finite numeric measurement for every training row | Omit this field |

Use as many measured training builds as you have. Reuse a region ID across builds if it denotes the same nominal location. An individual build/region combination must appear once. Quoted fields and leading zeros in IDs are supported. Use empty cells for missing measurements. The models learn how to handle those values from training. A feature needs at least one observed training value. Missing targets and infinities are rejected.

The new-build file must contain exactly the IDs and the requested predictors. Additional training columns are ignored. Keep post-inspection measurements, labels, and any feature derived from them out of both feature lists. The command checks column conflicts, typical outcome names, and predictors identical to the training target. Only someone familiar with the process can establish when a generically named field became available.

## Run a plan

From the repository root with the requirements installed, run the following command, substituting your field names:

```sh
python scripts/plan_build.py rank --train training.csv --unseen new-build.csv --baseline x_mm y_mm z_mm --sensors melt_pool_area power_w --target excess_mm --budget 0.10 --out inspection-plan
```

The fraction rounds down to a whole number of regions. Use `--count 25` in place of `--budget 0.10` for an exact count. The output directory must be new so reruns preserve earlier plans.

- **review_order.csv** gives every region's baseline and sensor-augmented score, one-based rank and selection flag. Rows follow the sensor-augmented order. To see the baseline plan, sort by `baseline_rank`. Equal scores follow the region ID in text order. Both methods select exactly the same count.
- **manifest.json** records input and ranking SHA-256 hashes, feature lists, model settings, missing measurement counts, distinct score counts, source build IDs and the review budget. Scores estimate severity in the target's units. Compare either frozen order with independent inspection measurements when they become available.

Both models use the same 80-iteration squared-error gradient booster. With a small or uninformative training sample several regions can get identical scores. Inspect those ties and evaluate on other builds before relying on an order.

## Try the real NIST surface tables

The repository contains registered print-time features and CT measurements from NIST's four overhang parts. This example uses the first three parts as training groups and part 4 as the unseen group. All four parts share a physical build, so the example demonstrates the command on a held part. The inputs include 0.25 mm surface patches, their nominal geometry, melt-pool area, and measured laser power. The training target is the signed surface offset measured at the 50% CT intensity crossing. Only training patches with measured offsets enter the example. The new-build table is constructed from part 4's print-time measurements. [NIST registered measurements](https://doi.org/10.18434/mds2-3761)

```sh
python scripts/plan_build.py example-tables --out example-inputs
python scripts/plan_build.py rank --train example-inputs/train.csv --unseen example-inputs/unseen.csv --baseline x_mm y_mm z_mm normal_y normal_z surface_code --sensors mp_area_mm2_mean power_w_mean --target offset_50_mm --budget 0.10 --out example-plan
```

The example writes 893 labeled training patches and 410 candidate patches. At a 10% budget each model selects 41 candidates. This demonstration uses a smaller feature set and its own model settings. The surface case's published comparison and protocol are available in [SURFACE.md](SURFACE.md).
