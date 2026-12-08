"""Aggregate print-time channels of the NIST registered Overhang Part X4 release.

Usage: python scripts/process_data.py [--alignment-only] [--offline]
The default feature path reads an explicit allowlist containing no XCT columns.
The separate alignment export is only for evaluating volume registration.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ARCHIVES = PROJECT / "local-data" / "process"
OUTPUT = PROJECT / "results" / "process"
SOURCE_URL = "https://data.nist.gov/od/ds/mds2-3761/"
RECORD_URL = "https://data.nist.gov/rmm/records/mds2-3761"
# SHA-256 values published by NIST in its release record under components.
FILES = {
    1: ("part1.zip", "0bf229f5a04d181f4c79549fa6357a1bfe3095437b26bb660de5e86b35bb2ec3"),
    2: ("part02.zip", "bf72d9e160d94094f9268fcf3f76a532c8a29fb64aff1afbec20256acaee178e"),
    3: ("part03.zip", "89e9e1afadca22b9c34177d82972272a4e73789b19388f0c83d62a9ebd53d878"),
    4: ("part04.zip", "6c3f655a1482001119c54d1f1e404a34eb401f386fffc06147628b36c7c8d7c5"),
}
# Lower-left contour at layer 1 in the machine coordinate system, in mm.
ORIGINS = {1: (-6, 11), 2: (-2, 2), 3: (2, -7), 4: (6, -16)}
CELL_MM = 0.25
LAYER_MM = 0.02
N_LAYERS = 250
CALIBRATION_LAYERS = (75, 125, 175, 225)
# NIST AMS 100-69 Tables 1-3, zero-based column indices.
PROCESS_COLUMNS = {
    0: "part", 2: "x_cmd", 3: "y_cmd", 4: "cmd_power_w", 5: "cmd_speed_mm_s",
    6: "x_measured", 7: "y_measured", 8: "power_w", 9: "speed_mm_s",
    13: "mp_length_mm", 14: "mp_width_mm", 15: "mp_area_mm2",
    22: "spread_b_dl", 25: "spread_c_dl", 31: "exposure_b_dl", 34: "exposure_c_dl",
}
MOMENT_SIGNALS = (
    "power_w", "speed_mm_s", "position_error_mm", "mp_length_mm", "mp_width_mm",
    "mp_area_mm2", "spread_b_dl", "spread_c_dl", "exposure_b_dl", "exposure_c_dl",
)
MEAN_SIGNALS = ("cmd_power_w", "cmd_speed_mm_s", "mp_zero_fraction")
FEATURES = [f"{s}_{stat}" for s in MOMENT_SIGNALS for stat in ("mean", "std")]
FEATURES += [f"{s}_mean" if s != "mp_zero_fraction" else s for s in MEAN_SIGNALS]


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def get_archive(part, offline):
    filename, expected_hash = FILES[part]
    path = ARCHIVES / filename
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing archive for offline run: {path}")
        ARCHIVES.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        with urlopen(SOURCE_URL + filename, timeout=90) as source, temp.open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        if sha256(temp) != expected_hash:
            raise ValueError(f"Downloaded bytes failed checksum: {filename}")
        temp.replace(path)
    elif sha256(path) != expected_hash:
        raise ValueError(f"Cached archive failed checksum: {filename}")
    return path


def layer_name(part, layer):
    return f"part{part:02}/L{layer:04}.csv"


def bin_xy(values, extent_mm):
    if not np.isfinite(values).all() or (values.min() < -1e-8 or values.max() > extent_mm + 1e-8):
        raise ValueError("Command position outside the nominal part footprint")
    # Round away float subtraction noise; include the outer contour in the last cell.
    scaled = np.round(values.to_numpy() / CELL_MM, 8)
    return np.clip(np.floor(scaled), 0, int(extent_mm / CELL_MM) - 1).astype("int16")


def read_process_layer(archive, part, layer):
    with archive.open(layer_name(part, layer)) as stream:
        data = pd.read_csv(stream, header=None, usecols=list(PROCESS_COLUMNS)).rename(columns=PROCESS_COLUMNS)
    if not data["part"].eq(part).all():
        raise ValueError(f"Wrong part recorded in layer {layer}")
    x0, y0 = ORIGINS[part]
    data["ix"] = bin_xy(data["x_cmd"] - x0, 9)
    data["iy"] = bin_xy(data["y_cmd"] - y0, 5)
    data["position_error_mm"] = np.hypot(data["x_measured"] - data["x_cmd"], data["y_measured"] - data["y_cmd"])
    area = data["mp_area_mm2"]
    data["mp_zero_fraction"] = area.eq(0).astype(float).where(area.notna())
    return data[["ix", "iy", *MOMENT_SIGNALS, *MEAN_SIGNALS]]


def summarize_bin(layers, iz, part):
    data = pd.concat(layers, ignore_index=True)
    groups = data.groupby(["ix", "iy"], sort=True)
    stats = groups[list(MOMENT_SIGNALS)].agg(["mean", "std"])
    stats.columns = [f"{field}_{stat}" for field, stat in stats.columns]
    means = groups[list(MEAN_SIGNALS)].mean().rename(
        columns={"cmd_power_w": "cmd_power_w_mean", "cmd_speed_mm_s": "cmd_speed_mm_s_mean"}
    )
    regions = pd.concat([groups.size().rename("n_points"), stats, means], axis=1).reset_index()
    regions["part"] = part
    regions["iz"] = iz
    for axis in "xyz":
        regions[f"{axis}_mm"] = (regions[f"i{axis}"] + 0.5) * CELL_MM
    return regions[["part", "ix", "iy", "iz", "x_mm", "y_mm", "z_mm", "n_points", *FEATURES]]


def make_regions(path, part):
    blocks = []
    current_layers = []
    current_iz = 0
    with ZipFile(path) as archive:
        expected = {layer_name(part, i) for i in range(1, N_LAYERS + 1)}
        actual = {name for name in archive.namelist() if name.endswith(".csv")}
        if actual != expected:
            raise ValueError(f"Unexpected layer inventory in {path.name}")
        for layer in range(1, N_LAYERS + 1):
            # Grid cell containing layer midpoint. Integer arithmetic avoids float boundary effects.
            iz = (2 * layer - 1) // 25
            if iz != current_iz:
                blocks.append(summarize_bin(current_layers, current_iz, part))
                current_layers = []
                current_iz = iz
            current_layers.append(read_process_layer(archive, part, layer))
    blocks.append(summarize_bin(current_layers, current_iz, part))
    return pd.concat(blocks, ignore_index=True)


def calibration_rows(path, part):
    """Export registered CT on selected layers exclusively for geometry checks."""
    chunks = []
    x0, y0 = ORIGINS[part]
    with ZipFile(path) as archive:
        for layer in CALIBRATION_LAYERS:
            with archive.open(layer_name(part, layer)) as stream:
                data = pd.read_csv(stream, header=None, usecols=[2, 3, 37])
            chunks.append(pd.DataFrame({
                "part": part, "layer": layer, "x_mm": data[2] - x0, "y_mm": data[3] - y0,
                "z_mm": (layer - 0.5) * LAYER_MM, "registered_xct": data[37],
            }))
    return pd.concat(chunks, ignore_index=True)


def write_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    data.to_csv(temp, index=False, float_format="%.9g", compression={"method": "gzip", "mtime": 0})
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="require cached checksum-matching files")
    parser.add_argument("--alignment-only", action="store_true", help="produce calibration-only CT rows")
    args = parser.parse_args()
    data = []
    info = []
    for part in FILES:
        path = get_archive(part, args.offline)
        frame = calibration_rows(path, part) if args.alignment_only else make_regions(path, part)
        data.append(frame)
        if not args.alignment_only:
            info.append({
                "part": part, "source": SOURCE_URL + path.name, "sha256": FILES[part][1],
                "file_bytes": path.stat().st_size, "layers": N_LAYERS, "rows": int(frame.n_points.sum()),
                "regions": len(frame), "origin_machine_xy_mm": ORIGINS[part],
                "missing_regions_by_feature": frame[FEATURES].isna().sum().astype(int).to_dict(),
            })
        print(f"Part {part}: {len(frame):,} rows", flush=True)
    combined = pd.concat(data, ignore_index=True)
    if args.alignment_only:
        write_csv(combined, ARCHIVES / "registration-only" / "alignment_layers.csv.gz")
        return
    write_csv(combined, OUTPUT / "regions.csv.gz")
    (OUTPUT / "features.json").write_text(json.dumps(FEATURES, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "release_record": RECORD_URL, "registration_report": "https://doi.org/10.6028/NIST.AMS.100-69",
        "cell_mm": CELL_MM, "layer_mm": LAYER_MM, "coordinate_reference": "command laser position; layer midpoint",
        "mp_threshold_dl": 100, "lwi": "original pixel values under LEDs B and C (NIST Tables 2, 3)",
        "reported_std": "sample standard deviation across finite trigger measurements (ddof=1)",
        "source_column_indices_zero_based": PROCESS_COLUMNS, "parts": info,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
