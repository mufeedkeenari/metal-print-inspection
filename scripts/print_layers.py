"""Build a compact replay of measured melt-pool area in all 250 layers of part 4."""
import base64
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from process_data import CELL_MM, LAYER_MM, N_LAYERS, ORIGINS, OUTPUT, bin_xy, get_archive, layer_name


def main():
    part = 4
    x0, y0 = ORIGINS[part]
    frames = []
    layer_means = []
    points = 0
    with ZipFile(get_archive(part, offline=False)) as archive:
        for layer in range(1, N_LAYERS + 1):
            with archive.open(layer_name(part, layer)) as stream:
                data = pd.read_csv(stream, header=None, usecols=[2, 3, 15])
            ix = bin_xy(data[2] - x0, 9)
            iy = bin_xy(data[3] - y0, 5)
            area = data[15].to_numpy()
            valid = np.isfinite(area)
            index = (36*iy+ix)[valid]
            count = np.bincount(index, minlength=720)
            sums = np.bincount(index, weights=area[valid], minlength=720)
            mean = np.divide(sums, count, out=np.full(720, np.nan), where=count>0)
            frames.append(mean)
            layer_means.append(round(float(np.mean(area[valid])), 6))
            points += len(area)
    values = np.stack(frames)
    upper = float(np.nanmax(values))
    codes = np.zeros(values.shape, dtype=np.uint8)
    valid = np.isfinite(values)
    codes[valid] = 1 + np.rint(values[valid]*254/upper).astype(np.uint8)
    payload = dict(part=part, layers=N_LAYERS, rows=20, cols=36, cell_mm=CELL_MM, layer_mm=LAYER_MM,
                   max_mm2=upper, source_points=points, layer_mean_mm2=layer_means,
                   encoding="layer-major, ascending y then x; 0 missing, codes 1..255 map to 0..max_mm2",
                   bytes_base64=base64.b64encode(codes.tobytes()).decode("ascii"))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "part4_layers.json").write_text(json.dumps(payload, separators=(",", ":"))+"\n")
    print(f"Packed {N_LAYERS} measured layers from {points:,} print-time records.")


if __name__ == "__main__":
    main()
