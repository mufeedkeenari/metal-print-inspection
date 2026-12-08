"""Derive conservative CT-visible interior void candidates from original NIST TIFFs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ct_registration import ROOT, VOXEL_MM, fit_registration, read_volume
from ct_surface_registration import calibrate


FIELDS = ["part", "candidate_id", "z_index", "row_index", "col_index", "local_x_mm", "local_y_mm",
          "local_z_mm", "volume_voxels", "diameter_um", "peak_void_contrast", "core60_voxels",
          "span_z", "span_y", "span_x", "enclosure", "enclosure_detail"]


def interior_domain(volume):
    # The through-bore and cut-out remain connected to outside air in 3D.
    coarse = ndi.gaussian_filter(volume[::4, ::4, ::4].astype(np.float32), 0.7)
    low, high = np.percentile(coarse, [15, 85])
    for _ in range(8):
        threshold = (low + high) / 2
        low, high = np.mean(coarse[coarse < threshold]), np.mean(coarse[coarse >= threshold])
    labels, _ = ndi.label(coarse > threshold)
    counts = np.bincount(labels.ravel())
    outside_filled = ndi.binary_fill_holes(labels == np.argmax(counts[1:]) + 1)
    padded = np.pad(outside_filled, 1)
    distances = ndi.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1]
    # At least three 4-voxel grid steps give about 0.14 mm clearance.
    return distances >= 3.0, float(low), float(high)


def sparse_components(linear, shape):
    """Label 26-connected voxel groups without a 600 MB dense label array."""
    if not len(linear):
        return np.empty(0, dtype=int), 0
    plane, width = shape[1] * shape[2], shape[2]
    edges, neighbors = [], []
    for dz in [0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                offset = dz * plane + dy * width + dx
                if offset <= 0:
                    continue
                target = linear + offset
                indices = np.searchsorted(linear, target)
                inside = np.flatnonzero(indices < len(linear))
                hits = inside[linear[indices[inside]] == target[inside]]
                # Boundary wrap is impossible because the exterior mask removes the borders.
                edges.append(hits)
                neighbors.append(indices[hits])
    row, col = np.concatenate(edges), np.concatenate(neighbors)
    graph = coo_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(len(linear), len(linear)))
    n, labels = connected_components(graph, directed=False)
    return labels, n


def extract_candidates(part, volume, params):
    domain, air, solid = interior_domain(volume)
    points, contrast_at_points = [], []
    height, width = volume.shape[1:]
    rr, cc = np.arange(height) // 4, np.arange(width) // 4
    for start in range(0, volume.shape[0], 16):
        stop = min(start + 16, volume.shape[0])
        lo, hi = max(0, start - 11), min(volume.shape[0], stop + 11)
        band = volume[lo:hi].astype(np.float32)
        smooth = ndi.gaussian_filter(band, 0.7, radius=3)
        # Local adjacent matrix intensity suppresses the slow contrast gradients
        # and beam hardening illustrated in NIST's figures 8-10.
        background = ndi.uniform_filter(band, size=21)
        span = slice(start - lo, stop - lo)
        background = background[span]
        contrast = (background - smooth[span]) / np.maximum(background - air, (solid - air) * 0.7)
        section_domain = domain[np.ix_(np.arange(start, stop) // 4, rr, cc)]
        keep = np.flatnonzero((contrast >= 0.45) & section_domain)
        points.append(keep + start * height * width)
        contrast_at_points.append(contrast.flat[keep])
    points = np.concatenate(points)
    contrasts = np.concatenate(contrast_at_points)
    labels, n = sparse_components(points, volume.shape)
    counts = np.bincount(labels, minlength=n)
    cores = np.bincount(labels[contrasts >= 0.60], minlength=n)
    sizes = (counts >= 65) & (cores >= 8)
    kept = np.flatnonzero(sizes)
    point_indices = np.flatnonzero(sizes[labels])
    sorted_indices = point_indices[np.argsort(labels[point_indices], kind="stable")]
    rows, rejected = [], []
    offset = 0
    for group in kept:
        k = counts[group]
        idx = sorted_indices[offset:offset + k]
        offset += k
        positions = np.array(np.unravel_index(points[idx], volume.shape))
        spans = np.ptp(positions, axis=1) + 1
        # A lone slice, a thin streak, and very elongated arcs have weak 3D support.
        if min(spans) < 3 or max(spans) / min(spans) > 6:
            continue
        z, r, c = positions.mean(axis=1)
        c0, r0, z0, sx, sy, sz = params
        # A rough bore roof can contain long, narrow pockets in which a local
        # contrast filter spuriously isolates the tip of outside air. Test
        # absolute air-to-metal isosurfaces on larger 3D neighborhoods.
        peak = positions[:, np.argmax(contrasts[idx])]
        radius = max(30, int(max(spans)) + 8)
        lower = np.maximum(0, peak - radius)
        upper = np.minimum(volume.shape, peak + radius + 1)
        window = tuple(slice(a,b) for a,b in zip(lower, upper))
        patch = ndi.gaussian_filter(volume[window].astype(np.float32), 0.7, radius=3)
        matrix = np.percentile(patch, 80)
        states = []
        for fraction in [0.40, 0.50, 0.60]:
            dark = patch < matrix - fraction * (matrix - air)
            components, _ = ndi.label(dark, structure=np.ones((3, 3, 3), dtype=bool))
            central_label = components[tuple(peak - lower)]
            if central_label == 0:
                state = "no_seed"
            else:
                region = components == central_label
                boundary = any(np.take(region, [0,-1], axis=axis).any() for axis in range(3))
                state = "open_at_window" if boundary else "enclosed"
            states.append(state)
        accepted = all(s == "enclosed" for s in states)
        table = rows if accepted else rejected
        prefix = "P" if accepted else "R"
        table.append(dict(zip(FIELDS, [
            part, f"{prefix}{part}-{len(table)+1:04d}", z, r, c, (c-c0)/sx, (r0-r)/sy, (z-z0)/sz,
            int(k), 2 * (3 * k / (4 * np.pi)) ** (1/3) * VOXEL_MM * 1000,
            float(contrasts[idx].max()), int(cores[group]), *map(int, spans),
            "pass" if accepted else "reject", "/".join(states),
        ])))
    audit = {
        "estimated_air_DN": air, "estimated_matrix_DN": solid,
        "interior_domain_coarse_voxels": int(domain.sum()),
        "voxels_over_45_percent_local_contrast": len(points), "connected_components": n,
        "size_and_core_eligible": len(kept), "passed_3d_span": len(rows) + len(rejected),
        "passed_enclosure_at_40_50_60_percent": len(rows), "rejected_enclosure": len(rejected),
        "count_by_min_core_threshold": {str(k): sum(r["core60_voxels"] >= k for r in rows) for k in [8, 16, 27]},
    }
    return rows, rejected, audit


def save_examples(part, volume, rows, rejected):
    """Three orthogonal CT sections of small, median, and large detected candidates."""
    chosen = []
    for group in [rows, rejected]:
        ranked = sorted(group, key=lambda row: row["volume_voxels"])
        if ranked:
            chosen.extend(ranked[i] for i in sorted({0, len(ranked)//2, len(ranked)-1}))
    tile = 150
    out = Image.new("RGB", (3 * tile, (tile + 28) * max(1, len(chosen))), "white")
    draw = ImageDraw.Draw(out)
    if not chosen:
        draw.text((6,6), "No components passed the size, contrast, and shape screen.", fill="black")
    for i, row in enumerate(chosen):
        z, y, x = [round(row[k]) for k in ["z_index", "row_index", "col_index"]]
        radius = 24
        crop = volume[z-radius:z+radius+1,y-radius:y+radius+1,x-radius:x+radius+1]
        if crop.shape != (radius*2+1,)*3:
            continue
        vmin, vmax = np.percentile(crop, [1, 95])
        for j, section in enumerate([crop[radius],crop[:, radius],crop[:, :, radius]]):
            grey = np.clip((section.astype(float)-vmin)*255/(vmax-vmin),0,255).astype(np.uint8)
            out.paste(Image.fromarray(grey).resize((tile,tile),Image.Resampling.NEAREST),(j*tile,i*(tile+28)))
        draw.text((3, i*(tile+28)+tile+3), f"{row['candidate_id']}   XY / XZ / YZ   {row['volume_voxels']} voxels   {row['enclosure']}",fill="black")
    out.save(ROOT / "outputs" / f"ct_examples_part{part}.png")


def save_ring_review(part, volume, rows):
    """Display native YZ sections for each enclosed indication, at full spatial scale."""
    if not rows:
        return
    panels = []
    for row in rows:
        z, y, x = [round(row[k]) for k in ["z_index", "row_index", "col_index"]]
        section = volume[:, :, x].astype(np.float32)
        contrast = ndi.gaussian_filter(section, 4) - ndi.gaussian_filter(section, 0.65)
        panel = Image.fromarray(np.clip((0.5 + contrast/4500) * 255, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(panel)
        draw.ellipse((y-14,z-14,y+14,z+14),outline=255,width=1)
        draw.text((8,8),f"{row['candidate_id']}  column {x}",fill=255)
        panels.append(panel)
    out = Image.new("L", (sum(p.width for p in panels), panels[0].height))
    left = 0
    for panel in panels:
        out.paste(panel, (left,0))
        left += panel.width
    out.save(ROOT / "outputs" / f"ct_ring_review_part{part}.png")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(parts):
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    for part in parts:
        volume, first_slice = read_volume(part)
        print(f"Part {part} volume decoded.", flush=True)
        _, qc = fit_registration(part, volume)
        print(f"Part {part} registration: {qc}", flush=True)
        physical = calibrate(part, volume)
        params = physical["surface_parameters_col0_row0_slice0_sx_sy_sz"]
        qc["candidate_center_transform"] = "Non-target flat faces and fixed physical voxel pitch."
        qc["candidate_center_col0_row0_slice0_sx_sy_sz"] = params
        rows, rejected, segmentation = extract_candidates(part, volume, params)
        qc.update(segmentation)
        qc["first_tiff_suffix_at_z_index_zero"] = first_slice
        source = ROOT / "data/raw/ct" / f"OverhangPartX4_Part{part}_Cropped.zip"
        with source.open("rb") as stream:
            qc["sha256_source"] = hashlib.file_digest(stream, "sha256").hexdigest()
        save_examples(part, volume, rows, rejected)
        save_ring_review(part, volume, rows)
        write_rows(output / f"ct_rejected_part{part}.csv", rejected)
        write_rows(output / f"ct_candidates_part{part}.csv", rows)
        (output / f"ct_qc_part{part}.json").write_text(json.dumps(qc, indent=2) + "\n")
        print(f"Part {part} yielded {len(rows)} interior candidates.", flush=True)
        del volume
    tables = [output / f"ct_candidates_part{p}.csv" for p in range(1,5)]
    if all(t.exists() for t in tables):
        combined = []
        for t in tables:
            with t.open(newline="", encoding="utf-8") as stream:
                combined.extend(csv.DictReader(stream))
        write_rows(output / "ct_candidates.csv", combined)
        all_qc = {str(p):json.loads((output / f"ct_qc_part{p}.json").read_text()) for p in range(1,5)}
        (output / "ct_qc.json").write_text(json.dumps(all_qc, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=int, choices=range(1,5), nargs="+", default=range(1,5))
    main(parser.parse_args().parts)
