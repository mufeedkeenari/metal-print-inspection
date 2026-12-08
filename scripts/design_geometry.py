"""Measure 0.25 mm review cells against the nominal NIST Overhang Part X4 STL.

Source: https://data.nist.gov/od/id/mds2-2291 (as-designed, not XCT-derived).
Native STL coordinates in mm are already in the local build frame: x runs
from the blind bore (0–3 mm) to the wedge (6–9 mm), the wedge opens toward
+y, and the build plate is z=0. Subtract the first-layer commanded x/y
minima from each part's commanded x/y to use this frame. For example, part
2's origin is (-2, 2) mm and layer 125 at local x=7.5 reaches y=2.48 mm.

Distances are Euclidean distances to the finite STL triangles, including
their edges. Downskin includes the roof of the blind bore as well as the
sloping overhang. A center within one nanometre of the surface is included
in the closed design solid to accommodate float32 STL vertex rounding.
"""
import argparse
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
FILENAME = "OverhangPart_9x5x5mm.STL"
SOURCE = f"https://data.nist.gov/od/ds/mds2-2291/{FILENAME}"
SHA256 = "d9fc086ca8c0bc3722709e5c03a39c5c1cf60553845ff62f5699780e1d3c1734"
SURFACE_TOLERANCE_MM = 1e-6


def read_design(path):
    if path.exists():
        contents = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=90) as response:
            contents = response.read()
    if hashlib.sha256(contents).hexdigest() != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {FILENAME}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    count, = struct.unpack_from("<I", contents, 80)
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    mesh = np.frombuffer(contents, record, offset=84)
    if len(mesh) != count:
        raise ValueError("Invalid binary STL facet count")
    return mesh["vertices"].astype(float), mesh["normal"].astype(float)


def dot_rows(matrix, vector):
    return np.einsum("ij,j->i", matrix, vector)


def surface_distance(points, triangles):
    if not len(triangles):
        return np.full(len(points), np.inf)
    # The nearest vertex gives an upper bound. Only triangles whose bounding
    # boxes could improve it need an exact point-to-triangle distance.
    distance, _ = cKDTree(triangles.reshape(-1, 3)).query(points)
    for triangle in triangles:
        lower, upper = triangle.min(axis=0), triangle.max(axis=0)
        possible = np.ones(len(points), dtype=bool)
        for axis in range(3):
            possible &= (points[:, axis] >= lower[axis] - distance)
            possible &= (points[:, axis] <= upper[axis] + distance)
        if not possible.any():
            continue
        subset = points[possible]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        plane_distance = np.abs(dot_rows(subset - triangle[0], normal))
        inside_face = np.ones(len(subset), dtype=bool)
        edge_dist2 = np.full(len(subset), np.inf)
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            edge = b - a
            offsets = subset - a
            inside_face &= dot_rows(offsets, np.cross(normal, edge)) >= 0.0
            fraction = np.clip(dot_rows(offsets, edge) / np.dot(edge, edge), 0.0, 1.0)
            residual = offsets - fraction[:, None] * edge
            edge_dist2 = np.minimum(edge_dist2, np.einsum("ij,ij->i", residual, residual))
        exact = np.where(inside_face, plane_distance, np.sqrt(edge_dist2))
        distance[possible] = np.minimum(distance[possible], exact)
    return distance


def design_membership(points, triangles, normals, distance):
    # Cast a +x ray from every center. Each distinct (y,z) line serves 36
    # centers. A small offset avoids mesh edges; surface membership is set by
    # the separately computed metric distance using unperturbed coordinates.
    yz, lines = np.unique(points[:, 1:], axis=0, return_inverse=True)
    yz += np.array([3.14159e-9, -2.71828e-9])
    xs = np.unique(points[:, 0])
    winding = np.zeros((len(yz), len(xs)), dtype=int)
    for triangle, normal in zip(triangles, normals):
        if abs(normal[0]) < 1e-8:
            continue
        a, b, c = triangle[:, 1:]
        u, v = b - a, c - a
        relative = yz - a
        det = u[0] * v[1] - u[1] * v[0]
        s = (relative[:, 0] * v[1] - relative[:, 1] * v[0]) / det
        t = (u[0] * relative[:, 1] - u[1] * relative[:, 0]) / det
        hit = (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
        if hit.any():
            intersection_x = (triangle[0, 0] + s[hit] * (triangle[1, 0] - triangle[0, 0])
                              + t[hit] * (triangle[2, 0] - triangle[0, 0]))
            winding[hit] += int(np.sign(normal[0])) * (intersection_x[:, None] > xs)
    return (winding[lines, np.searchsorted(xs, points[:, 0])] > 0) | (distance <= SURFACE_TOLERANCE_MM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stl", type=Path, default=ROOT / "data/raw" / FILENAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/design_geometry.csv")
    args = parser.parse_args()
    triangles, normals = read_design(args.stl)
    if not (np.allclose(triangles.min(axis=(0, 1)), [0, 0, 0])
            and np.allclose(triangles.max(axis=(0, 1)), [9, 5, 5])):
        raise ValueError("STL is outside the expected local build frame")
    indices = np.indices((36, 20, 20)).reshape(3, -1).T
    centers = (indices + 0.5) * 0.25
    all_distances = surface_distance(centers, triangles)
    downskin = (normals[:, 2] < -1e-7) & (triangles[:, :, 2].max(axis=1) > SURFACE_TOLERANCE_MM)
    result = pd.DataFrame(indices, columns=["ix", "iy", "iz"])
    result["design_inside"] = design_membership(centers, triangles, normals, all_distances)
    result["design_surface_distance_mm"] = all_distances
    result["design_downskin_distance_mm"] = surface_distance(centers, triangles[downskin])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.10g")
    print(f"{len(result)} cells; {result.design_inside.sum()} inside; {downskin.sum()} downward facets above plate")


if __name__ == "__main__":
    main()
