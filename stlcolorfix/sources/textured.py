"""Transfer colours from a textured model (e.g. a Meshy OBJ/GLB export) onto the STL.

The textured model may be rotated (GLB is Y-up), rescaled and re-centred
relative to the STL, so we try the 24 axis-aligned orientations, match
bounding boxes, pick the best fit and refine with ICP.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


def _axis_rotations() -> list[np.ndarray]:
    # identity and the usual Y-up -> Z-up conversion first, so they win ties
    # on symmetric shapes
    mats = [np.eye(3), np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                m[i, p] = s
            if np.isclose(np.linalg.det(m), 1) and not any(np.array_equal(m, x) for x in mats):
                mats.append(m)
    return mats


def _face_colours_sampler(geom: trimesh.Trimesh):
    """Return f(face_idx, bary) -> RGB for a mesh with texture / vertex / face colours."""
    vis = geom.visual
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None:
        mat = vis.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        factor = None
        if img is None:
            factor = getattr(mat, "baseColorFactor", None)
            if factor is None:
                factor = getattr(mat, "main_color", None)
        if img is not None:
            tex = np.asarray(img.convert("RGB")).astype(float)
            th, tw = tex.shape[:2]
            uv = np.asarray(vis.uv, dtype=float)

            def f(fi, bary):
                fuv = uv[geom.faces[fi]]
                p = (fuv * bary[:, :, None]).sum(1)
                x = np.mod(p[:, 0], 1.0) * (tw - 1)
                y = (1 - np.mod(p[:, 1], 1.0)) * (th - 1)
                return tex[np.round(y).astype(int), np.round(x).astype(int)]
            return f
        if factor is not None:
            c = np.asarray(factor, float)[:3]
            c = c * 255 if c.max() <= 1 else c
            return lambda fi, bary: np.tile(c, (len(fi), 1))
    if vis.kind == "vertex":
        vc = np.asarray(vis.vertex_colors, float)[:, :3]
        return lambda fi, bary: (vc[geom.faces[fi]] * bary[:, :, None]).sum(1)
    if vis.kind == "face":
        fc = np.asarray(vis.face_colors, float)[:, :3]
        return lambda fi, bary: fc[fi]
    return None


def load_coloured_points(path: str | Path, n_points: int = 1_500_000) -> tuple[np.ndarray, np.ndarray]:
    """Sample (points, rgb) densely over the surface of a coloured model."""
    scene = trimesh.load(str(path), process=False)
    geoms = scene.dump() if isinstance(scene, trimesh.Scene) else [scene]
    geoms = [g for g in geoms if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not geoms:
        raise ValueError(f"{path}: no meshes found")
    total = sum(g.area for g in geoms)
    pts, cols = [], []
    for g in geoms:
        sampler = _face_colours_sampler(g)
        if sampler is None:
            continue
        k = max(1000, int(n_points * g.area / total))
        p, fi = trimesh.sample.sample_surface(g, k, seed=0)
        bary = trimesh.triangles.points_to_barycentric(g.triangles[fi], p)
        pts.append(p)
        cols.append(sampler(fi, bary))
    if not pts:
        raise ValueError(f"{path}: model has no colours or texture")
    return np.concatenate(pts), np.concatenate(cols)


def align_points(src: np.ndarray, target_mesh: trimesh.Trimesh, icp: bool = True) -> np.ndarray:
    """Move ``src`` points onto ``target_mesh``; returns transformed points."""
    tgt, _ = trimesh.sample.sample_surface(target_mesh, 20000, seed=1)
    tgt_tree = cKDTree(tgt)
    rng = np.random.default_rng(0)
    sub = src[rng.choice(len(src), min(20000, len(src)), replace=False)]
    t_lo, t_hi = tgt.min(0), tgt.max(0)
    best = (np.inf, None)
    for R in _axis_rotations():
        p = sub @ R.T
        lo, hi = p.min(0), p.max(0)
        s = np.median((t_hi - t_lo) / np.maximum(hi - lo, 1e-9))
        p = (p - (lo + hi) / 2) * s + (t_lo + t_hi) / 2
        d1, _ = tgt_tree.query(p)
        d2, _ = cKDTree(p).query(tgt)
        score = d1.mean() + d2.mean()
        if score < best[0] * 0.98:
            best = (score, (R, s, (lo + hi) / 2, (t_lo + t_hi) / 2))
    R, s, c_src, c_tgt = best[1]
    out = (src @ R.T - c_src) * s + c_tgt
    if icp:
        sub_out = (sub @ R.T - c_src) * s + c_tgt
        try:
            M, _, _ = trimesh.registration.icp(sub_out, tgt, max_iterations=30, scale=True)
            out = trimesh.transform_points(out, M)
        except Exception:  # pragma: no cover - ICP is a refinement only
            pass
    return out


def transfer_colours(mesh: trimesh.Trimesh, coloured_path: str | Path, align: bool = True,
                     k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    pts, cols = load_coloured_points(coloured_path)
    if align:
        pts = align_points(pts, mesh)
    tree = cKDTree(pts)
    d, idx = tree.query(mesh.triangles_center, k=k)
    w = 1.0 / np.maximum(d, 1e-6)
    rgb = (cols[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    return rgb, np.ones(len(rgb), bool)
