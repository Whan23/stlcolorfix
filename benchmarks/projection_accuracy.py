"""Measure how accurately picture projection recovers known colours.

Builds a test figure with known ground-truth filament colours, renders
orthographic "photos" of it (flat-colour and shaded), runs the projection
pipeline on the uncoloured mesh, and reports the share of surface area that
got the right filament: overall, on areas the pictures show, and on hidden areas.

    python benchmarks/projection_accuracy.py
"""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image

from stlcolorfix.pipeline import Options, prepare_mesh, quantise
from stlcolorfix.sources.projection import VIEWS, ViewImage, project_views

GT_PALETTE = np.array([[240, 200, 40],   # 0 yellow head
                       [20, 20, 20],     # 1 black eyes
                       [200, 30, 30],    # 2 red body
                       [245, 245, 245],  # 3 white belly (front only)
                       [30, 70, 200]])   # 4 blue back stripe (back only)


def figure() -> tuple[trimesh.Trimesh, np.ndarray]:
    body = trimesh.creation.capsule(height=30, radius=15, count=[48, 48])           # z -30..30 (approx)
    head = trimesh.creation.icosphere(subdivisions=4, radius=12)
    head.apply_translation((0, 0, 42))
    arm_l = trimesh.creation.cylinder(4, 30, transform=trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    arm_l.apply_translation((-25, 0, 10))
    arm_r = arm_l.copy()
    arm_r.apply_translation((50, 0, 0))
    mesh = trimesh.util.concatenate([body, head, arm_l, arm_r])
    mesh = prepare_mesh(mesh, Options(max_edge=1.0))
    c = mesh.triangles_center
    gt = np.full(len(c), 2)
    gt[c[:, 2] > 31] = 0
    eye = lambda x: (c[:, 2] > 42) & (c[:, 2] < 48) & (np.abs(c[:, 0] - x) < 3) & (c[:, 1] < -8)
    gt[eye(-5) | eye(5)] = 1
    gt[(c[:, 2] < 31) & (c[:, 2] > -15) & (np.abs(c[:, 0]) < 8) & (c[:, 1] < -10)] = 3
    gt[(c[:, 2] < 25) & (c[:, 2] > -25) & (np.abs(c[:, 0]) < 4) & (c[:, 1] > 10)] = 4
    return mesh, gt


def render(mesh: trimesh.Trimesh, face_rgb: np.ndarray, view: str, shaded: bool, px: int = 900) -> Image.Image:
    """Orthographic z-buffer render by dense surface splatting, white background."""
    d, r, u = (np.array(a, float) for a in VIEWS[view])
    pts, fi = trimesh.sample.sample_surface(mesh, 8_000_000, seed=0)
    col = face_rgb[fi].astype(float)
    if shaded:
        light = -d + np.array([0.3, 0, 0.5])
        light /= np.linalg.norm(light)
        lam = np.clip(mesh.face_normals[fi] @ light, 0, 1)
        col = col * (0.35 + 0.65 * lam)[:, None]
    pr, pu, depth = pts @ r, pts @ u, pts @ d
    span = max(pr.max() - pr.min(), pu.max() - pu.min()) * 1.1
    s = px / span
    x = ((pr - (pr.min() + pr.max()) / 2) * s + px / 2).astype(int)
    y = (px / 2 - (pu - (pu.min() + pu.max()) / 2) * s).astype(int)
    ok = (x >= 0) & (x < px) & (y >= 0) & (y < px)
    key = y[ok] * px + x[ok]
    order = np.lexsort((depth[ok], key))  # nearest first per pixel
    k, first = np.unique(key[order], return_index=True)
    img = np.full((px * px, 3), 255.0)
    img[k] = col[ok][order][first]
    return Image.fromarray(img.reshape(px, px, 3).astype(np.uint8))


def run(views: list[str], shaded: bool, known_filaments: bool = False) -> dict:
    mesh, gt = figure()
    pics = [ViewImage(render(mesh, GT_PALETTE[gt], v, shaded), view=v, fit="stretch") for v in views]
    rgb, known = project_views(mesh, pics)
    from stlcolorfix.colour import to_hex
    opts = Options(max_edge=1.0, n_colours=5,
                   palette=[to_hex(c) for c in GT_PALETTE] if known_filaments else None)
    res = quantise(mesh, rgb, opts)
    # map each found filament to the nearest true colour
    from stlcolorfix.colour import assign_nearest
    to_gt = assign_nearest(res.palette_rgb, GT_PALETTE)
    pred = to_gt[res.labels]
    a = mesh.area_faces
    ok = pred == gt
    acc = lambda m: float((a[m] * ok[m]).sum() / a[m].sum()) if m.any() else float("nan")
    return {"views": "+".join(views), "shaded": shaded, "overall": acc(np.ones_like(ok)),
            "seen": acc(known), "hidden": acc(~known), "seen_share": float(a[known].sum() / a.sum()),
            "palette": res.palette_hex}


if __name__ == "__main__":
    for views in (["front"], ["front", "back"], ["front", "back", "left", "right"]):
        for shaded, known in ((False, False), (True, False), (True, True)):
            r = run(views, shaded, known)
            label = ("shaded" if shaded else "flat  ") + (" +filaments" if known else "           ")
            print(f"{r['views']:<22} {label}  correct overall {r['overall']:.1%}  "
                  f"in pictures {r['seen']:.1%}  hidden {r['hidden']:.1%}  "
                  f"(pictures cover {r['seen_share']:.0%})  filaments {r['palette']}")
