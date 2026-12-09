"""Project one or more reference pictures onto the mesh (orthographic views).

The model is assumed Z-up (STL / Bambu convention). For each view the
model's silhouette bounding box is fitted to the subject in the picture
(found from the alpha channel or by removing a plain background).
Each face takes its colour from the view that sees it most head-on; faces
no picture can see are filled from their neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from ..colour import rgb_to_lab
from .fill import fill_unknown

# view name -> (camera look direction, image-right axis, image-up axis)
VIEWS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "front":  ((0, 1, 0),  (1, 0, 0),  (0, 0, 1)),
    "back":   ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
    "left":   ((1, 0, 0),  (0, -1, 0), (0, 0, 1)),
    "right":  ((-1, 0, 0), (0, 1, 0),  (0, 0, 1)),
    "top":    ((0, 0, -1), (1, 0, 0),  (0, 1, 0)),
    "bottom": ((0, 0, 1),  (1, 0, 0),  (0, -1, 0)),
}


@dataclass
class ViewImage:
    image: Image.Image
    view: str = "front"
    mirror: bool = False          # flip picture left/right before projecting
    fit: str = "stretch"          # "stretch" or "contain"
    offset: tuple[float, float] = (0.0, 0.0)  # fraction of subject box (x right, y up)
    scale: float = 1.0
    bg_tolerance: float = 12.0    # Lab distance treated as background
    fix_shading: bool = True      # compensate for lighting/shadows in photos
    extra: dict = field(default_factory=dict)


def remove_shading(rgb: np.ndarray, normals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Undo lighting in photographed colours.

    Fits log-luminance as a linear function of the surface normal (a first-order
    lighting model) with a robust re-weighted least squares, then divides it out,
    so the same paint gets the same colour on lit and shaded sides.
    """
    if len(rgb) < 50:
        return rgb
    c = np.clip(rgb / 255.0, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    y = np.log(lum + 0.02)
    X = np.concatenate([np.ones((len(y), 1)), normals], 1)
    w = weights.astype(float).copy()
    beta = np.zeros(4)
    for _ in range(4):
        sw = np.sqrt(w)[:, None]
        beta, *_ = np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)
        r = y - X @ beta
        scale = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = weights / (1 + (r / (2 * scale)) ** 2)  # Cauchy-style down-weighting of albedo changes
    shade = X[:, 1:] @ beta[1:]
    # brightly lit faces keep their colour; shadowed ones are brightened
    order = np.argsort(shade)
    cw = np.cumsum(weights[order]) / weights.sum()
    shade -= shade[order][np.searchsorted(cw, 0.8)]
    factor = np.clip(np.exp(shade), 0.4, 2.5)
    lin = np.clip(lin / factor[:, None], 0, 1)
    out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return out * 255.0


def subject_mask(img: Image.Image, bg_tolerance: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb uint8 HxWx3, foreground mask HxW)."""
    rgba = np.asarray(img.convert("RGBA"))
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    if (alpha < 250).mean() > 0.01:
        return rgb, alpha > 127
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
    bg = np.median(border, axis=0)
    border_lab = rgb_to_lab(border)
    # only treat the border as background if it is fairly uniform
    if np.median(np.linalg.norm(border_lab - rgb_to_lab(bg), axis=1)) > bg_tolerance:
        return rgb, np.ones(rgb.shape[:2], bool)
    d = np.linalg.norm(rgb_to_lab(rgb.astype(float)) - rgb_to_lab(bg), axis=-1)
    # background = background-coloured pixels connected to the picture's border,
    # so a white part of a white-background object stays part of the object
    lab, _ = ndimage.label(d <= bg_tolerance)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    mask = ~np.isin(lab, edge[edge > 0])
    if mask.mean() < 0.01:
        mask[:] = True
    return rgb, mask


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return xs.min(), xs.max(), ys.min(), ys.max()


def _splat_depth(px: np.ndarray, py: np.ndarray, depth: np.ndarray, w: int, h: int) -> np.ndarray:
    buf = np.full(h * w, np.inf)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    np.minimum.at(buf, (py[ok] * w + px[ok]), depth[ok])
    return buf.reshape(h, w)


def project_views(mesh: trimesh.Trimesh, views: list[ViewImage], resolution: float | None = None,
                  min_facing: float = 0.15, fill: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face RGB (n,3) and mask of faces coloured directly by a picture."""
    n = len(mesh.faces)
    centres = mesh.triangles_center
    normals = mesh.face_normals
    best = np.full(n, -np.inf)
    out = np.zeros((n, 3))
    if resolution is None:
        resolution = float(np.sqrt(np.median(mesh.area_faces))) * 1.5
    # surface sample points for the depth buffer (vertices + centres + edge midpoints)
    tri = mesh.triangles
    samples = np.concatenate([mesh.vertices, centres, (tri[:, 0] + tri[:, 1]) / 2,
                              (tri[:, 1] + tri[:, 2]) / 2, (tri[:, 2] + tri[:, 0]) / 2])

    for v in views:
        if v.view not in VIEWS:
            raise ValueError(f"unknown view {v.view!r}; use one of {sorted(VIEWS)}")
        d, r, u = (np.array(a, float) for a in VIEWS[v.view])
        img = v.image.transpose(Image.FLIP_LEFT_RIGHT) if v.mirror else v.image
        rgb, mask = subject_mask(img, v.bg_tolerance)
        H, W = mask.shape
        x0, x1, y0, y1 = _bbox(mask)

        # model coordinates in the view plane
        mr, mu = mesh.vertices @ r, mesh.vertices @ u
        rmin, rmax, umin, umax = mr.min(), mr.max(), mu.min(), mu.max()
        sw, sh = (x1 - x0 + 1), (y1 - y0 + 1)
        sx = sw / max(rmax - rmin, 1e-9)
        sy = sh / max(umax - umin, 1e-9)
        if v.fit == "contain":
            sx = sy = min(sx, sy)
        sx *= v.scale
        sy *= v.scale
        cx = (x0 + x1) / 2 + v.offset[0] * sw
        cy = (y0 + y1) / 2 - v.offset[1] * sh
        rc, uc = (rmin + rmax) / 2, (umin + umax) / 2

        def to_px(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return cx + (p @ r - rc) * sx, cy - (p @ u - uc) * sy

        # visibility via a coarse depth buffer in model units
        gx = max(8, int(np.ceil((rmax - rmin) / resolution)) + 1)
        gy = max(8, int(np.ceil((umax - umin) / resolution)) + 1)

        def to_grid(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (np.floor((p @ r - rmin) / resolution).astype(np.int64),
                    np.floor((umax - p @ u) / resolution).astype(np.int64))

        sgx, sgy = to_grid(samples)
        dbuf = _splat_depth(sgx, sgy, samples @ d, gx, gy)
        # be lenient: a face is visible if it's near the closest surface in its cell
        # or in any 8-neighbour cell (handles faces straddling cell borders)
        padded = np.pad(dbuf, 1, constant_values=np.inf)
        neigh = np.min(np.stack([padded[1 + dy:gy + 1 + dy, 1 + dx:gx + 1 + dx]
                                 for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), axis=0)
        cgx, cgy = to_grid(centres)
        cgx = np.clip(cgx, 0, gx - 1)
        cgy = np.clip(cgy, 0, gy - 1)
        facing = -(normals @ d)
        # on a sloped surface the nearest depth in a 3x3 cell neighbourhood is
        # legitimately closer than the face itself, by up to ~2 cells * slope
        slope = np.sqrt(np.clip(1 - facing ** 2, 0, 1)) / np.maximum(facing, 0.1)
        tol = resolution * (1.5 + 2.0 * slope)
        visible = (centres @ d) <= neigh[cgy, cgx] + tol
        visible &= facing > min_facing

        px, py = to_px(centres)
        ix = np.clip(np.round(px).astype(np.int64), 0, W - 1)
        iy = np.clip(np.round(py).astype(np.int64), 0, H - 1)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H) & mask[iy, ix]
        cand = visible & inside & (facing > best)
        # small box average (≈ one face footprint) to reduce photo noise
        k = max(1, int(round(resolution * min(sx, sy) / 2)))
        col = _box_sample(rgb, mask, ix[cand], iy[cand], k)
        if v.fix_shading:
            col = remove_shading(col, normals[cand], mesh.area_faces[cand])
        out[cand] = col
        best[cand] = facing[cand]

    known = np.isfinite(best)
    if fill:
        out = fill_unknown(mesh, out, known)
    return out, known


def _box_sample(rgb: np.ndarray, mask: np.ndarray, ix: np.ndarray, iy: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(ix) == 0:
        return rgb[iy, ix].astype(float)
    H, W = mask.shape
    m = mask.astype(float)
    c = rgb.astype(float) * m[..., None]
    # summed-area tables
    S = np.pad(c.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    M = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    xa, xb = np.clip(ix - k, 0, W), np.clip(ix + k + 1, 0, W)
    ya, yb = np.clip(iy - k, 0, H), np.clip(iy + k + 1, 0, H)
    tot = S[yb, xb] - S[ya, xb] - S[yb, xa] + S[ya, xa]
    cnt = M[yb, xb] - M[ya, xb] - M[yb, xa] + M[ya, xa]
    res = tot / np.maximum(cnt, 1)[:, None]
    zero = cnt == 0
    res[zero] = rgb[iy[zero], ix[zero]]
    return res
