"""Colour maths: sRGB <-> CIELAB, palette extraction and snapping."""

from __future__ import annotations

from typing import Sequence

import numpy as np

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def parse_hex(c: str) -> np.ndarray:
    c = c.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) not in (6, 8):
        raise ValueError(f"bad colour {c!r}")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def to_hex(rgb: Sequence[float]) -> str:
    r, g, b = (int(round(min(255, max(0, v)))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """``rgb`` in 0..255, shape (..., 3) -> CIELAB (D65)."""
    c = np.asarray(rgb, dtype=float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    eps = 216 / 24389
    f = np.where(xyz > eps, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=float)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > eps, f ** 3, (116 * f - 16) / kappa) * _WHITE
    lin = xyz @ np.linalg.inv(_M).T
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(c * 255, 0, 255)


# Lightness counts for less than hue/chroma when grouping colours: in photos the
# same paint shows up lighter or darker depending on the light.
L_WEIGHT = 0.5


def _wlab(rgb: np.ndarray) -> np.ndarray:
    lab = rgb_to_lab(rgb)
    lab[..., 0] *= L_WEIGHT
    return lab


def kmeans_palette(colours_rgb: np.ndarray, k: int, weights: np.ndarray | None = None,
                   iters: int = 40, seed: int = 0, merge_distance: float = 15.0) -> np.ndarray:
    """Weighted k-means in (lightness-weighted) Lab. Returns (k', 3) RGB centres, k' <= k, sorted light->dark."""
    lab = _wlab(colours_rgb)
    n = len(lab)
    if weights is None:
        weights = np.ones(n)
    weights = np.asarray(weights, dtype=float)
    # Work on unique-ish colours to keep it fast on million-face meshes.
    q = np.round(lab / 1.5).astype(np.int64)
    _, inv, = np.unique(q, axis=0, return_inverse=True)[:2]
    inv = inv.ravel()
    m = inv.max() + 1
    w_u = np.bincount(inv, weights=weights, minlength=m)
    lab_u = np.stack([np.bincount(inv, weights=weights * lab[:, i], minlength=m) for i in range(3)], 1)
    keep = w_u > 0
    lab_u = lab_u[keep] / w_u[keep, None]
    w_u = w_u[keep]
    k = min(k, len(lab_u))
    rng = np.random.default_rng(seed)

    def lloyd(c: np.ndarray) -> np.ndarray:
        for _ in range(iters):
            lbl = np.argmin(((lab_u[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
            new = c.copy()
            for j in range(len(c)):
                sel = lbl == j
                if w_u[sel].sum() > 0:
                    new[j] = (lab_u[sel] * w_u[sel, None]).sum(0) / w_u[sel].sum()
            if np.allclose(new, c, atol=1e-3):
                return new
            c = new
        return c

    def add_seeds(centres: list, n: int) -> list:
        # k-means++ style, but with weight^0.5 so small, distinct details
        # (eyes, logos) can still claim a filament
        for _ in range(n):
            d = np.min(((lab_u[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            p = d * np.sqrt(w_u)
            if p.sum() <= 0:
                break
            centres.append(lab_u[rng.choice(len(lab_u), p=p / p.sum())])
        return centres

    c = lloyd(np.array(add_seeds([lab_u[np.argmax(w_u)]], k - 1)))
    # merge near-duplicate colours (one paint split by lighting) and reuse the slot
    for _ in range(k):
        dist = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1)) + np.eye(len(c)) * 1e9
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        if dist[i, j] >= merge_distance or len(c) < 2:
            break
        keep = [x for n, x in enumerate(c) if n not in (i, j)] + [(c[i] + c[j]) / 2]
        before = len(keep)
        keep = add_seeds(keep, k - before)
        new = lloyd(np.array(keep))
        nd = np.sqrt(((new[:, None] - new[None]) ** 2).sum(-1)) + np.eye(len(new)) * 1e9
        if nd.min() >= merge_distance or len(keep) == before:
            c = new
            if nd.min() >= merge_distance:
                break
        else:
            c = lloyd(np.array(keep[:before]))  # no distinct colour left to add
    # final cleanup: drop any remaining duplicates
    out = []
    for x in c:
        if all(np.linalg.norm(x - y) >= merge_distance for y in out):
            out.append(x)
    c = lloyd(np.array(out))
    c = c[np.argsort(-c[:, 0])]
    c[:, 0] /= L_WEIGHT
    return lab_to_rgb(c)


def assign_nearest(colours_rgb: np.ndarray, palette_rgb: np.ndarray) -> np.ndarray:
    """Index of the nearest palette colour (Lab distance) for each colour."""
    a = _wlab(colours_rgb)
    p = _wlab(np.asarray(palette_rgb, dtype=float))
    out = np.empty(len(a), dtype=np.int64)
    step = 200_000
    for s in range(0, len(a), step):
        out[s:s + step] = np.argmin(((a[s:s + step, None, :] - p[None]) ** 2).sum(-1), axis=1)
    return out
