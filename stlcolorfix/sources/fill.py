from __future__ import annotations

import numpy as np
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree

from ..meshops import face_adjacency_matrix


def fill_unknown(mesh: trimesh.Trimesh, colours: np.ndarray, known: np.ndarray,
                 max_iter: int = 10_000) -> np.ndarray:
    """Give faces without a colour the colour of the nearest coloured surface,
    spreading across the mesh surface (so colour doesn't jump through thin walls)."""
    colours = colours.astype(float).copy()
    known = known.copy()
    if known.all():
        return colours
    if not known.any():
        colours[:] = 200.0
        return colours
    A = face_adjacency_matrix(mesh)
    for _ in range(max_iter):
        k = known.astype(float)
        cnt = A @ k
        frontier = (~known) & (cnt > 0)
        if not frontier.any():
            break
        sums = A @ (colours * k[:, None])
        colours[frontier] = sums[frontier] / cnt[frontier, None]
        known = known | frontier
    if not known.all():  # disconnected shells: nearest in space
        c = mesh.triangles_center
        tree = cKDTree(c[known])
        _, idx = tree.query(c[~known])
        colours[~known] = colours[known][idx]
    return colours
