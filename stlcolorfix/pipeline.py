"""End-to-end: mesh + colour source -> filament labels -> Bambu 3MF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh

from . import meshops
from .bambu3mf import write_bambu_3mf
from .colour import assign_nearest, kmeans_palette, parse_hex, to_hex


@dataclass
class Options:
    max_edge: float = 0.8              # mm, colour resolution
    n_colours: int = 4                 # used when no fixed palette is given
    palette: Sequence[str] | None = None  # your loaded filaments, e.g. ["#FFFFFF", "#000000"]
    smooth_iterations: int = 2
    min_island_area: float = 4.0       # mm^2; smaller specks merge into neighbours
    max_faces: int = 2_000_000


@dataclass
class Result:
    mesh: trimesh.Trimesh
    face_rgb: np.ndarray
    labels: np.ndarray
    palette_rgb: np.ndarray
    stats: dict = field(default_factory=dict)

    @property
    def palette_hex(self) -> list[str]:
        return [to_hex(c) for c in self.palette_rgb]

    def preview_mesh(self) -> trimesh.Trimesh:
        m = self.mesh.copy()
        m.unmerge_vertices()  # hard colour edges: no blending across faces
        cols = np.concatenate([self.palette_rgb[self.labels], np.full((len(self.labels), 1), 255)], 1)
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=cols.astype(np.uint8))
        return m

    def save_3mf(self, path: str | Path, name: str = "colored") -> Path:
        return write_bambu_3mf(path, self.mesh.vertices, self.mesh.faces, self.labels,
                               self.palette_hex, name=name)


def prepare_mesh(path_or_mesh, opts: Options) -> trimesh.Trimesh:
    mesh = path_or_mesh if isinstance(path_or_mesh, trimesh.Trimesh) else meshops.load_mesh(path_or_mesh)
    return meshops.subdivide(mesh, opts.max_edge, opts.max_faces)


def quantise(mesh: trimesh.Trimesh, face_rgb: np.ndarray, opts: Options) -> Result:
    area = mesh.area_faces
    if opts.palette:
        pal = np.array([parse_hex(c) for c in opts.palette])
    else:
        pal = kmeans_palette(face_rgb, opts.n_colours, weights=area)
    labels = assign_nearest(face_rgb, pal)
    labels = meshops.majority_smooth(mesh, labels, len(pal), opts.smooth_iterations)
    labels = meshops.merge_small_islands(mesh, labels, opts.min_island_area)
    if not opts.palette:
        # drop palette entries that ended up unused and renumber
        used = np.unique(labels)
        remap = np.full(len(pal), -1)
        remap[used] = np.arange(len(used))
        pal, labels = pal[used], remap[labels]
    stats = {
        "faces": int(len(mesh.faces)),
        "area_mm2_per_filament": np.bincount(labels, weights=area, minlength=len(pal)).round(1).tolist(),
    }
    return Result(mesh, face_rgb, labels, pal, stats)
