"""Mesh loading, subdivision and per-face label clean-up."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path}: no triangles found")
    mesh.merge_vertices()
    return mesh


def subdivide(mesh: trimesh.Trimesh, max_edge: float, max_faces: int = 2_000_000) -> trimesh.Trimesh:
    """Split triangles until no edge is longer than ``max_edge`` (mm).

    Colour resolution on the print equals roughly this edge length.
    Grows ``max_edge`` if the result would exceed ``max_faces``.
    """
    if max_edge <= 0:
        return mesh
    area = mesh.area
    # an equilateral triangle with edge e has area ~0.433 e^2; subdivision
    # produces roughly that, so estimate face count up front.
    est = area / (0.433 * max_edge ** 2 / 2)
    if est > max_faces:
        max_edge *= float(np.sqrt(est / max_faces))
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=max_edge, max_iter=20)
    out = trimesh.Trimesh(v, f, process=True)
    out.merge_vertices()
    return out


def face_adjacency_matrix(mesh: trimesh.Trimesh) -> sparse.csr_matrix:
    adj = mesh.face_adjacency
    n = len(mesh.faces)
    data = np.ones(len(adj) * 2)
    rows = np.concatenate([adj[:, 0], adj[:, 1]])
    cols = np.concatenate([adj[:, 1], adj[:, 0]])
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def majority_smooth(mesh: trimesh.Trimesh, labels: np.ndarray, n_labels: int,
                    iterations: int = 2) -> np.ndarray:
    """Area-weighted majority filter over edge-adjacent faces (removes speckle)."""
    if iterations <= 0:
        return labels
    A = face_adjacency_matrix(mesh)
    A = A + sparse.identity(A.shape[0], format="csr")
    area = mesh.area_faces
    labels = labels.copy()
    for _ in range(iterations):
        onehot = sparse.csr_matrix((area, (np.arange(len(labels)), labels)),
                                   shape=(len(labels), n_labels))
        votes = (A @ onehot).toarray()
        new = votes.argmax(1)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def merge_small_islands(mesh: trimesh.Trimesh, labels: np.ndarray, min_area: float,
                        max_passes: int = 5) -> np.ndarray:
    """Recolour connected same-colour regions smaller than ``min_area`` mm^2
    to the colour they share the longest border with."""
    if min_area <= 0:
        return labels
    labels = labels.copy()
    adj = mesh.face_adjacency
    edge_len = np.linalg.norm(np.diff(mesh.vertices[mesh.face_adjacency_edges], axis=1)[:, 0], axis=1)
    area = mesh.area_faces
    n = len(labels)
    for _ in range(max_passes):
        same = labels[adj[:, 0]] == labels[adj[:, 1]]
        a = adj[same]
        g = sparse.csr_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        ncomp, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=area, minlength=ncomp)
        small = comp_area < min_area
        if not small[comp].any():
            break
        # border length between each small component and neighbouring labels
        cross = ~same
        ca, cb = comp[adj[cross, 0]], comp[adj[cross, 1]]
        la, lb = labels[adj[cross, 0]], labels[adj[cross, 1]]
        el = edge_len[cross]
        src = np.concatenate([ca, cb])
        dst_label = np.concatenate([lb, la])
        w = np.concatenate([el, el])
        sel = small[src]
        if not sel.any():
            break
        nl = labels.max() + 1
        key = src[sel] * nl + dst_label[sel]
        uk, inv = np.unique(key, return_inverse=True)
        tot = np.bincount(inv.ravel(), weights=w[sel])
        comps = uk // nl
        labs = uk % nl
        order = np.lexsort((-tot, comps))
        comps, labs = comps[order], labs[order]
        first = np.r_[True, comps[1:] != comps[:-1]]
        target = np.full(ncomp, -1)
        # process smallest islands first so they merge into real regions
        target[comps[first]] = labs[first]
        changed = small & (target >= 0)
        if not changed.any():
            break
        face_sel = changed[comp]
        labels[face_sel] = target[comp[face_sel]]
    return labels
