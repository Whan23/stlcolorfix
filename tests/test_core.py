import numpy as np
import pytest
import trimesh
from PIL import Image

from stlcolorfix.bambu3mf import decode_paint_state, encode_paint_state, read_paint
from stlcolorfix.colour import kmeans_palette, lab_to_rgb, rgb_to_lab
from stlcolorfix.pipeline import Options, prepare_mesh, quantise
from stlcolorfix.sources.projection import ViewImage, project_views


@pytest.mark.parametrize("n,code", [(1, "4"), (2, "8"), (3, "0C"), (4, "1C"), (7, "4C"), (17, "EC"), (18, "0FC")])
def test_paint_encoding_matches_bambu(n, code):
    assert encode_paint_state(n) == code
    assert decode_paint_state(code) == n


def test_lab_roundtrip():
    rgb = np.random.default_rng(0).uniform(0, 255, (100, 3))
    assert np.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=0.5)


def test_kmeans_finds_two_colours():
    cols = np.array([[255, 0, 0]] * 50 + [[0, 0, 255]] * 50, float)
    pal = kmeans_palette(cols, 2)
    assert len(pal) == 2
    assert {tuple(np.round(p)) for p in pal} == {(255, 0, 0), (0, 0, 255)}


def _half_image(left, right, size=200):
    a = np.zeros((size, size, 3), np.uint8)
    a[:, : size // 2] = left
    a[:, size // 2:] = right
    return Image.fromarray(a)


def test_front_projection_split_and_export(tmp_path):
    box = trimesh.creation.box((20, 20, 20))
    opts = Options(max_edge=2.0, n_colours=2, min_island_area=1.0)
    mesh = prepare_mesh(box, opts)
    img = _half_image((220, 30, 30), (30, 30, 220))
    rgb, known = project_views(mesh, [ViewImage(img, "front")])
    res = quantise(mesh, rgb, opts)
    assert len(res.palette_rgb) == 2
    c = mesh.triangles_center
    front = mesh.face_normals[:, 1] < -0.9
    red = np.argmin(np.abs(res.palette_rgb - [220, 30, 30]).sum(1))
    left = front & (c[:, 0] < -2)
    right = front & (c[:, 0] > 2)
    assert (res.labels[left] == red).mean() > 0.95
    assert (res.labels[right] != red).mean() > 0.95
    # back face isn't visible from the front, but gets filled
    assert not known[mesh.face_normals[:, 1] > 0.9].any()

    out = res.save_3mf(tmp_path / "o.3mf")
    v, f, fil = read_paint(out)
    assert len(f) == len(mesh.faces)
    assert np.array_equal(fil, res.labels)


def test_occluded_faces_not_coloured():
    # small box hidden behind a bigger one (seen from the front)
    big = trimesh.creation.box((20, 2, 20))
    small = trimesh.creation.box((4, 4, 4))
    small.apply_translation((0, 10, 0))
    mesh = prepare_mesh(trimesh.util.concatenate([big, small]), Options(max_edge=1.0))
    img = _half_image((255, 0, 0), (255, 0, 0))
    _, known = project_views(mesh, [ViewImage(img, "front")])
    c = mesh.triangles_center
    small_front = (c[:, 1] > 7.9) & (c[:, 1] < 8.1) & (mesh.face_normals[:, 1] < -0.9)
    assert small_front.any()
    assert not known[small_front].any()


def test_fixed_palette(tmp_path):
    box = trimesh.creation.box((10, 10, 10))
    opts = Options(max_edge=2.0, palette=["#FFFFFF", "#000000", "#FF0000"])
    mesh = prepare_mesh(box, opts)
    rgb = np.tile([[250, 10, 10]], (len(mesh.faces), 1)).astype(float)
    res = quantise(mesh, rgb, opts)
    assert (res.labels == 2).all()
    assert res.palette_hex == ["#FFFFFF", "#000000", "#FF0000"]


def test_textured_transfer_aligns_y_up(tmp_path):
    from stlcolorfix.sources.textured import transfer_colours
    # STL: Z-up tall box. Coloured copy: Y-up (GLB style), scaled x0.1, top half green.
    stl = trimesh.creation.box((10, 10, 40))
    # make it asymmetric so the orientation is unambiguous
    stl = trimesh.util.concatenate([stl, trimesh.creation.box((4, 4, 4), transform=trimesh.transformations.translation_matrix((7, 0, 15)))])
    col = prepare_mesh(stl, Options(max_edge=2.0))
    top = col.triangles_center[:, 2] > 0
    fc = np.where(top[:, None], [0, 200, 0, 255], [200, 200, 200, 255]).astype(np.uint8)
    col.visual = trimesh.visual.ColorVisuals(col, face_colors=fc)
    col.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    col.apply_scale(0.1)
    col.apply_translation((5, 5, 5))
    p = tmp_path / "c.ply"
    col.export(p)
    mesh = prepare_mesh(stl, Options(max_edge=3.0))
    rgb, _ = transfer_colours(mesh, p)
    c = mesh.triangles_center
    upper, lower = c[:, 2] > 5, c[:, 2] < -5
    assert (rgb[upper, 1] - rgb[upper, 0]).mean() > 150
    assert np.abs(rgb[lower, 1] - rgb[lower, 0]).mean() < 30


def test_white_part_on_white_background_is_kept():
    from stlcolorfix.sources.projection import subject_mask
    a = np.full((100, 100, 3), 255, np.uint8)
    a[20:80, 20:80] = (200, 30, 30)
    a[40:60, 40:60] = (250, 250, 250)  # white patch inside the red object
    rgb, mask = subject_mask(Image.fromarray(a))
    assert mask[50, 50] and mask[25, 25] and not mask[5, 5]


def test_shading_removed():
    from stlcolorfix.sources.projection import remove_shading
    rng = np.random.default_rng(0)
    n = rng.normal(size=(2000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = n[n[:, 1] < -0.15]  # faces the front camera can see
    shade = 0.4 + 0.6 * np.clip(n @ [0.3, -0.8, 0.5], 0, 1)
    rgb = np.array([200.0, 30, 30]) * shade[:, None]
    out = remove_shading(rgb, n, np.ones(len(n)))
    assert np.std(out[:, 0]) < 0.6 * np.std(rgb[:, 0])  # roughly halves lighting variation
