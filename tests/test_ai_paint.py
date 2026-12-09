"""AI paint client against a fake paint server that mimics Hunyuan3D's output:
a Y-up, rescaled, UV-textured GLB."""

import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import trimesh
from PIL import Image

from stlcolorfix.pipeline import Options, prepare_mesh, quantise
from stlcolorfix.sources.ai_paint import ai_colours


def _textured_glb(stl: trimesh.Trimesh) -> bytes:
    m = prepare_mesh(stl, Options(max_edge=2.0))
    m.unmerge_vertices()
    # texture: left half (x<0) red, right half blue; UV u = normalised x
    x = m.vertices[:, 0]
    uv = np.stack([(x - x.min()) / (x.max() - x.min()) * 0.98 + 0.01, np.full(len(x), 0.5)], 1)
    tex = np.zeros((8, 64, 3), np.uint8)
    tex[:, :32] = (210, 20, 20)
    tex[:, 32:] = (20, 20, 210)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(tex))
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # Z-up -> Y-up
    m.apply_scale(1 / 30)  # normalised size
    return trimesh.Scene(m).export(file_type="glb")


def test_ai_paint_roundtrip(tmp_path):
    stl = trimesh.creation.box((30, 10, 20))
    stl = trimesh.util.concatenate([stl, trimesh.creation.cylinder(3, 8, transform=trimesh.transformations.translation_matrix((10, 0, 14)))])
    stl_path = tmp_path / "m.stl"
    stl.export(stl_path)
    glb = _textured_glb(stl)
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            body = self.rfile.read(n)
            seen["auth"] = self.headers.get("Authorization")
            seen["has_png"] = b"PNG" in body
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.send_header("Content-Length", str(len(glb)))
            self.end_headers()
            self.wfile.write(glb)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        img = io.BytesIO()
        Image.new("RGB", (8, 8)).save(img, "PNG")
        opts = Options(max_edge=1.5, n_colours=2)
        mesh = prepare_mesh(stl_path, opts)
        rgb, _, path = ai_colours(mesh, stl_path, img.getvalue(), "p.png",
                                  f"http://127.0.0.1:{srv.server_port}", tmp_path, token="t0k")
        assert path.exists()
        assert seen == {"auth": "Bearer t0k", "has_png": True}
        res = quantise(mesh, rgb, opts)
        c = mesh.triangles_center
        red = np.argmin(np.abs(res.palette_rgb - [210, 20, 20]).sum(1))
        assert (res.labels[c[:, 0] < -3] == red).mean() > 0.95
        assert (res.labels[c[:, 0] > 3] != red).mean() > 0.95
    finally:
        srv.shutdown()


def test_unreachable_server_message(tmp_path):
    import pytest
    stl_path = tmp_path / "m.stl"
    trimesh.creation.box((5, 5, 5)).export(stl_path)
    mesh = prepare_mesh(stl_path, Options(max_edge=2))
    with pytest.raises(RuntimeError, match="SSH tunnel"):
        ai_colours(mesh, stl_path, b"x", "p.png", "http://127.0.0.1:9", tmp_path)
