"""AI paint server: textures an uncoloured mesh from a reference picture.

Runs on a GPU machine (AMD Instinct/Radeon with ROCm, or NVIDIA) next to a
checkout of https://github.com/TwelveNights/Hunyuan3D-2.1-rocm (a ROCm port of
Tencent's Hunyuan3D-2.1 paint model). The stlcolorfix app sends it the STL and
the picture and gets back a textured GLB, which it turns into filament colours.

    HY3D_DIR=~/Hunyuan3D-2.1-rocm python server.py --port 8188

By default it only listens on 127.0.0.1: reach it from your PC with an SSH
tunnel (ssh -L 8188:127.0.0.1:8188 user@gpu-machine). If you expose it with
--host 0.0.0.0, set PAINT_TOKEN so only your app can use it.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import trimesh
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

HY3D_DIR = Path(os.environ.get("HY3D_DIR", Path.home() / "Hunyuan3D-2.1-rocm")).expanduser()
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
sys.path[:0] = [str(HY3D_DIR), str(HY3D_DIR / "hy3dshape"), str(HY3D_DIR / "hy3dpaint")]

app = FastAPI(title="stlcolorfix paint server")
_lock = threading.Lock()
_pipe = None
_rembg = None
WORK = Path(tempfile.gettempdir()) / "stlcolorfix-paint"
TOKEN = os.environ.get("PAINT_TOKEN", "")
OPTS = {"views": 6, "resolution": 512}

# STL / Bambu are Z-up; Hunyuan3D works in glTF's Y-up with the front facing +Z.
# Rotate -90 deg about X: (x, y, z) -> (x, z, -y). The STL "front" (-Y) ends up at +Z.
Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


def _load_pipeline():
    global _pipe, _rembg
    if _pipe is not None:
        return _pipe
    try:
        from torchvision_fix import apply_fix
        apply_fix()
    except Exception as e:  # noqa: BLE001
        print(f"torchvision fix not applied: {e}")
    try:
        from rocm_attention import use_sage_attention
        print("SageAttention:", "on" if use_sage_attention() else "off")
    except Exception:  # noqa: BLE001
        pass
    import torch
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    from hy3dshape.rembg import BackgroundRemover

    conf = Hunyuan3DPaintConfig(OPTS["views"], OPTS["resolution"])
    conf.realesrgan_ckpt_path = str(HY3D_DIR / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = str(HY3D_DIR / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = str(HY3D_DIR / "hy3dpaint" / "hunyuanpaintpbr")
    if not os.path.exists(conf.realesrgan_ckpt_path):
        os.makedirs(os.path.dirname(conf.realesrgan_ckpt_path), exist_ok=True)
        torch.hub.download_url_to_file(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            conf.realesrgan_ckpt_path)
    _pipe = Hunyuan3DPaintPipeline(conf)
    _rembg = BackgroundRemover()
    return _pipe


@app.get("/health")
def health():
    return {"ok": True, "loaded": _pipe is not None, "hy3d_dir": str(HY3D_DIR)}


@app.post("/paint")
async def paint(mesh: UploadFile = File(...), image: UploadFile = File(...),
                remove_background: bool = Form(True),
                authorization: str | None = Header(default=None)):
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "bad or missing token")
    job = WORK / f"{int(time.time())}_{os.getpid()}_{threading.get_ident()}"
    job.mkdir(parents=True, exist_ok=True)

    m = trimesh.load(io.BytesIO(await mesh.read()), file_type=Path(mesh.filename or "m.stl").suffix[1:] or "stl",
                     force="mesh")
    if len(m.faces) > 300_000:  # the painter remeshes to ~40k faces anyway
        m = m.simplify_quadric_decimation(face_count=300_000)
    m.apply_transform(Z_UP_TO_Y_UP)
    mesh_path = job / "input.obj"
    m.export(mesh_path)

    img = Image.open(io.BytesIO(await image.read()))
    img.load()
    with _lock:
        pipe = _load_pipeline()
        if remove_background and (img.mode != "RGBA" or img.getextrema()[3][0] == 255):
            img = _rembg(img.convert("RGB"))
        img_path = job / "reference.png"
        img.save(img_path)
        t = time.time()
        out = pipe(mesh_path=str(mesh_path), image_path=str(img_path),
                   output_mesh_path=str(job / "textured.obj"))
        print(f"painted in {time.time() - t:.0f}s -> {out}")
    glb = Path(out).with_suffix(".glb")
    if not glb.exists():
        raise HTTPException(500, "painter produced no GLB")
    return FileResponse(glb, media_type="model/gltf-binary", filename="textured.glb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--views", type=int, default=6, help="6-9; more covers the model better but is slower")
    ap.add_argument("--resolution", type=int, default=512, choices=[512, 768])
    ap.add_argument("--preload", action="store_true", help="load the model at start instead of on first request")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost") and not TOKEN:
        sys.exit("Refusing to listen on a public address without PAINT_TOKEN set.")
    OPTS.update(views=a.views, resolution=a.resolution)
    if a.preload:
        _load_pipeline()
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
