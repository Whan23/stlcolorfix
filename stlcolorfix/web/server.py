"""Local web app: python -m stlcolorfix.web  (opens http://127.0.0.1:8765)."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import threading
import uuid
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from ..pipeline import Options, prepare_mesh, quantise

STATIC = Path(__file__).parent / "static"
WORK = Path(tempfile.gettempdir()) / "stlcolorfix"
app = FastAPI(title="stlcolorfix")
_lock = threading.Lock()
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.post("/api/process")
async def process(
    model: UploadFile = File(...),
    images: list[UploadFile] = File(default=[]),
    views: str = Form("[]"),            # JSON list, one per image: {"view": "front", "mirror": false}
    textured: UploadFile | None = File(default=None),
    ai_image: UploadFile | None = File(default=None),
    ai_server: str = Form("http://127.0.0.1:8188"),
    ai_token: str = Form(""),
    n_colours: int = Form(4),
    palette: str = Form(""),
    resolution: float = Form(0.8),
    min_island: float = Form(4.0),
    smooth: int = Form(2),
    fit: str = Form("stretch"),
):
    job = uuid.uuid4().hex[:12]
    d = WORK / job
    d.mkdir(parents=True, exist_ok=True)
    model_name = Path(model.filename or "model.stl").name
    model_path = d / model_name
    model_path.write_bytes(await model.read())
    opts = Options(max_edge=resolution, n_colours=n_colours,
                   palette=[c.strip() for c in palette.split(",") if c.strip()] or None,
                   smooth_iterations=smooth, min_island_area=min_island)
    try:
        with _lock:  # one heavy job at a time
            mesh = prepare_mesh(model_path, opts)
            if ai_image is not None and ai_image.filename:
                from ..sources.ai_paint import ai_colours
                rgb, _, _ = ai_colours(mesh, model_path, await ai_image.read(),
                                       Path(ai_image.filename).name, ai_server, d,
                                       token=ai_token or None)
                seen = 1.0
            elif textured is not None and textured.filename:
                from ..sources.textured import transfer_colours
                tp = d / Path(textured.filename).name
                tp.write_bytes(await textured.read())
                rgb, _ = transfer_colours(mesh, tp)
                seen = 1.0
            else:
                if not images:
                    raise HTTPException(400, "Add at least one picture or a textured model.")
                from ..sources.projection import ViewImage, project_views
                vlist = json.loads(views or "[]")
                vis = []
                for i, up in enumerate(images):
                    meta = vlist[i] if i < len(vlist) else {}
                    img = Image.open(io.BytesIO(await up.read()))
                    img.load()
                    vis.append(ViewImage(img, view=meta.get("view", "front"),
                                         mirror=bool(meta.get("mirror")), fit=fit))
                rgb, known = project_views(mesh, vis)
                seen = float(known.mean())
            res = quantise(mesh, rgb, opts)
            stem = Path(model_name).stem
            res.save_3mf(d / f"{stem}_colour.3mf", name=stem)
            res.preview_mesh().export(d / "preview.glb")
    except HTTPException:
        raise
    except Exception as e:  # surface the reason in the UI
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    return {
        "job": job,
        "palette": res.palette_hex,
        "area": res.stats["area_mm2_per_filament"],
        "faces": res.stats["faces"],
        "seen": seen,
        "preview": f"/api/jobs/{job}/preview.glb",
        "textured": f"/api/jobs/{job}/ai_textured.glb" if (d / "ai_textured.glb").exists() else None,
        "download": f"/api/jobs/{job}/{stem}_colour.3mf",
    }


@app.get("/api/jobs/{job}/{name}")
def job_file(job: str, name: str):
    if not job.isalnum():
        raise HTTPException(404)
    p = (WORK / job / name).resolve()
    if not str(p).startswith(str(WORK.resolve())) or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, filename=name)


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="stlcolorfix-app")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    shutil.rmtree(WORK, ignore_errors=True)
    url = f"http://127.0.0.1:{a.port}"
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"stlcolorfix running at {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
