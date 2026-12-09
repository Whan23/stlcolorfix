"""Client for the AI paint server (paint_server/server.py on a GPU machine)."""

from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import trimesh

from .textured import transfer_colours


def _multipart(fields: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, (filename, data) in fields.items():
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                f"filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n").encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def request_texture(server: str, mesh_path: str | Path, image_bytes: bytes, image_name: str,
                    out_path: str | Path, token: str | None = None, timeout: float = 1800) -> Path:
    """Send the (original, unsubdivided) mesh and picture; save the textured GLB."""
    mesh_path = Path(mesh_path)
    body, ctype = _multipart({
        "mesh": (mesh_path.name, mesh_path.read_bytes()),
        "image": (image_name, image_bytes),
    })
    req = urllib.request.Request(server.rstrip("/") + "/paint", data=body, method="POST",
                                 headers={"Content-Type": ctype})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            Path(out_path).write_bytes(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"paint server: {e.code} {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"can't reach the paint server at {server}: {e.reason}. "
                           "Is it running, and is the SSH tunnel open?") from None
    return Path(out_path)


def ai_colours(mesh: trimesh.Trimesh, original_mesh_path: str | Path, image_bytes: bytes,
               image_name: str, server: str, workdir: str | Path,
               token: str | None = None) -> tuple[np.ndarray, np.ndarray, Path]:
    glb = request_texture(server, original_mesh_path, image_bytes, image_name,
                          Path(workdir) / "ai_textured.glb", token=token)
    rgb, known = transfer_colours(mesh, glb)
    return rgb, known, glb
