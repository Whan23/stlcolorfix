"""Write a 3MF that Bambu Studio (and Orca/PrusaSlicer) opens as a painted model.

Studio stores multi-material painting per triangle in a ``paint_color``
attribute. The value is the hex serialisation of Slic3r's TriangleSelector
tree (see ``TriangleSelector::serialize`` and
``FacetsAnnotation::get_triangle_as_string`` in BambuStudio). For a triangle
painted as a whole (no sub-splits), with state ``n`` (filament number, 1-based):

* bits are written LSB-first: 2 bits "split sides" (=0), then the state;
* ``n < 3``: 2 more bits of ``n``           -> one nibble ``n << 2``;
* ``n >= 3``: bits ``11`` then 4 bits of ``n-3`` (with ``1111`` prefixes for
  each extra 15);
* nibbles are emitted in reverse order, uppercase hex.

So filament 1 -> "4", 2 -> "8", 3 -> "0C", 4 -> "1C", ... 18 -> "F" + "C" ...
We subdivide the mesh before export so whole-triangle painting is enough.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np


def encode_paint_state(n: int) -> str:
    """Encode a whole-triangle paint state (1-based filament number)."""
    if n < 0:
        raise ValueError("state must be >= 0")
    if n == 0:
        return ""
    bits: list[int] = [0, 0]  # split sides = 0
    if n < 3:
        bits += [n & 1, (n >> 1) & 1]
    else:
        bits += [1, 1]
        m = n - 3
        while m >= 15:
            bits += [1, 1, 1, 1]
            m -= 15
        bits += [(m >> i) & 1 for i in range(4)]
    out = []
    for off in range(0, len(bits), 4):
        code = 0
        for i in range(3, -1, -1):
            code = (code << 1) | bits[off + i]
        out.insert(0, "0123456789ABCDEF"[code])
    return "".join(out)


def decode_paint_state(s: str) -> int:
    """Inverse of :func:`encode_paint_state` for unsplit triangles."""
    if not s:
        return 0
    bits: list[int] = []
    for ch in reversed(s):
        v = int(ch, 16)
        bits += [(v >> i) & 1 for i in range(4)]
    if bits[0] or bits[1]:
        raise ValueError("split triangles are not supported")
    if not (bits[2] and bits[3]):
        return bits[2] | (bits[3] << 1)
    n = 3
    pos = 4
    while bits[pos:pos + 4] == [1, 1, 1, 1] and pos + 8 <= len(bits):
        n += 15
        pos += 4
    return n + sum(b << i for i, b in enumerate(bits[pos:pos + 4]))


_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="png" ContentType="image/png"/>
 <Default Extension="config" ContentType="text/xml"/>
</Types>
"""

_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def _fmt(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def build_model_xml(vertices: np.ndarray, faces: np.ndarray, face_filament: np.ndarray,
                    name: str = "colored") -> str:
    """Return 3D/3dmodel.model content. ``face_filament`` is 0-based."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    face_filament = np.asarray(face_filament, dtype=np.int64)
    if len(face_filament) != len(faces):
        raise ValueError("face_filament length must match faces")
    codes = {}
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n',
        ' <metadata name="Application">stlcolorfix</metadata>\n',
        f' <metadata name="Title">{_xml_escape(name)}</metadata>\n',
        ' <resources>\n',
        f'  <object id="1" type="model" name="{_xml_escape(name)}">\n',
        '   <mesh>\n    <vertices>\n',
    ]
    parts.extend(
        f'     <vertex x="{_fmt(x)}" y="{_fmt(y)}" z="{_fmt(z)}"/>\n' for x, y, z in vertices
    )
    parts.append('    </vertices>\n    <triangles>\n')
    for (a, b, c), f in zip(faces.tolist(), face_filament.tolist()):
        state = f + 1
        code = codes.get(state)
        if code is None:
            code = codes[state] = encode_paint_state(state)
        # Filament 1 is the object's base filament; painting it is still explicit
        # so Studio shows the whole model as painted.
        parts.append(f'     <triangle v1="{a}" v2="{b}" v3="{c}" paint_color="{code}"/>\n')
    parts.append('    </triangles>\n   </mesh>\n  </object>\n </resources>\n')
    parts.append(' <build>\n  <item objectid="1"/>\n </build>\n</model>\n')
    return "".join(parts)


def _xml_escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;"))


def write_bambu_3mf(path: str | Path, vertices: np.ndarray, faces: np.ndarray,
                    face_filament: np.ndarray, filament_colours: Sequence[str],
                    name: str = "colored", thumbnail_png: bytes | None = None) -> Path:
    """Write a painted 3MF.

    ``filament_colours`` are ``#RRGGBB`` strings, filament 1 first. They are
    stored in ``Metadata/project_settings.config`` (best effort: Studio only
    reads it for some import paths) and in ``Metadata/stlcolorfix.json``.
    """
    path = Path(path)
    colours = [c.upper() if c.startswith("#") else "#" + c.upper() for c in filament_colours]
    model = build_model_xml(vertices, faces, face_filament, name=name)
    counts = np.bincount(np.asarray(face_filament, dtype=np.int64), minlength=len(colours))
    info = {
        "generator": "stlcolorfix",
        "filament_colours": colours,
        "faces_per_filament": counts.tolist(),
    }
    project = {"filament_colour": colours}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/project_settings.config", json.dumps(project, indent=1))
        z.writestr("Metadata/stlcolorfix.json", json.dumps(info, indent=1))
        if thumbnail_png:
            z.writestr("Metadata/thumbnail.png", thumbnail_png)
    return path


def read_paint(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read back vertices, faces and 0-based filament per face (for tests)."""
    import xml.etree.ElementTree as ET

    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    mesh = root.find(".//m:mesh", ns)
    verts = np.array([[float(v.get(k)) for k in "xyz"] for v in mesh.find("m:vertices", ns)])
    tris = list(mesh.find("m:triangles", ns))
    faces = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in tris])
    fil = np.array([decode_paint_state(t.get("paint_color", "")) - 1 for t in tris])
    return verts, faces, fil
