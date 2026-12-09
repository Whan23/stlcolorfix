"""Command line: stlcolorfix model.stl --image front.png -o out.3mf"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from .pipeline import Options, prepare_mesh, quantise


def _view_arg(s: str):
    # "path.png" or "path.png:back" or "path.png:back:mirror"
    parts = s.split(":")
    # tolerate Windows drive letters like C:\pic.png
    if len(parts) > 1 and len(parts[0]) == 1:
        parts = [parts[0] + ":" + parts[1]] + parts[2:]
    path = parts[0]
    view = parts[1] if len(parts) > 1 and parts[1] else "front"
    mirror = "mirror" in parts[2:]
    return path, view, mirror


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stlcolorfix",
                                 description="Colour an STL from a picture and export a painted Bambu Studio 3MF.")
    ap.add_argument("model", help="uncoloured STL/OBJ/3MF")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", action="append", type=_view_arg, metavar="PIC[:VIEW[:mirror]]",
                     help="reference picture projected onto the model; VIEW is front/back/left/right/top/bottom "
                          "(repeat for several pictures)")
    src.add_argument("--ai", metavar="PIC",
                     help="AI-texture the model from this picture on your paint server (see paint_server/)")
    src.add_argument("--textured", metavar="FILE",
                     help="textured OBJ/GLB of the same model (e.g. from AI texturing) to copy colours from")
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="paint server URL for --ai")
    ap.add_argument("--token", help="paint server token (PAINT_TOKEN), if it has one")
    ap.add_argument("-o", "--output", help="output .3mf (default: <model>_colour.3mf)")
    ap.add_argument("-n", "--colours", type=int, default=4, help="number of filaments to pick (default 4, H2C max 7)")
    ap.add_argument("--palette", help="comma-separated hex colours of your loaded filaments, e.g. FFFFFF,000000,D02020")
    ap.add_argument("--resolution", type=float, default=0.8, help="colour detail in mm (default 0.8)")
    ap.add_argument("--min-island", type=float, default=4.0, help="merge colour specks smaller than this many mm^2")
    ap.add_argument("--smooth", type=int, default=2, help="smoothing passes (default 2)")
    ap.add_argument("--fit", choices=["stretch", "contain"], default="stretch",
                    help="how a picture is fitted to the model silhouette")
    ap.add_argument("--preview", help="also write a coloured preview (.glb/.ply/.obj)")
    a = ap.parse_args(argv)

    opts = Options(max_edge=a.resolution, n_colours=a.colours,
                   palette=[c.strip() for c in a.palette.split(",")] if a.palette else None,
                   smooth_iterations=a.smooth, min_island_area=a.min_island)
    print(f"Loading and refining {a.model} ...", file=sys.stderr)
    mesh = prepare_mesh(a.model, opts)
    print(f"  {len(mesh.faces):,} triangles", file=sys.stderr)

    if a.ai:
        from .sources.ai_paint import ai_colours
        print(f"AI texturing on {a.server} (takes a minute or two) ...", file=sys.stderr)
        out_dir = Path(a.output or a.model).resolve().parent
        rgb, _, glb = ai_colours(mesh, a.model, Path(a.ai).read_bytes(), Path(a.ai).name,
                                 a.server, out_dir, token=a.token)
        print(f"  textured model saved as {glb}", file=sys.stderr)
    elif a.textured:
        from .sources.textured import transfer_colours
        print(f"Copying colours from {a.textured} ...", file=sys.stderr)
        rgb, _ = transfer_colours(mesh, a.textured)
    else:
        from .sources.projection import ViewImage, project_views
        views = [ViewImage(Image.open(p), view=v, mirror=m, fit=a.fit) for p, v, m in a.image]
        print(f"Projecting {len(views)} picture(s) ...", file=sys.stderr)
        rgb, known = project_views(mesh, views)
        print(f"  {known.mean():.0%} of the surface seen directly, rest filled", file=sys.stderr)

    res = quantise(mesh, rgb, opts)
    out = Path(a.output or Path(a.model).with_suffix("").as_posix() + "_colour.3mf")
    res.save_3mf(out, name=Path(a.model).stem)
    print(f"Wrote {out}", file=sys.stderr)
    for i, (h, ar) in enumerate(zip(res.palette_hex, res.stats["area_mm2_per_filament"]), 1):
        print(f"  filament {i}: {h}  ({ar:.0f} mm^2)")
    if a.preview:
        res.preview_mesh().export(a.preview)
        print(f"Wrote preview {a.preview}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
