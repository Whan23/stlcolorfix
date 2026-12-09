# STL Colour Fix

Turn an **uncoloured STL plus a picture** into a **painted 3MF** that Bambu Studio opens ready to print
in several filaments (made for the Bambu Lab H2C, works with any AMS / multi-material setup).

It replaces Studio's manual painting: the app works out a colour for every part of the surface, reduces
the colours to the filaments you have, and writes them into the 3MF exactly the way Studio stores its
own brush painting. You can still touch it up with Studio's paint tool afterwards.

## Three ways to get the colours

| Mode | What you give it | Good for |
| --- | --- | --- |
| **AI texture** | one picture of the coloured object | Meshy-style full wrap-around colour. Runs Hunyuan3D 2.1's paint model on your own GPU server (AMD ROCm or NVIDIA), see [`paint_server/`](paint_server/README.md). |
| **Project picture** | one or more pictures (front, back, sides…) | Free and offline. Each picture is projected onto the side of the model it shows; hidden areas take the nearest colour. |
| **Textured file** | a textured GLB/OBJ of the same model (e.g. from Meshy) | Converting a model you already textured elsewhere. It is lined up with your STL automatically. |

## Install

Needs Python 3.10+.

```bash
pip install "git+https://github.com/Whan23/stlcolorfix.git#egg=stlcolorfix[app]"
```

## Use the app

```bash
stlcolorfix-app
```

Your browser opens on `http://127.0.0.1:8765`. Pick the STL, choose a mode, set the number of
filaments (up to 7 on the H2C) or type the hex colours of the filaments you have loaded, click
**Colour it**, check the 3D preview, then **Download 3MF**.

In Bambu Studio: open the 3MF, then set your filament slots to the colours the app lists, **in the
same order** (filament 1 = first colour). The painting refers to filament numbers, not colours.

## Command line

```bash
# AI texture through your paint server (SSH tunnel to the GPU machine on port 8188)
stlcolorfix model.stl --ai photo.png -n 5

# project pictures
stlcolorfix model.stl --image front.png --image back.png:back -n 4

# use your loaded filaments instead of picking colours
stlcolorfix model.stl --image front.png --palette FFFFFF,111111,C81E1E,F0C828

# convert an existing textured model
stlcolorfix model.stl --textured meshy_export.glb -n 6 --preview preview.glb
```

Options: `--resolution` (colour detail in mm, default 0.8), `--min-island` (merge specks smaller
than this many mm², default 4), `--smooth` (smoothing passes, default 2).

## How it works

1. The mesh is split into small triangles (edge ≤ `--resolution`), so colour borders are crisp.
2. A colour is found for each triangle (AI texture, picture projection or a textured file).
3. Colours are reduced to N filaments with k-means in CIELAB (or snapped to your palette), then
   cleaned up: a majority filter plus merging of tiny islands, so you don't pay for pointless
   tool changes.
4. Each triangle gets Bambu Studio's `paint_color` code for its filament (the TriangleSelector
   encoding: filament 1 = `4`, 2 = `8`, 3 = `0C`, 4 = `1C`, …).

## Development

```bash
pip install -e ".[app,dev]"
pytest
```

three.js (MIT) is bundled in `stlcolorfix/web/static/vendor` so the app works offline.
