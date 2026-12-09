# AI paint server

Textures an uncoloured mesh from one reference picture with
[Hunyuan3D 2.1's paint model](https://huggingface.co/tencent/Hunyuan3D-2.1), using the
[ROCm port](https://github.com/TwelveNights/Hunyuan3D-2.1-rocm) so it runs on AMD GPUs (Instinct MI300X,
Radeon 16 GB+) as well as NVIDIA. The stlcolorfix app sends it the STL and picture and gets a textured GLB
back, then turns that into filament colours on your PC.

**Licence:** Hunyuan3D is under the Tencent Hunyuan community licence, which does not cover the EU, the UK
or South Korea. Check it fits how you use it.

## AMD Developer Cloud

1. In the AMD Developer Cloud console, create a GPU droplet: **1x MI300X**, image **Quick Start → Vanilla
   ROCm** (ROCm on the base OS, no Docker container to work around), and add your SSH public key.
2. Note the droplet's public IP. You log in as `root`: `ssh root@<IP>` (or use **Web Console**).
3. Follow *Set up* and *Run* below on the droplet, then *Connect from your PC*.
4. **Billing:** you're charged per GPU-hour while the droplet exists, even when it's powered off.
   Destroy it when you're done, or take a snapshot first so the next setup is instant.

## Set up (once) on the GPU machine

On a Linux machine with ROCm (for example the droplet above):

```bash
git clone https://github.com/Whan23/stlcolorfix.git
cd stlcolorfix/paint_server
bash setup_rocm.sh
```

## Run

```bash
source ~/paint-venv/bin/activate
python server.py --preload          # listens on 127.0.0.1:8188
```

The first run downloads the model weights (several GB) and is slow while ROCm tunes kernels; after that a
model takes roughly one to two minutes.

## Connect from your PC

Open an SSH tunnel and leave it running:

```bash
ssh -L 8188:127.0.0.1:8188 <user>@<gpu-machine>
```

Then use the **AI texture** tab in the app (server `http://127.0.0.1:8188`), or
`stlcolorfix model.stl --ai photo.png`.

If you'd rather expose the server directly, set a token and the app's **Token** field to match:
`PAINT_TOKEN=some-long-secret python server.py --host 0.0.0.0`.

## Notes

- The STL is turned from Z-up to the Y-up orientation the model expects, with the STL's front (−Y)
  facing the camera. Take the picture from the front of the object for best results.
- The painter remeshes to about 40k faces; stlcolorfix copies the colours back onto your full-detail STL,
  so the print keeps the original geometry.
- `--views 8 --resolution 768` gives better coverage and detail at the cost of time and memory.
