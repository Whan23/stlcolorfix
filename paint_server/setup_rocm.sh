#!/usr/bin/env bash
# One-time setup of the AI paint server on a Linux GPU machine with ROCm
# (e.g. an AMD Developer Cloud MI300X droplet). Run from this folder:
#   bash setup_rocm.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HY3D_DIR="${HY3D_DIR:-$HOME/Hunyuan3D-2.1-rocm}"
VENV="${VENV:-$HOME/paint-venv}"

if [ ! -d "$HY3D_DIR" ]; then
  git clone -b rocm --depth 1 https://github.com/TwelveNights/Hunyuan3D-2.1-rocm.git "$HY3D_DIR"
fi

python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install -U pip
# Keep a ROCm PyTorch that is already installed (AMD's images ship one); otherwise install it.
if ! python -c "import torch, sys; sys.exit(0 if torch.version.hip else 1)" 2>/dev/null; then
  pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.0
fi
pip install diffusers transformers accelerate einops huggingface_hub opencv-python-headless trimesh \
  omegaconf scikit-image pymeshlab xatlas pygltflib rembg onnxruntime timm torchdiffeq pytorch-lightning \
  spandrel fastapi uvicorn python-multipart fast-simplification
pip install sageattention-rocm || echo "SageAttention not installed (optional, only for speed)"

mkdir -p "$HY3D_DIR/hy3dpaint/ckpt"
[ -f "$HY3D_DIR/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" ] || \
  wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
    -P "$HY3D_DIR/hy3dpaint/ckpt"

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none found')"
cat <<MSG

Done. Start the server with:
  source $VENV/bin/activate
  HY3D_DIR=$HY3D_DIR python $HERE/server.py --preload

Then on your PC open a tunnel and point the app at http://127.0.0.1:8188 :
  ssh -L 8188:127.0.0.1:8188 <user>@<this-machine>
MSG
