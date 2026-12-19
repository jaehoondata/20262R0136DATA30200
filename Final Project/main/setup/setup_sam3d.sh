#!/usr/bin/env bash
# Environment "sam3d": SAM 3D Objects (object mesh). Needs a GPU with at least 32 GB of memory.
# Follows submodules/sam-3d-objects/doc/setup.md. The checkpoints are gated on Hugging Face:
# request access to facebook/sam-3d-objects and log in first.
#   bash main/setup/setup_sam3d.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
require_gpu
NAME=sam3d
ensure_submodule sam-3d-objects
SAM3D="$REPO_ROOT/submodules/sam-3d-objects"
CKPT="$CKPT_ROOT/sam3d"

MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
[ "$MEM_MB" -ge 32000 ] || echo "warning: GPU has ${MEM_MB} MiB; SAM 3D Objects asks for at least 32 GB" >&2

if ! env_exists "$NAME"; then
  log "creating environment $NAME from environments/default.yml"
  conda env create -q -f "$SAM3D/environments/default.yml" -p "$(env_dir $NAME)"
fi

log "installing SAM 3D Objects"
# doc/setup.md also lists https://pypi.ngc.nvidia.com, which no longer resolves (pip retries it for every package)
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"
export MAX_JOBS="${MAX_JOBS:-4}"         # parallel CUDA compile jobs; more can run out of memory
export PIP_CONSTRAINT="$SETUP_DIR/sam3d_lock.txt"   # every package at its version of November 2025
# nvidia-pyindex (in requirements.txt) adds the dead NVIDIA index to pip's config on install; read no config files
export PIP_CONFIG_FILE=/dev/null
(cd "$SAM3D" && in_env "$NAME" python -m pip install -e '.[dev]')
# pytorch3d, flash-attn and gsplat import torch in their setup.py, so they are built in this environment
# (no isolated build environment, as for HaPTIC's dependencies) after torch and the build tools are in
in_env "$NAME" python -m pip install wheel ninja packaging psutil setuptools     # versions from the lock
# --no-cache-dir: pip caches a wheel built from a git commit without noting which torch it was built
# against, and would reuse the pytorch3d built for the foundationpose environment (torch 2.6)
(cd "$SAM3D" && in_env "$NAME" python -m pip install --no-build-isolation --no-cache-dir -r requirements.p3d.txt)
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
# kaolin 0.17.0 asks for jupyter-client<8, used only by its notebook viewer and impossible next to the jupyter
# packages of requirements.txt (ipykernel 7 needs jupyter-client>=8): install kaolin without its dependencies,
# then those dependencies except that pin
in_env "$NAME" python -m pip install --no-deps kaolin==0.17.0
in_env "$NAME" python -m pip install ipycanvas ipyevents flask tornado "comm>=0.1.3" usd-core "numpy<2.0" pybind11 \
  "Pillow>=8.0.0" "tqdm>=4.51.0" scipy pygltflib warp-lang ipython
grep -v "^kaolin" "$SAM3D/requirements.inference.txt" > "$CVF_HOME/sam3d_inference_requirements.txt"
(cd "$SAM3D" && in_env "$NAME" python -m pip install --no-build-isolation --no-cache-dir -r "$CVF_HOME/sam3d_inference_requirements.txt")
(cd "$SAM3D" && in_env "$NAME" ./patching/hydra)
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_CONSTRAINT
# the `hf` command, below 1.0 as in doc/setup.md (later versions conflict with pinned dependencies)
in_env "$NAME" python -m pip install "huggingface-hub[cli]>=0.34,<1.0"
in_env "$NAME" python -m pip install fast-simplification==0.2.0    # main/mesh_clean.py runs in this environment
unset PIP_CONFIG_FILE
# remove the pip config files nvidia-pyindex wrote (user level: they would affect every environment)
for f in "$HOME/.config/pip/pip.conf" "$HOME/.pip/pip.conf" "$(env_dir $NAME)/pip.conf"; do
  if [ -f "$f" ] && grep -q "NVIDIA PyIndex" "$f"; then rm -f "$f" && echo "removed $f (written by nvidia-pyindex)"; fi
done

if [ ! -f "$CKPT/hf/pipeline.yaml" ]; then
  log "downloading checkpoints (13 GB)"
  require_hf_login "$NAME"
  in_env "$NAME" hf download --repo-type model --local-dir "$CKPT/hf-download" --max-workers 1 facebook/sam-3d-objects
  mv "$CKPT/hf-download/checkpoints" "$CKPT/hf"
  rm -rf "$CKPT/hf-download"
fi
ln -sfn "$CKPT/hf" "$SAM3D/checkpoints/hf"

# Real-ESRGAN x4plus (BSD-3-Clause): enlarges the frame x4 before SAM 3D (main/upscale.py)
ESRGAN="$CKPT_ROOT/realesrgan/RealESRGAN_x4plus.pth"
if [ ! -f "$ESRGAN" ]; then
  log "downloading Real-ESRGAN x4plus weights (64 MB)"
  mkdir -p "$(dirname "$ESRGAN")"
  curl -fL -o "$ESRGAN" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
fi
echo "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1  $ESRGAN" | sha256sum -c -

log "checking"
(cd "$SAM3D" && in_env "$NAME" python - <<'EOF'
import sys, torch
sys.path.append("notebook")
from inference import Inference
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
EOF
)
log "sam3d environment ready: $(env_dir $NAME)"
