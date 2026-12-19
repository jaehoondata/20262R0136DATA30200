#!/usr/bin/env bash
# Environment "foundationpose": FoundationPose (object 6D pose).
# Follows "Env setup option 2: conda" of submodules/FoundationPose/readme.md. The CUDA compiler
# comes from conda, so the build does not depend on what the machine has in /usr/local/cuda and
# needs no root or Docker.
#   bash main/setup/setup_foundationpose.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
require_gpu
NAME=foundationpose
ensure_submodule FoundationPose
FP="$REPO_ROOT/submodules/FoundationPose"
CKPT="$CKPT_ROOT/foundationpose"
mkdir -p "$CKPT"
ENV="$(env_dir $NAME)"

if ! env_exists "$NAME"; then
  log "creating environment $NAME from environment.yml (compilers, cmake, eigen, boost, pybind11)"
  conda env create -q -f "$FP/environment.yml" -p "$ENV"
fi

log "installing the CUDA 12.4 toolkit (nvcc) into the environment"
if [ ! -x "$ENV/bin/nvcc" ]; then
  for attempt in 1 2 3; do      # large download: retry on network errors
    conda install -y -q -p "$ENV" -c nvidia/label/cuda-12.4.1 -c conda-forge --override-channels cuda-toolkit && break
    [ "$attempt" -lt 3 ] || die "could not install the CUDA toolkit"
    echo "retrying the CUDA toolkit download ($attempt)"; sleep 20
  done
fi

# conda-forge's default compiler is newer than what CUDA 12.4 accepts (nvcc stops at GCC 13)
if ! "$ENV/bin/x86_64-conda-linux-gnu-gcc" -dumpversion 2>/dev/null | grep -q '^13'; then
  log "pinning the C/C++ compilers to GCC 13"
  conda install -y -q -p "$ENV" -c conda-forge --override-channels "gcc_linux-64=13" "gxx_linux-64=13"
fi

log "installing PyTorch 2.6.0 (cu124)"
in_env "$NAME" python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

log "compiling PyTorch3D and nvdiffrast (several minutes)"
export CUDA_HOME="$ENV"
# --no-cache-dir: a cached wheel of a git commit does not record the torch it was built against
in_env "$NAME" python -m pip install --no-build-isolation --no-cache-dir "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
in_env "$NAME" python -m pip install --no-build-isolation --no-cache-dir "git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae"

log "installing the Python requirements and building mycpp"
# warp-lang pinned: the newest build (1.20) needs a CUDA 13 driver and fails on CUDA 12.x drivers
in_env "$NAME" python -m pip install -r "$FP/requirements.txt" gdown "warp-lang==1.10.1"
(cd "$FP" && in_env "$NAME" bash build_all_conda.sh)

if [ ! -d "$CKPT/2023-10-28-18-33-37" ] || [ ! -d "$CKPT/2024-01-11-20-02-45" ]; then
  log "downloading the refiner and scorer weights (Google Drive folder)"
  in_env "$NAME" gdown --folder "https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i" -O "$CKPT"
fi
# gdown may put the two run folders one level down; find them wherever they are
for run in 2023-10-28-18-33-37 2024-01-11-20-02-45; do
  if [ ! -d "$CKPT/$run" ]; then
    found="$(find "$CKPT" -maxdepth 3 -type d -name "$run" | head -1)"
    [ -n "$found" ] && mv "$found" "$CKPT/$run" || die "weights folder $run not found under $CKPT"
  fi
done
ln -sfn "$CKPT" "$FP/weights"

log "checking"
(cd "$FP" && in_env "$NAME" python - <<'EOF'
import torch, pytorch3d, nvdiffrast.torch as dr
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
dr.RasterizeCudaContext()
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| pytorch3d", pytorch3d.__version__)
EOF
)
log "foundationpose environment ready: $ENV"
