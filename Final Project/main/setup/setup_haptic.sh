#!/usr/bin/env bash
# Environment "haptic": HaPTIC (MANO hand trajectory).
# Follows submodules/haptic/scripts/install.sh and dl_model.sh, plus two things they leave out:
#   * third-party/ViTPose is not in the HaPTIC repository -> linked from submodules/ViTPose
#     (same commit as HaMeR's ViTPose submodule)
#   * the model archive holds _DATA/ and output/ side by side, so it is unpacked at the HaPTIC root
#     (dl_model.sh unpacks it into output/, which leaves the files one level too deep)
#   * MANO_RIGHT.pkl is linked to where the model config looks for it (_DATA/data/mano)
#   * the ViTPose whole-body checkpoint is in the archive; HaMeR's demo data is only a fallback
#   bash main/setup/setup_haptic.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
require_gpu
NAME=haptic
ensure_submodule haptic
ensure_submodule ViTPose
HAPTIC="$REPO_ROOT/submodules/haptic"
CKPT="$CKPT_ROOT/haptic"
mkdir -p "$CKPT/output" "$CKPT/_DATA"

if ! env_exists "$NAME"; then
  log "creating environment $NAME (python 3.10)"
  create_env "$NAME" 3.10
fi

log "linking ViTPose, weights and MANO into the HaPTIC folder"
mkdir -p "$HAPTIC/third-party" "$HAPTIC/assets"
ln -sfn "$REPO_ROOT/submodules/ViTPose" "$HAPTIC/third-party/ViTPose"
ln -sfn "$CKPT/output" "$HAPTIC/output"
ln -sfn "$CKPT/_DATA" "$HAPTIC/_DATA"
[ -f "$REPO_ROOT/mano_models/MANO_RIGHT.pkl" ] || die "mano_models/MANO_RIGHT.pkl is missing"
ln -sfn "$REPO_ROOT/mano_models" "$HAPTIC/assets/mano"

log "installing PyTorch 2.1.1 (cu121), PyTorch3D wheel and the HaPTIC requirements"
in_env "$NAME" python -m pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 \
  --index-url https://download.pytorch.org/whl/cu121
in_env "$NAME" python -m pip install pytorch3d \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt211/download.html
# detectron2, mmcv, chumpy and xtcocotools import torch / numpy / pip in their setup.py, so they must be
# built in this environment (no isolated build environment) with the build tools installed first
in_env "$NAME" python -m pip install "setuptools<70" wheel cython "numpy==1.26.4"
(cd "$HAPTIC" && in_env "$NAME" python -m pip install --no-build-isolation -r requirements.txt)
(cd "$HAPTIC" && in_env "$NAME" python -m pip install --no-build-isolation -e third-party/ViTPose)

MODEL_CKPT="$CKPT/output/release/mix_all/checkpoints/last.ckpt"
if [ ! -f "$MODEL_CKPT" ]; then
  log "downloading the HaPTIC model (Google Drive, 11 GB)"
  in_env "$NAME" gdown 1BX_gT__7hE47B_YUizUWfEfeqopLxloZ -O "$CKPT/haptic_model.tar.gz"
  tar -xf "$CKPT/haptic_model.tar.gz" -C "$CKPT"      # -> $CKPT/_DATA and $CKPT/output/release/mix_all
  rm -f "$CKPT/haptic_model.tar.gz"
fi
[ -f "$MODEL_CKPT" ] || die "HaPTIC checkpoint not found at $MODEL_CKPT"
mkdir -p "$CKPT/_DATA/data"
ln -sfn "$REPO_ROOT/mano_models" "$CKPT/_DATA/data/mano"

VITPOSE_CKPT="$CKPT/_DATA/vitpose_ckpts/vitpose+_huge/wholebody.pth"
if [ ! -f "$VITPOSE_CKPT" ]; then
  log "downloading HaMeR demo data (6 GB) for the ViTPose checkpoint"
  curl -fL -o "$CKPT/hamer_demo_data.tar.gz" https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz
  tar --warning=no-unknown-keyword -xf "$CKPT/hamer_demo_data.tar.gz" -C "$CKPT" --wildcards '_DATA/vitpose_ckpts/*'
  rm -f "$CKPT/hamer_demo_data.tar.gz"
fi
[ -f "$VITPOSE_CKPT" ] || die "ViTPose checkpoint not found at $VITPOSE_CKPT"

log "checking"
# Builds the network and loads the weights. demo.py's ManopthWrapper is not used: it needs
# MANO_UV_right.obj, which is in neither archive; the pipeline runs MANO with its own settings instead.
(cd "$HAPTIC" && in_env "$NAME" python - <<'EOF'
import torch, pytorch3d, detectron2, mmcv
from demo import load_haptic_model
model = load_haptic_model("output/release/mix_all/checkpoints/last.ckpt", "cuda:0")
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| pytorch3d", pytorch3d.__version__,
      "| HaPTIC parameters", sum(p.numel() for p in model.parameters()) // 10**6, "M")
EOF
)
log "haptic environment ready: $(env_dir $NAME)"
