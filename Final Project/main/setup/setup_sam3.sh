#!/usr/bin/env bash
# Environment "sam3": SAM 3 (hand and object masks).
# Follows submodules/sam3/README.md: Python 3.12, PyTorch 2.10 + CUDA 12.8 wheels.
# The checkpoint is gated on Hugging Face: request access to facebook/sam3 and log in first.
#   bash main/setup/setup_sam3.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
require_gpu
NAME=sam3
ensure_submodule sam3

if ! env_exists "$NAME"; then
  log "creating environment $NAME (python 3.12)"
  create_env "$NAME" 3.12
fi

log "installing PyTorch 2.10.0 (cu128) and SAM 3"
in_env "$NAME" python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
in_env "$NAME" python -m pip install -e "$REPO_ROOT/submodules/sam3"
# Runtime packages that `pip install -e` leaves out (they are in the "notebooks" extra together with Jupyter):
#   * sam3 imports pkg_resources, which setuptools removed in version 81
#   * sam3 needs numpy<2, so OpenCV must be a version that still supports it
in_env "$NAME" python -m pip install "numpy>=1.26,<2" "opencv-python-headless<4.12" pillow "setuptools<81" \
  einops pycocotools decord scikit-image scikit-learn psutil

log "downloading checkpoints into the Hugging Face cache ($HF_HUB_CACHE)"
require_hf_login "$NAME"
# SAM 3 checkpoint: its tracker does the point-prompted video task (main/stages/masks.py)
in_env "$NAME" hf download facebook/sam3 sam3.pt config.json

log "checking"
in_env "$NAME" python - <<'EOF'
import torch, sam3
from sam3.model_builder import build_sam3_video_model
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
EOF
log "sam3 environment ready: $(env_dir $NAME)"
