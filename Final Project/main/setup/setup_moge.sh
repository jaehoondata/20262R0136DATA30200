#!/usr/bin/env bash
# Environment "moge": MoGe-3 (metric depth and intrinsics).
# Separate from sam3 on purpose: MoGe needs numpy>=2, SAM 3 needs numpy<2.
#   bash main/setup/setup_moge.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
require_gpu
NAME=moge
MODEL="${MOGE_MODEL:-Ruicheng/moge-3-vitl}"     # or Ruicheng/moge-3-vitg (5 GB)
ensure_submodule MoGe

if ! env_exists "$NAME"; then
  log "creating environment $NAME (python 3.12)"
  create_env "$NAME" 3.12
fi

log "installing PyTorch 2.10.0 (cu128) and MoGe"
# install torch first from the CUDA index, so that `pip install -e` keeps it instead of taking PyPI's default
in_env "$NAME" python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
in_env "$NAME" python -m pip install -e "$REPO_ROOT/submodules/MoGe"
in_env "$NAME" python -m pip install huggingface_hub

log "downloading $MODEL"
in_env "$NAME" hf download "$MODEL" --local-dir "$CKPT_ROOT/moge/$(basename "$MODEL")"
ls -la "$CKPT_ROOT/moge/$(basename "$MODEL")"

log "checking"
in_env "$NAME" python - <<'EOF'
import numpy, torch
from moge.model.v3 import MoGeModel
print("torch", torch.__version__, "| numpy", numpy.__version__, "| cuda", torch.cuda.is_available())
EOF
log "moge environment ready: $(env_dir $NAME)"
