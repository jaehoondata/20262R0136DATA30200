#!/usr/bin/env bash
# Environment "main": the pipeline itself (main/).
#   bash main/setup/setup_main.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_conda
NAME=main

if ! env_exists "$NAME"; then
  log "creating environment $NAME (python 3.11)"
  create_env "$NAME" 3.11
fi

log "installing packages"
in_env "$NAME" python -m pip install -r "$REPO_ROOT/main/requirements.txt" setuptools wheel
# chumpy's setup.py imports pip, so it cannot be built in an isolated build environment
in_env "$NAME" python -m pip install --no-build-isolation --no-deps \
  "git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da"

log "checking"
cd "$REPO_ROOT"
[ -f mano_models/MANO_RIGHT.pkl ] || die "mano_models/MANO_RIGHT.pkl is missing (put it in mano_models/, next to main/)"
# the pipeline's own modules import in this environment and the MANO model loads
in_env "$NAME" python - <<'PYCHECK'
import numpy as np
import main.cache, main.determinism, main.export, main.hand_contact, main.hand_depth, main.hand_fingers, main.mesh_clean, main.run
from main.export import mano_forward
vertices, joints = mano_forward(np.zeros((1, 48)), np.zeros(10), np.zeros((1, 3)), "mano_models")
assert vertices.shape == (1, 778, 3) and joints.shape == (1, 16, 3)
print("main modules import; MANO_RIGHT.pkl loads:", vertices.shape, joints.shape)
PYCHECK
log "main environment ready: $(env_dir $NAME)"
echo "run the pipeline from $REPO_ROOT with:  $(env_dir $NAME)/bin/python -m main.run"
