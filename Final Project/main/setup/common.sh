# Shared settings and helpers. Sourced by the setup scripts; do not run directly.
#
# Works on any Linux GPU machine without root: everything goes into conda environments.
#   CVF_HOME   persistent folder for environments and caches
#              default: /workspace/cvfinal if /workspace exists (RunPod volume), else ~/cvfinal
#   weights    <repo>/checkpoints/<model>/   (ignored by git)
#   models     <repo>/submodules/<name>/     (cloned at the pinned commits below)
# <repo> is the folder that holds main/. The setup scripts live in main/setup and need nothing else of the
# original repository (no .git, no scripts/, no tests/).

set -euo pipefail

[ "$(uname -s)" = "Linux" ] || { echo "error: the model environments need Linux + NVIDIA GPU" >&2; exit 1; }

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # main/setup
REPO_ROOT="$(cd "$SETUP_DIR/../.." && pwd)"                    # the folder that holds main/, data/, mano_models/
if [ -z "${CVF_HOME:-}" ]; then
  if [ -d /workspace ]; then CVF_HOME=/workspace/cvfinal; else CVF_HOME="$HOME/cvfinal"; fi
fi
ENV_ROOT="$CVF_HOME/envs"
CKPT_ROOT="$REPO_ROOT/checkpoints"
export CVF_HOME ENV_ROOT CKPT_ROOT
# only the download cache moves to CVF_HOME; the login token stays in its default place (~/.cache/huggingface)
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CVF_HOME/hf/hub}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CVF_HOME/pip-cache}"
mkdir -p "$ENV_ROOT" "$CKPT_ROOT" "$HF_HUB_CACHE" "$PIP_CACHE_DIR"

log() { printf '\n==> %s\n' "$*"; }
die() { echo "error: $*" >&2; exit 1; }

# conda: use the one on PATH, else install Miniforge into CVF_HOME
ensure_conda() {
  if ! command -v conda >/dev/null 2>&1; then
    if [ ! -x "$CVF_HOME/miniforge/bin/conda" ]; then
      log "installing Miniforge into $CVF_HOME/miniforge"
      local installer="$CVF_HOME/miniforge.sh"
      curl -fsSL -o "$installer" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
      bash "$installer" -b -p "$CVF_HOME/miniforge"
      rm -f "$installer"
    fi
    # shellcheck disable=SC1091
    source "$CVF_HOME/miniforge/etc/profile.d/conda.sh"
  else
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
  fi
}

env_dir() { echo "$ENV_ROOT/$1"; }

# create_env <name> <python version> : conda-forge only, so it behaves the same with any conda install
create_env() {
  conda create -y -q -p "$ENV_ROOT/$1" -c conda-forge --override-channels "python=$2" pip
}
env_exists() { [ -x "$ENV_ROOT/$1/bin/python" ]; }

# in_env <name> <command...> : run a command inside an environment
in_env() {
  local name="$1"; shift
  conda run --no-capture-output -p "$ENV_ROOT/$name" "$@"
}

# The public model repositories and the commits the results were made with.
model_source() {
  case "$1" in
    sam3)            echo "https://github.com/facebookresearch/sam3.git f92a5efc4001ebfe9d050d43e61f6fb10e02d73c" ;;
    MoGe)            echo "https://github.com/microsoft/MoGe.git 74fbce054ebed49800de42d0ad0e83495065719a" ;;
    haptic)          echo "https://github.com/JudyYe/haptic.git f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df" ;;
    ViTPose)         echo "https://github.com/ViTAE-Transformer/ViTPose.git d5216452796c90c6bc29f5c5ec0bdba94366768a" ;;
    sam-3d-objects)  echo "https://github.com/facebookresearch/sam-3d-objects.git f91db411c50efee93d8db7aeb323885650f6f722" ;;
    FoundationPose)  echo "https://github.com/NVlabs/FoundationPose.git a1b694b83e633c2cb6115b9063d940a687759392" ;;
    *) die "unknown model repository: $1" ;;
  esac
}

# ensure_submodule <name> : submodules/<name> at its pinned commit. Clones the repository when the folder is
# missing or empty (a fresh copy of main/ has no git information), and leaves a checkout that is already at
# the commit as it is.
ensure_submodule() {
  local name="$1" dir="$REPO_ROOT/submodules/$1" url commit
  read -r url commit <<< "$(model_source "$name")"
  if [ ! -e "$dir/.git" ]; then
    mkdir -p "$dir"
    [ -z "$(ls -A "$dir")" ] || die "$dir exists, is not a git checkout and is not empty"
    log "cloning $url"
    git clone -q "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]; then
    git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$dir" fetch -q origin "$commit"
    git -C "$dir" checkout -q "$commit"
  fi
  echo "submodules/$name at $(git -C "$dir" rev-parse --short HEAD)"
}

# gated Hugging Face repos (SAM3, SAM 3D Objects): access must be granted to your account and you
# must be logged in, either `hf auth login` once or HF_TOKEN in the environment
require_hf_login() {
  local name="$1"
  in_env "$name" python -m pip install -q huggingface_hub
  if [ -z "${HF_TOKEN:-}" ] && ! in_env "$name" hf auth whoami >/dev/null 2>&1; then
    die "not logged in to Hugging Face. Run: conda run -p $ENV_ROOT/$name hf auth login   (or export HF_TOKEN=...)"
  fi
}

require_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}
