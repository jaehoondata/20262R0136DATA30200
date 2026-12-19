#!/usr/bin/env bash
# Print what a new machine provides. Changes nothing. Run first on every new server:
#   bash main/setup/check_server.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.."        # the folder that holds main/, data/ and mano_models/

row() { printf '%-22s %s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }

row "host" "$(hostname)  ($(uname -srm))"
[ -r /etc/os-release ] && row "os" "$(. /etc/os-release && echo "$PRETTY_NAME")"
row "user / sudo" "$(whoami) / $(sudo -n true 2>/dev/null && echo "passwordless sudo" || echo "no passwordless sudo")"
row "cpu / ram" "$(nproc) cores / $(free -g 2>/dev/null | awk '/^Mem:/{print $2" GiB"}')"

if have nvidia-smi; then
  row "gpu" "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
else
  row "gpu" "nvidia-smi NOT FOUND"
fi
row "nvcc" "$(have nvcc && nvcc --version | tail -1 || echo "not on PATH (ls /usr/local/cuda*: $(ls -d /usr/local/cuda* 2>/dev/null | paste -sd' '))")"
row "gcc / cmake" "$(have gcc && gcc -dumpversion || echo none) / $(have cmake && cmake --version | head -1 | awk '{print $3}' || echo none)"
row "conda" "$(have conda && conda --version || echo "not found (setup scripts install Miniforge)")"
row "python / torch" "$(have python && python -c 'import sys; print(sys.version.split()[0])' 2>/dev/null) / $(python -c 'import torch; print(torch.__version__, torch.version.cuda)' 2>/dev/null || echo "no torch in default python")"
row "docker" "$(have docker && docker --version || echo "not found")"
row "docker gpu runtime" "$(have docker && docker info 2>/dev/null | grep -qi nvidia && echo yes || echo "no / unknown")"
row "git / git-lfs" "$(git --version | awk '{print $3}') / $(have git-lfs && echo yes || echo no)"
row "ffmpeg" "$(have ffmpeg && echo yes || echo no)"

echo
echo "disk:"
df -h "$PWD" "$HOME" $( [ -d /workspace ] && echo /workspace ) 2>/dev/null | awk '!seen[$0]++'
echo
echo "root:       $PWD"
if [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$PWD" ]; then
  echo "repository: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
else
  echo "repository: not a git checkout (a copy of main/ is enough)"
fi
echo "data:       $(ls -d data/*/frames 2>/dev/null | wc -l) videos with frames"
echo "MANO:       $([ -f mano_models/MANO_RIGHT.pkl ] && echo "present (mano_models/MANO_RIGHT.pkl)" || echo "MISSING (put MANO_RIGHT.pkl in $PWD/mano_models/)")"
echo "model code:"
found=0
for d in submodules/*/; do
  [ -e "$d.git" ] || continue
  found=1
  echo "  $(git -C "$d" rev-parse --short HEAD 2>/dev/null)  ${d%/}"
done
[ "$found" = 1 ] || echo "  none yet (the setup scripts clone it into submodules/)"
