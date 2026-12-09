#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-env-repair
#SBATCH -p yejin
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
UV=/afs/ir/users/c/y/cyzhou05/.local/bin/uv
PYTHON=/afs/ir/users/c/y/cyzhou05/.local/share/uv/python/cpython-3.10.20-linux-x86_64-gnu/bin/python3.10
export UV_CACHE_DIR=/hai/scratch/cyzhou05/projects/TTT-Physics/.uv-cache
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

cd "$REPO"
rm -rf .venv
"$UV" venv --python "$PYTHON" .venv
"$UV" pip install --python .venv/bin/python \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install --python .venv/bin/python diffsynth==2.0.11 -r requirements.txt

.venv/bin/python - <<'PY'
import imageio_ffmpeg
import pyarrow
import torch
import diffsynth
import wan_video_action

print("python environment repaired")
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
print("pyarrow", pyarrow.__version__)
print("diffsynth", getattr(diffsynth, "__version__", "unknown"))
print("wan_video_action", wan_video_action.__file__)
PY
