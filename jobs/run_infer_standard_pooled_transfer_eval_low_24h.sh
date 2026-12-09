#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

CONFIG=${1:?usage: run_infer_standard_pooled_transfer_eval_low_24h.sh CONFIG}
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

readarray -t SETTINGS < <(.venv/bin/python - "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml

root = Path.cwd()
config = yaml.safe_load(Path(sys.argv[1]).read_text())
inference = config["inference"]
checkpoint = Path(inference["checkpoint"])
if not checkpoint.is_absolute():
    checkpoint = root / checkpoint
print(checkpoint.resolve())
print(inference["cache_key"])
PY
)
CHECKPOINT=${SETTINGS[0]}
CACHE_KEY=${SETTINGS[1]}

MODEL_SRC=/afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/Wan2.2-TI2V-5B
CACHE=/tmp/cyzhou05/bwm_shared
MODEL_DST=$CACHE/Wan2.2-TI2V-5B
CKPT_DST=$CACHE/trained_ckpts/${CACHE_KEY}.safetensors
mkdir -p "$CACHE/trained_ckpts" "$TORCH_HOME" logs/methods

exec 9>"$CACHE/.stage.lock"
flock 9
if [[ ! -f "$MODEL_DST/.bwm_stage_complete" && ! -f "$MODEL_DST/.copy_complete" ]]; then
  STAGING=$CACHE/.Wan2.2-TI2V-5B.staging.$SLURM_JOB_ID
  rm -rf "$STAGING"
  mkdir -p "$STAGING"
  rsync -aL --delete "$MODEL_SRC/" "$STAGING/"
  touch "$STAGING/.bwm_stage_complete"
  rm -rf "$MODEL_DST"
  mv "$STAGING" "$MODEL_DST"
fi
if [[ ! -s "$CKPT_DST" ]] || [[ $(stat -c %s "$CKPT_DST") -ne $(stat -c %s "$CHECKPOINT") ]]; then
  rsync -a "$CHECKPOINT" "$CKPT_DST.tmp.$SLURM_JOB_ID"
  mv "$CKPT_DST.tmp.$SLURM_JOB_ID" "$CKPT_DST"
fi
flock -u 9

exec .venv/bin/python scripts/evaluation/infer_standard_pooled_transfer.py \
  --config "$CONFIG" \
  --model-paths "$MODEL_DST" \
  --checkpoint "$CKPT_DST"
