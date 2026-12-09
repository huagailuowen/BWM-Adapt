#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lora-tta-sim
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
: "${EVAL_CONFIG:?Submit with --export=ALL,EVAL_CONFIG=<path>}"
EVAL_CONFIG=$ROOT/${EVAL_CONFIG#$ROOT/}

mapfile -t SETTINGS < <(
  .venv/bin/python - "$EVAL_CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml

root = Path.cwd()
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
inference = config["inference"]
for value in (
    inference["train_config"],
    inference["checkpoint"],
    inference["cache_key"],
    config["task"],
):
    print(value)
PY
)
TRAIN_CONFIG=${SETTINGS[0]}
SOURCE_CKPT=${SETTINGS[1]}
CACHE_KEY=${SETTINGS[2]}
TASK=${SETTINGS[3]}

for required in "$EVAL_CONFIG" "$TRAIN_CONFIG" "$SOURCE_CKPT"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

CACHE=/tmp/$USER/bwm_shared_cache
MODEL_SOURCE=$ROOT/models/Wan2.2-TI2V-5B
MODEL_LOCAL=$CACHE/Wan2.2-TI2V-5B
CKPT_LOCAL=$CACHE/trained_ckpts/$CACHE_KEY.safetensors
mkdir -p "$MODEL_LOCAL" "$CACHE/trained_ckpts" logs/slurm

(
  flock 9
  if [[ ! -f "$MODEL_LOCAL/.copy_complete" && ! -f "$MODEL_LOCAL/.bwm_stage_complete" ]]; then
    rsync -a "$MODEL_SOURCE/" "$MODEL_LOCAL/"
    touch "$MODEL_LOCAL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"

(
  flock 8
  if [[ ! -s "$CKPT_LOCAL" || ! -f "$CKPT_LOCAL.copy_complete" ]]; then
    rsync -a "$SOURCE_CKPT" "$CKPT_LOCAL"
    touch "$CKPT_LOCAL.copy_complete"
  fi
) 8>"$CACHE/trained_ckpts/$CACHE_KEY.lock"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[start] task=$TASK evaluation_config=$EVAL_CONFIG checkpoint=$SOURCE_CKPT local_checkpoint=$CKPT_LOCAL"

exec .venv/bin/python scripts/methods/infer_lora_tta_transfer.py \
  --config "$TRAIN_CONFIG" \
  --evaluation-config "$EVAL_CONFIG" \
  --model_paths "$MODEL_LOCAL" \
  --ckpt_path "$CKPT_LOCAL"
