#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls4x15-pool
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1

ROOT=results/lightswitch/event33_all4env_15chunks_v1/methods/standard_pooled_wm/step_5756/seed_20260803
OLD_RAW=results/lightswitch/event33_same_environment_button_choice_95707/methods/standard_pooled_wm/step_5756/seed_20260803/transfer/raw
MODEL_SOURCE=models/Wan2.2-TI2V-5B
CHECKPOINT=outputs/method_benchmarks/lightswitch_event33/standard_pooled_wm/seed_20260801/checkpoints/step-5756.safetensors
LOCAL_MODEL=/tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B
LOCAL_CKPT=/tmp/$USER/bwm_shared_cache/trained_ckpts/lightswitch-standard-pooled-step-5756.safetensors

mkdir -p "$ROOT/transfer/raw" "$LOCAL_MODEL" "$(dirname "$LOCAL_CKPT")" logs/methods
if [[ -d "$OLD_RAW" ]]; then
  cp -al "$OLD_RAW/." "$ROOT/transfer/raw/" 2>/dev/null || cp -a "$OLD_RAW/." "$ROOT/transfer/raw/"
fi

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    rsync -a "$MODEL_SOURCE/" "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>/tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B.lock
(
  flock 8
  [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CHECKPOINT" "$LOCAL_CKPT"
) 8>/tmp/$USER/bwm_shared_cache/trained_ckpts.lock

.venv/bin/python scripts/evaluation/infer_standard_pooled_transfer.py \
  --config configs/evaluation/action_tasks/standard_pooled_wm/lightswitch_event33_step5756_all4env_15chunks.yaml \
  --model-paths "$LOCAL_MODEL" \
  --checkpoint "$LOCAL_CKPT"
