#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls4x15-ours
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

CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event33_group20_c32_3wave1400_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_randominitial_abs_eef_event33_group20_c32_3wave1400_high4gpu_95498
CKPT=$TRAIN_ROOT/step-4100.safetensors
TRAJECTORY=outputs/infer_lightswitch_event33_m4100_c4300_gt_stage1_stage2_95707/context_trajectory.jsonl
ROOT=results/lightswitch/event33_all4env_15chunks_v1/methods/ours/step_4100_context_4300/seed_20260803
RAW=$ROOT/transfer/raw
OLD_RAW=outputs/infer_lightswitch_event33_m4100_c4300_gt_stage1_stage2_95707/environment_support_to_unseen/stage2_adapted_raw
LOCAL_MODEL=/tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B
LOCAL_CKPT=/tmp/$USER/bwm_shared_cache/trained_ckpts/lightswitch-event33-step-4100.safetensors
TARGETS='89:88,90,91,92,93,94,95,1232,1233,1234,1235,1236,1237,1238,1239;41:40,42,43,44,45,46,47,1464,1465,1466,1467,1468,1469,1470,1471;16:17,18,19,20,21,22,23,1072,1073,1074,1075,1076,1077,1078,1079;3:0,1,2,4,5,6,7,840,841,842,843,844,845,846,847'

mkdir -p "$RAW" "$ROOT/transfer/grids" "$LOCAL_MODEL" "$(dirname "$LOCAL_CKPT")" logs/methods
if [[ -d "$OLD_RAW" ]]; then
  cp -al "$OLD_RAW/." "$RAW/" 2>/dev/null || cp -a "$OLD_RAW/." "$RAW/"
fi
(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>/tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B.lock
(
  flock 8
  [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT" "$LOCAL_CKPT"
) 8>/tmp/$USER/bwm_shared_cache/trained_ckpts.lock

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$TRAJECTORY" \
  --frame_stride 1 \
  --source_indices 89,41,16,3 \
  --target_indices_by_source "$TARGETS" \
  --targets_per_source 15 \
  --raw_output_path "$RAW" \
  --grid_output_path "$ROOT/transfer/grids" \
  --plan_output_path "$ROOT/transfer/transfer_plan.json" \
  --parameter_label environment \
  --condition_fields lamp_before,lamp_after \
  --skip_existing \
  --skip_grid \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 30 \
  --quality 6 \
  --seed 20260803
