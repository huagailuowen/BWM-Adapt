#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90002-grid2
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_group40_curriculum_c32_independent_windows_stage1_16300.yaml
CKPT=outputs/frozen_eval_checkpoints/90002/step-5000.safetensors
OUT_DIR=outputs/infer_lightswitch_90002_step5000_stage1_stage2_grid_pca_90186
TRAJECTORY=$OUT_DIR/context_trajectory.jsonl
SOURCES=36,553,225,60
ACTIVE=0,10,20,29,39,15,5,34,24,18,22,13,26,8,31,3,36,19,21,17
TRANSFER_ROOT=$OUT_DIR/same_group_other_episodes
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_ROOT=/tmp/$USER/lightswitch_90002_grid_${SLURM_JOB_ID}
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors

mkdir -p "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"
rsync -a "$CKPT" "$LOCAL_CKPT"

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path outputs/frozen_eval_checkpoints/90002/step-5000.context_table.json \
  --trajectory-path "$TRAJECTORY" \
  --active-frictions "$ACTIVE" \
  --id-indices "$SOURCES" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/context_trajectory_pca.svg" \
  --output-csv "$OUT_DIR/context_trajectory_active_summary.csv" \
  --title "LightSwitch job 90002 step 5000: active Stage1 C table and Stage2 trajectories" \
  --parameter-label "group"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$TRAJECTORY" \
  --frame_stride 3 \
  --source_indices "$SOURCES" \
  --targets_per_source 5 \
  --target_selection distinct_episodes \
  --target_min_covered_events 1 \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260716

find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
echo "[summary] grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") output=$OUT_DIR"
