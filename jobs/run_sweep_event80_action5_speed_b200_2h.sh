#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-a5-speed
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:b200:1
#SBATCH --nodelist=haic-hgx-8
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
SOURCE_RESULT=outputs/infer_event80_randomc32_stage2_x5fp32_id10_ood10_89097
OUT_DIR=outputs/sweep_event80_action5_speed_zstar_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_event80_action5_sweep_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$CKPT" "$LOCAL_ROOT/step-7272.safetensors"

export ACTION_SWEEP_SOURCE_INDICES=205,175
export ACTION_SWEEP_RATIOS=0,0.25,0.5,0.75,1,1.25,1.5,1.75
export ACTION_SWEEP_CONTEXT_TRAJECTORY=${SOURCE_RESULT}/context_trajectory.jsonl

echo "[start] action-5 physical speed sweep ratios=${ACTION_SWEEP_RATIOS} output=${OUT_DIR}"

.venv/bin/python scripts/sweep_action5_speed.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_ROOT/step-7272.safetensors" \
  --stage2_ckpt_path "$LOCAL_ROOT/step-7272.safetensors" \
  --support_metadata_path "$META" \
  --sample_indices 205,175 \
  --output_path "$OUT_DIR" \
  --ttt_context_fp32 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260714

echo "[summary] grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=${OUT_DIR}"
