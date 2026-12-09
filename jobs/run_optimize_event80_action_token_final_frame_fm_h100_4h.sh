#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-a5to8-fm
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
SOURCE_RESULT=outputs/infer_event80_randomc32_stage2_x5fp32_id10_ood10_89097

ACTION_INV_VARIANT=${ACTION_INV_VARIANT:-a5_to_a8}
OUT_DIR=outputs/optimize_event80_action_token_finalframe_fm_${ACTION_INV_VARIANT}_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_event80_action_fm_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$OUT_DIR/comparisons" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared Wan model cache ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$CKPT" "$LOCAL_ROOT/step-7272.safetensors"

# source:target pairs. Source is action-5 and owns the learned Stage2 Z*;
# target is action-8 from the same friction environment.
export ACTION_INV_CASES=205:208,175:178
export ACTION_INV_CONTEXT_TRAJECTORY=${SOURCE_RESULT}/context_trajectory.jsonl
export ACTION_INV_EFFECTIVE_DIMS=8
export ACTION_INV_OPT_DIMS=${ACTION_INV_OPT_DIMS:-0,1,2,3,4,5,6,7}
export ACTION_INV_LOSS_FRAMES=${ACTION_INV_LOSS_FRAMES:-final}
export ACTION_INV_TIMESTEP_FRACTION=0.5
export ACTION_INV_CLAMP_MIN=-1.0
export ACTION_INV_CLAMP_MAX=1.0

echo "[start] FM action inversion cases=${ACTION_INV_CASES} dims=${ACTION_INV_OPT_DIMS} loss_frames=${ACTION_INV_LOSS_FRAMES} output=${OUT_DIR}"

.venv/bin/python scripts/optimize_action_token_final_frame_fm.py \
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

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Zstar+action5=$OUT_DIR/zstar_action5_raw" \
  --pred "Zstar+GT_action=$OUT_DIR/zstar_gt_action_raw" \
  --pred "Zstar+step_learned_action=$OUT_DIR/zstar_learned_action_raw" \
  --output-dir "$OUT_DIR/comparisons" \
  --indices 208,178 \
  --width 224 --height 224 --fps 20 --quality 6

find "$OUT_DIR/comparisons" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=${OUT_DIR}"
