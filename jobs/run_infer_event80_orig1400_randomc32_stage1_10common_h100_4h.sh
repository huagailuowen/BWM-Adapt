#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-o1400-r32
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

# Ten frictions common to both active sets, all using action_id=5.
INDICES=5,105,205,305,355,425,495,595,695,795
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine

ORIG_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_shared_stage1_20groups_twonew_16300.yaml
ORIG_CKPT=outputs/curc32s20twonew_88930/step-5766.safetensors
ORIG_TABLE=outputs/curc32s20twonew_88930/step-5766.context_table.json
RAND_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
RAND_CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
RAND_TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json

OUT_DIR=outputs/infer_event80_orig1400_vs_randomc32_stage1_10common_${SLURM_JOB_ID}
ORIG_RAW=${OUT_DIR}/orig1400_raw
RAND_RAW=${OUT_DIR}/randomc32_raw
COMPARE_DIR=${OUT_DIR}/gt_orig1400_randomc32_comparisons
LOCAL_ROOT=/tmp/${USER}/bwm_event80_o1400_r32_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$ORIG_RAW" "$RAND_RAW" "$COMPARE_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared Wan model cache: ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache: ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$ORIG_CKPT" "$LOCAL_ROOT/orig_step5766.safetensors"
rsync -a "$ORIG_TABLE" "$LOCAL_ROOT/orig_step5766.context_table.json"
rsync -a "$RAND_CKPT" "$LOCAL_ROOT/random_step7272.safetensors"
rsync -a "$RAND_TABLE" "$LOCAL_ROOT/random_step7272.context_table.json"

echo "[start] job=${SLURM_JOB_ID} indices=${INDICES} output=${OUT_DIR}"

.venv/bin/python scripts/infer.py \
  --config "$ORIG_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_ROOT/orig_step5766.safetensors" \
  --physical_context_table_path "$LOCAL_ROOT/orig_step5766.context_table.json" \
  --output_path "$ORIG_RAW" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260710

.venv/bin/python scripts/infer.py \
  --config "$RAND_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_ROOT/random_step7272.safetensors" \
  --physical_context_table_path "$LOCAL_ROOT/random_step7272.context_table.json" \
  --output_path "$RAND_RAW" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260710

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Original_1400cycle=$ORIG_RAW" \
  --pred "Old_random_C32=$RAND_RAW" \
  --output-dir "$COMPARE_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$COMPARE_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=${OUT_DIR}"
