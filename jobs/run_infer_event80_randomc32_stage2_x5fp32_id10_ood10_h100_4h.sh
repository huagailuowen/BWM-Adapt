#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-r32-x5f32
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

ID_INDICES=5,105,205,305,355,425,495,595,695,795
OOD_INDICES=15,95,175,265,345,455,535,625,705,785
ALL_INDICES=${ID_INDICES},${OOD_INDICES}
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json
ACTIVE=0.002,0.034,0.075,0.1225,0.2,0.05,0.018,0.1475,0.0975,0.0625,0.042,0.11,0.026,0.135,0.01,0.172222,0.085,0.07,0.08,0.0575,0.09,0.0468,0.1025,0.0388,0.115,0.0308,0.1275,0.0228,0.14,0.0148,0.155556,0.0068,0.183333,0.0725,0.0775
STAGE1_RAW=outputs/infer_event80_orig1400_vs_randomc32_stage1_10common_89086/randomc32_raw

OUT_DIR=outputs/infer_event80_randomc32_stage2_x5fp32_id10_ood10_${SLURM_JOB_ID}
STAGE2_RAW=${OUT_DIR}/stage2_raw
LOCAL_ROOT=/tmp/${USER}/bwm_event80_r32_x5f32_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$STAGE2_RAW" "$OUT_DIR/id_gt_stage1_stage2" "$OUT_DIR/ood_gt_stage2" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

if [ ! -d "$STAGE1_RAW" ]; then
  echo "Missing Stage1 predictions: ${STAGE1_RAW}" >&2
  exit 3
fi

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
rsync -a "$TABLE" "$LOCAL_ROOT/step-7272.context_table.json"

echo "[start] random-C32 x5 FP32-C schedule=3.0:10,1.5:10,0.5:10,0.15:10 output=${OUT_DIR}"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_ROOT/step-7272.safetensors" \
  --stage2_ckpt_path "$LOCAL_ROOT/step-7272.safetensors" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ROOT/step-7272.context_table.json" \
  --ttt_context_table_path "$LOCAL_ROOT/step-7272.context_table.json" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/full_table_context_trajectory.svg" \
  --sample_indices "$ALL_INDICES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260710

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" --pred "Stage2_x5_FP32=$STAGE2_RAW" \
  --output-dir "$OUT_DIR/id_gt_stage1_stage2" --indices "$ID_INDICES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_x5_FP32=$STAGE2_RAW" \
  --output-dir "$OUT_DIR/ood_gt_stage2" --indices "$OOD_INDICES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_ROOT/step-7272.context_table.json" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$ID_INDICES" --ood-indices "$OOD_INDICES" \
  --output-svg "$OUT_DIR/active_table_context_trajectory.svg" \
  --output-csv "$OUT_DIR/context_direction_summary.csv" \
  --title "Random C32 x5 FP32: ID and held-out C trajectories"

find "$OUT_DIR/id_gt_stage1_stage2" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/id_videos.txt"
find "$OUT_DIR/ood_gt_stage2" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/ood_videos.txt"
echo "[summary] id=$(wc -l < "$OUT_DIR/id_videos.txt") ood=$(wc -l < "$OUT_DIR/ood_videos.txt") output=${OUT_DIR}"
