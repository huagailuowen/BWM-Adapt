#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev-ood23-30-r32
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

# One support/query per OOD friction group. Override SUPPORT_ACTION=9 to use
# the highest-force A500 videos; the default preserves the action-5 baseline.
SUPPORT_ACTION=${SUPPORT_ACTION:-5}
case "$SUPPORT_ACTION" in
  5)
    SOURCE_0=5
    SOURCE_1=14
    SOURCE_2=23
    SOURCE_3=32
    SUPPORT_AMPLITUDE=A260
    ;;
  9)
    SOURCE_0=8
    SOURCE_1=17
    SOURCE_2=26
    SOURCE_3=35
    SUPPORT_AMPLITUDE=A500
    ;;
  *)
    echo "Unsupported SUPPORT_ACTION=$SUPPORT_ACTION; choose 5 or 9." >&2
    exit 2
    ;;
esac
SOURCES=$SOURCE_0,$SOURCE_1,$SOURCE_2,$SOURCE_3
ACTIVE=0.002,0.034,0.075,0.1225,0.2,0.05,0.018,0.1475,0.0975,0.0625,0.042,0.11,0.026,0.135,0.01,0.172222,0.085,0.07,0.08,0.0575,0.09,0.0468,0.1025,0.0388,0.115,0.0308,0.1275,0.0228,0.14,0.0148,0.155556,0.0068,0.183333,0.0725,0.0775
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_mu023_025_028_030_fric80_9action_hidden_lerobot_2026-07-16_hai-machine
CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json

OUT_DIR=outputs/infer_event80_mu023_030_origin_randomc32_stage2_x5fp32_support_a${SUPPORT_ACTION}_grid_${SLURM_JOB_ID}
META_DIR=$OUT_DIR/metadata_65_105
META=$META_DIR/train.jsonl
STAGE2_RAW=$OUT_DIR/stage2_raw
SUPPORT_COMPARE=$OUT_DIR/support_gt_inference
TRANSFER_ROOT=$OUT_DIR/same_friction_other_actions
LOCAL_ROOT=/tmp/$USER/bwm_event80_ood23_30_r32_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
MODEL_LOCK=$SHARED_ROOT/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json
LOCAL_CONFIG=$LOCAL_ROOT/eval_config.yaml

mkdir -p "$OUT_DIR" "$META_DIR" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_cases.tsv" <<EOF
column	split	mu	action_id	sample_index	window
1	OOD	0.23	$SUPPORT_ACTION	$SOURCE_0	65-105
2	OOD	0.25	$SUPPORT_ACTION	$SOURCE_1	65-105
3	OOD	0.28	$SUPPORT_ACTION	$SOURCE_2	65-105
4	OOD	0.30	$SUPPORT_ACTION	$SOURCE_3	65-105
EOF

cat > "$OUT_DIR/evaluation_source.txt" <<EOF
model=original_random_C32
config=$CONFIG
checkpoint=$CKPT
context_table=$TABLE
dataset=$BASE
support_action_id=$SUPPORT_ACTION
support_amplitude=$SUPPORT_AMPLITUDE
stage2_context_initialization=mean_of_training_context_table
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
stage2_context_clamp=0.0,1.0
EOF

# Build one fixed 41-frame 65-105 chunk for every episode. The runtime config
# intentionally keeps the original training action statistics.
.venv/bin/python scripts/prepare_push_box_70fric_bwm_dataset.py \
  --source-root "$BASE" \
  --output-dir "$META_DIR" \
  --num-frames 41 \
  --train-chunks-per-episode 1 \
  --chunk-start-mode push_full \
  --push-full-pre-offsets 5 \
  --source-split event_tap_mu023_025_028_030_9action_hidden \
  --task-name libero_push_box_event_tap_ood_physical_observation \
  > "$OUT_DIR/metadata_summary.stdout.json"

sed \
  -e "s|dataset_base_path: .*|dataset_base_path: \"$BASE\"|" \
  -e "s|dataset_metadata_path: .*|dataset_metadata_path: \"$META\"|" \
  "$CONFIG" > "$LOCAL_CONFIG"

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    echo "[stage] populate shared Wan model cache $LOCAL_MODEL"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache $LOCAL_MODEL"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

echo "[start] OOD mu=0.23,0.25,0.28,0.30 support_action=$SUPPORT_ACTION amplitude=$SUPPORT_AMPLITUDE sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$LOCAL_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/full_table_context_trajectory.svg" \
  --sample_indices "$SOURCES" \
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
  --seed 20260716

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Inference_time_TTT=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/analyze_context_endpoints_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "" \
  --ood-indices "$SOURCES" \
  --output-svg "$OUT_DIR/active_table_training_circles_inference_triangles.svg" \
  --output-csv "$OUT_DIR/context_endpoint_pca.csv" \
  --title "Original random C32: OOD inference endpoints from action-$SUPPORT_ACTION support"

# Reuse each final inference-time Z on all eight other actions at the same mu.
.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$LOCAL_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --source_indices "$SOURCES" \
  --targets_per_source 8 \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260716

for path in "$TRANSFER_ROOT"/grids/*_2x5_gt_transfer.mp4; do
  [ -e "$path" ] || continue
  mv "$path" "${path/_2x5_/_2x8_}"
done

mapfile -t SUPPORT_VIDEOS < <(find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -print | sort)
if [ "${#SUPPORT_VIDEOS[@]}" -ne 4 ]; then
  echo "Expected four support comparison videos, found ${#SUPPORT_VIDEOS[@]}" >&2
  exit 4
fi
ffmpeg -hide_banner -loglevel warning -y \
  -i "${SUPPORT_VIDEOS[0]}" -i "${SUPPORT_VIDEOS[1]}" \
  -i "${SUPPORT_VIDEOS[2]}" -i "${SUPPORT_VIDEOS[3]}" \
  -filter_complex '[0:v][1:v][2:v][3:v]hstack=inputs=4[v]' \
  -map '[v]' -an -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p \
  "$OUT_DIR/gt_inference_time_2x4_grid.mp4"

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"
