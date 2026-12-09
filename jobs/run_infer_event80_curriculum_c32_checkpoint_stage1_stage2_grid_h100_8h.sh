#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-c32-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 {ref2k|jitter5}" >&2
  exit 2
fi

VARIANT=$1
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

case "$VARIANT" in
  ref2k)
    LABEL=shared_initial5_refine2000_step6815
    CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_shared_initial5_refine2000_stage1_20groups_twonew_18300.yaml
    CKPT=outputs/curc32sref2ktwonew_89029/step-6815.safetensors
    TABLE=outputs/curc32sref2ktwonew_89029/step-6815.context_table.json
    ;;
  jitter5)
    LABEL=initial5_jitter005_step7000
    CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_initial5_jitter005_stage1_20groups_twonew_16300.yaml
    CKPT=outputs/curc32jit5twonew_89030/step-7000.safetensors
    TABLE=outputs/curc32jit5twonew_89030/step-7000.context_table.json
    ;;
  *)
    echo "unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

ID_SOURCES=101,494
OOD_SOURCES=263,625
ALL_SOURCES=$ID_SOURCES,$OOD_SOURCES
ACTIVE=0.002,0.034,0.075,0.1225,0.2,0.05,0.018,0.1475,0.0975,0.0625,0.042,0.11,0.026,0.135,0.01,0.172222,0.085,0.07,0.08,0.0575
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine

OUT_DIR=outputs/infer_event80_"$VARIANT"_stage1_stage2_x5fp32_grid_4mu_"$SLURM_JOB_ID"
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_raw
SUPPORT_COMPARE=$OUT_DIR/support_gt_stage1_stage2
TRANSFER_ROOT=$OUT_DIR/same_friction_other_actions
LOCAL_ROOT=/tmp/$USER/bwm_event80_"$VARIANT"_eval_"$SLURM_JOB_ID"
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
MODEL_LOCK=$SHARED_ROOT/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json
mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/support_selection.tsv" <<'EOF'
split	mu	action_id	sample_index	world_displacement_m	pixel_displacement_f65_f105
ID	0.0180	1	101	0.23159	36.60
ID	0.0975	4	494	0.17638	28.62
OOD	0.0436	3	263	0.23659	39.70
OOD	0.1300	5	625	0.19859	32.71
EOF

cat > "$OUT_DIR/evaluation_source.txt" <<EOF
variant=$VARIANT
label=$LABEL
config=$CONFIG
checkpoint=$CKPT
context_table=$TABLE
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
EOF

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

echo "[start] variant=$VARIANT sources=$ALL_SOURCES output=$OUT_DIR"

# Stage1 uses each table entry directly. For held-out frictions this is the
# untouched shared/default table entry, so it remains a no-TTT baseline.
.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --output_path "$STAGE1_RAW" \
  --sample_indices "$ALL_SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260710

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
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
  --sample_indices "$ALL_SOURCES" \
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
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_x5_FP32=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$ALL_SOURCES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$ID_SOURCES" \
  --ood-indices "$OOD_SOURCES" \
  --output-svg "$OUT_DIR/active_table_context_trajectory.svg" \
  --output-csv "$OUT_DIR/context_direction_summary.csv" \
  --title "$LABEL: Stage2 x5 FP32 C trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --source_indices "$ALL_SOURCES" \
  --targets_per_source 9 \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260710

for path in "$TRANSFER_ROOT"/grids/*_2x5_gt_transfer.mp4; do
  [ -e "$path" ] || continue
  new_path=$(printf '%s' "$path" | sed 's/_2x5_/_2x9_/')
  mv "$path" "$new_path"
done

for path in "$TRANSFER_ROOT"/grids/*.mp4; do
  [ -e "$path" ] || continue
  base=$(basename "$path")
  case "$base" in
    ID_*|OOD_*) continue ;;
    source0101_*|source0494_*) prefix=ID ;;
    source0263_*|source0625_*) prefix=OOD ;;
    *) continue ;;
  esac
  mv "$path" "$TRANSFER_ROOT/grids/"$prefix"_"$base
done

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"
