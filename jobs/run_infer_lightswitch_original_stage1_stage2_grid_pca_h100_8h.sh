#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-orig-eval
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 {env4|group40}" >&2
  exit 2
fi

VARIANT=$1
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

case "$VARIANT" in
  env4)
    LABEL=environment4_step4180
    CONFIG=configs/train/train_lightswitch_environment4_grouped_c32_alternating_stage1_16300.yaml
    CKPT=outputs/lightswitch_env4_c32_10fps_stage1_v2_pad14_89783/step-4180.safetensors
    TABLE=outputs/lightswitch_env4_c32_10fps_stage1_v2_pad14_89783/step-4180.context_table.json
    META=data/lightswitch_bwm_10fps41_20260714/environment4_train.jsonl
    SOURCES=36,26,108,43
    ACTIVE=0,1,2,3
    ;;
  group40)
    LABEL=group40_oldrandom_step4184
    CONFIG=configs/train/train_lightswitch_group40_curriculum_c32_oldrandom_stage1_16300.yaml
    CKPT=outputs/lightswitch_group40_c32_oldrandom_10fps_stage1_v2_pad14_89784/step-4184.safetensors
    TABLE=outputs/lightswitch_group40_c32_oldrandom_10fps_stage1_v2_pad14_89784/step-4184.context_table.json
    META=data/lightswitch_bwm_10fps41_20260714/group40_train.jsonl
    SOURCES=36,553,225,60
    ACTIVE=0,10,20,29,39,15,5,34,24,18,22,13,26,8,31,3,36,19,21,17
    ;;
  *)
    echo "unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_200eps_hai-machine_lerobot
OUT_DIR=outputs/infer_lightswitch_original_${VARIANT}_stage1_stage2_grid_pca_${SLURM_JOB_ID}
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_raw
SUPPORT_COMPARE=$OUT_DIR/support_gt_stage1_stage2
TRANSFER_ROOT=$OUT_DIR/same_group_other_episodes
LOCAL_ROOT=/tmp/$USER/lightswitch_${VARIANT}_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
MODEL_LOCK=$SHARED_ROOT/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json
mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
variant=$VARIANT
label=$LABEL
config=$CONFIG
checkpoint=$CKPT
context_table=$TABLE
source_indices=$SOURCES
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
grid_target_selection=distinct_episodes
frame_stride=3
EOF

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"
echo "[start] variant=$VARIANT sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260715

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_episode \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --frame_stride 3 \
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
  --fps 10 \
  --quality 6 \
  --seed 20260715

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_TTT=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6

.venv/bin/python scripts/analyze_lightswitch_context_trajectory_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$SOURCES" \
  --output-png "$OUT_DIR/context_table_stage2_trajectory_pca.png" \
  --output-svg "$OUT_DIR/context_table_stage2_trajectory_pca.svg" \
  --output-csv "$OUT_DIR/context_trajectory_summary.csv" \
  --title "LightSwitch $LABEL: Stage1 C table and Stage2 TTT trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --frame_stride 3 \
  --source_indices "$SOURCES" \
  --targets_per_source 5 \
  --target_selection distinct_episodes \
  --target_min_covered_events 1 \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260715

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
echo "[summary] variant=$VARIANT supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") output=$OUT_DIR"
