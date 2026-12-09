#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-b8-rnd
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

VARIANT=${EVAL_VARIANT:?Set EVAL_VARIANT to joint or absolute_eef}
case "$VARIANT" in
  joint)
    TRAINING_JOB=90299
    STEP=3696
    CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
    CKPT=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299/step-3696.safetensors
    TABLE=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299/step-3696.context_table.json
    META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
    BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
    ROOT=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429
    ;;
  absolute_eef)
    TRAINING_JOB=90325
    STEP=3694
    CONFIG=configs/train/train_lightswitch_fixedclose_nopause_absolute_eef_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
    CKPT=outputs/lightswitch_fixedclose_nopause_absolute_eef_environment4_c32_model1000_alt200_pergpu16_high2gpu_90325/step-3694.safetensors
    TABLE=outputs/lightswitch_fixedclose_nopause_absolute_eef_environment4_c32_model1000_alt200_pergpu16_high2gpu_90325/step-3694.context_table.json
    META=data/lightswitch_fixedclose_nopause_absolute_eef_bwm_10fps41_20260716/environment4_train.jsonl
    BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_absolute_eef_200eps_hai-machine_lerobot
    ROOT=outputs/infer_lightswitch_90325_step3694_absolute_eef_stage1_stage2_grid_pca_90428
    ;;
  *)
    echo "Unsupported EVAL_VARIANT=$VARIANT" >&2
    exit 2
    ;;
esac

SOURCES=869,775,675,632
ACTIVE=0,1,2,3
OUT_DIR=$ROOT/stage2_balanced8_randomshared_fixed_t500_80step_${SLURM_JOB_ID}
STAGE1_RAW=$ROOT/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_raw
SUPPORT_COMPARE=$OUT_DIR/support_gt_stage1_stage2
TRANSFER_ROOT=$OUT_DIR/same_environment_other_episodes
LOCAL_ROOT=/tmp/$USER/lightswitch_${TRAINING_JOB}_balanced8_randomshared_t500_80_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$STAGE2_RAW" "$SUPPORT_COMPARE" "$TRANSFER_ROOT/raw" \
  "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
variant=$VARIANT
checkpoint=$CKPT
context_table=$TABLE
source_indices=$SOURCES
active_groups=$ACTIVE
comparison=GT,Stage1,Stage2_TTT_balanced8_randomshared_t500_80step
stage2_support=8_chunks_red_blue_x_initial_lamp_off_on
stage2_environment0_fallback=4_blue_off_plus_4_red_off
stage2_initial_context=shared_uniform_random_seed_20260718
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_dtype=fp32
frame_stride=3
grid_targets_per_source=5
EOF

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_lightswitch_per_condition 2 \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_random_shared \
  --ttt_initial_context_random_seed 20260718 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --stage2_fixed_timestep_index 500 \
  --frame_stride 3 \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 80 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260717

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_TTT_balanced8_t500_80=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$SOURCES" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/context_trajectory_pca.svg" \
  --output-csv "$OUT_DIR/context_trajectory_active_summary.csv" \
  --title "LightSwitch job $TRAINING_JOB step $STEP ($VARIANT): balanced 8 chunks, shared random init, fixed t=500, 80 steps" \
  --parameter-label "environment"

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
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260717

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") output=$OUT_DIR"
