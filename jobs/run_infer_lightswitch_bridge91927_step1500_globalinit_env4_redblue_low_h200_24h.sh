#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls91927-ginit-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=91927
STEP=1500
CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_global_bridge_from90299_stage1_4300.yaml
TRAIN_OUT=outputs/lightswitch_fixedclose_nopause_environment4_c32_global_bridge_from90299_4300_91927
CKPT=$TRAIN_OUT/step-1500.safetensors
TABLE=$TRAIN_OUT/step-1500.context_table.json
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot

# Red then blue for each environment: neither, red-only, blue-only, both.
SOURCES=1,0,23,21,28,29,37,36
ACTIVE=0,1,2,3
OUT_DIR=outputs/infer_lightswitch_bridge91927_step1500_globalinit_env4_redblue_${SLURM_JOB_ID}
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_globalinit_raw
COMPARE=$OUT_DIR/gt_stage1_stage2
GRID=$OUT_DIR/environment_redblue_grids
LOCAL_ROOT=/tmp/$USER/lightswitch_bridge91927_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" "$GRID" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
checkpoint=$CKPT
context_table=$TABLE
stage1_context=environment_endpoint
stage2_initial_context=stored_global_context
source_indices=$SOURCES
source_layout=env0_red,env0_blue,env1_red,env1_blue,env2_red,env2_blue,env3_red,env3_blue
stage2_support=8_balanced_chunks_per_environment
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_dtype=fp32
frame_stride=3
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
  --seed 20260724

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
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_initial_context_global \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_pca_internal.svg" \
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
  --seed 20260724

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1_endpoint=$STAGE1_RAW" \
  --pred "Stage2_global_TTT=$STAGE2_RAW" \
  --output-dir "$COMPARE" \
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
  --output-csv "$OUT_DIR/context_trajectory_summary.csv" \
  --title "LightSwitch bridge job 91927 step 1500: Stage2 from stored global context" \
  --parameter-label "environment"

for spec in \
  "0 neither 1 0" \
  "1 red_only 23 21" \
  "2 blue_only 28 29" \
  "3 both 37 36"; do
  read -r env label red_index blue_index <<< "$spec"
  red_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  if [ -z "$red_file" ] || [ -z "$blue_file" ]; then
    echo "Missing comparison video for environment $env: red=$red_file blue=$blue_file" >&2
    exit 1
  fi
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/environment${env}_${label}_red_top_blue_bottom_gt_stage1_stage2.mp4"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
