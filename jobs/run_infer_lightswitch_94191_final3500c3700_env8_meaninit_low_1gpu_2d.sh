#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls94191fne
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=${TRAINING_JOB:-94191}
MODEL_STEP=${MODEL_STEP:-3500}
CONTEXT_STEP=${CONTEXT_STEP:-3700}
CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_environment8_c32_model300_alternating200_independent_windows_stage1_16300.yaml
FROZEN_ROOT=${FROZEN_ROOT:-outputs/frozen_eval_checkpoints/94191/final_model3500_context3700}
CKPT=${CKPT:-$FROZEN_ROOT/model-step-${MODEL_STEP}.safetensors}
TABLE=${TABLE:-$FROZEN_ROOT/context-step-${CONTEXT_STEP}.context_table.json}
META=data/lightswitch_randominitial_absolute_eef_environment8_bwm_10fps41_20260729/environment8_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot

# One event-covering query per latent; each real environment has a red/blue pair.
SOURCES=21,312,70,49,14,90,0,107
ACTIVE=0,1,2,3,4,5,6,7
OUT_DIR=outputs/infer_lightswitch_${TRAINING_JOB}_final_m${MODEL_STEP}_c${CONTEXT_STEP}_env8_meaninit_gt_stage1_stage2_${SLURM_JOB_ID}
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_meaninit_raw
COMPARE=$OUT_DIR/gt_stage1_stage2
GRID=$OUT_DIR/environment_redblue_grids
LOCAL_ROOT=/tmp/$USER/lightswitch_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model-step-${MODEL_STEP}.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context-step-${CONTEXT_STEP}.context_table.json

[[ -s "$CKPT" ]] || { echo "Missing frozen model: $CKPT" >&2; exit 3; }
[[ -s "$TABLE" ]] || { echo "Missing frozen context table: $TABLE" >&2; exit 3; }
mkdir -p "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" "$GRID" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
model_checkpoint=$CKPT
model_step=$MODEL_STEP
context_table=$TABLE
context_step=$CONTEXT_STEP
source_indices=$SOURCES
source_layout=C0_neither_red,C1_neither_blue,C2_red_only_red,C3_red_only_blue,C4_blue_only_red,C5_blue_only_blue,C6_both_red,C7_both_blue
stage1_context=true_latent_group_endpoint
stage2_initial_context=mean_of_all_8_learned_contexts
stage2_support=all_windows_from_query_episode
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
frame_stride=3
comparison=GT,Stage1,Stage2_TTT
EOF

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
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
  --seed 20260731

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
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_pca_internal.svg" \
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
  --seed 20260731

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_TTT=$STAGE2_RAW" \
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
  --title "LightSwitch job 94191 final model 3500 context 3700: Stage2 from table mean" \
  --parameter-label "latent group"

for spec in \
  "neither 21 312" \
  "red_only 70 49" \
  "blue_only 14 90" \
  "both 0 107"; do
  read -r label red_index blue_index <<< "$spec"
  red_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  if [[ -z "$red_file" || -z "$blue_file" ]]; then
    echo "Missing comparison video for $label: red=$red_file blue=$blue_file" >&2
    exit 1
  fi
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/${label}_red_top_blue_bottom_gt_stage1_stage2.mp4"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
