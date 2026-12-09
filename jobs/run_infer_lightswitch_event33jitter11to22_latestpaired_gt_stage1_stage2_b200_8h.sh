#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsjitautoev
#SBATCH -p yejin
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=101383
CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event33jitter11to22_group20_c32_3wave1400_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_randominitial_abs_eef_event33jitter11to22_group20_c32_3wave1400_high2gpu_${TRAINING_JOB}
META=data/lightswitch_randominitial_absolute_eef_event33jitter11to22_group20_20260819/event_jitter_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot

# Select the largest step for which both model and C table are present.
mapfile -t PAIR < <(.venv/bin/python - "$TRAIN_ROOT" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
models = {}
for path in root.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", path.name)
    if match and path.stat().st_size > 0:
        models[int(match.group(1))] = path
tables = {}
for path in root.glob("step-*.context_table.json"):
    match = re.fullmatch(r"step-(\d+)\.context_table\.json", path.name)
    if match and path.stat().st_size > 0:
        tables[int(match.group(1))] = path
common = sorted(set(models) & set(tables))
if not common:
    raise SystemExit(f"No paired model/context checkpoint under {root}")
step = common[-1]
print(step)
print(models[step])
print(tables[step])
PY
)
[[ ${#PAIR[@]} -eq 3 ]] || { echo "Invalid checkpoint selection: ${PAIR[*]-}" >&2; exit 3; }
MODEL_STEP=${PAIR[0]}
CONTEXT_STEP=$MODEL_STEP
CKPT=${PAIR[1]}
TABLE=${PAIR[2]}

# Three active groups from each of the four causal environments, in the exact
# curriculum order recorded by training job 101383.
ACTIVE=1,5,11,19,3,6,14,17,2,8,10,15

# Red then blue for each environment. Every query starts with lamp_off.
# neither: ep11/g2, red_only: ep5/g7, blue_only: ep2/g11, both: ep0/g19.
SOURCES=89,88,41,43,16,20,3,1
ADAPT_SOURCES=89,41,16,3
OUT_DIR=outputs/infer_lightswitch_event33jitter11to22_latestpaired_m${MODEL_STEP}_gt_stage1_stage2_${SLURM_JOB_ID}
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_RAW=$OUT_DIR/stage2_mean_active_fixedt500_raw
COMPARE=$OUT_DIR/gt_stage1_stage2
GRID=$OUT_DIR/environment_redblue_grids
LOCAL_ROOT=/tmp/$USER/lightswitch_event33jitter11to22_m${MODEL_STEP}_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model-step-${MODEL_STEP}.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context-step-${CONTEXT_STEP}.context_table.json

[[ -s "$CKPT" ]] || { echo "Missing model checkpoint: $CKPT" >&2; exit 3; }
[[ -s "$TABLE" ]] || { echo "Missing context table: $TABLE" >&2; exit 3; }
mkdir -p "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" "$GRID" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
checkpoint_selection=largest_exact_paired_step_after_training_terminal_state
model_checkpoint=$CKPT
model_step=$MODEL_STEP
context_table=$TABLE
context_step=$CONTEXT_STEP
source_indices=$SOURCES
source_layout=neither_red,neither_blue,red_only_red,red_only_blue,blue_only_red,blue_only_blue,both_red,both_blue
active_groups=$ACTIVE
query_initial_lamp=off
comparison=GT,Stage1_endpoint,Stage2_TTT
stage2_initial_context=mean_of_12_active_contexts
stage2_support=2_chunks_per_red_blue_x_initial_lamp_off_on_condition
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_dtype=fp32
stage2_context_regularization=0.001
window=33_frames_event_index_jittered_11_to_22
frame_stride=1
fps=30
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
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 1 \
  --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 30 \
  --quality 6 \
  --seed 20260821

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
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --stage2_fixed_timestep_index 500 \
  --frame_stride 1 \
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
  --fps 30 \
  --quality 6 \
  --seed 20260821

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_TTT=$STAGE2_RAW" \
  --output-dir "$COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 30 \
  --quality 6

.venv/bin/python scripts/analyze_lightswitch_context_endpoints_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$ADAPT_SOURCES" \
  --output-png "$OUT_DIR/context_trajectory_pca.png" \
  --output-svg "$OUT_DIR/context_trajectory_pca.svg" \
  --output-csv "$OUT_DIR/context_trajectory_summary.csv" \
  --title "LightSwitch event33 jitter11-22 paired step ${MODEL_STEP}: Stage2 from active mean"

for spec in \
  "neither 89 88" \
  "red_only 41 43" \
  "blue_only 16 20" \
  "both 3 1"; do
  read -r label red_index blue_index <<< "$spec"
  red_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  [[ -n "$red_file" && -n "$blue_file" ]] || {
    echo "Missing comparison for $label: red=$red_file blue=$blue_file" >&2
    exit 4
  }
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/${label}_red_top_blue_bottom_gt_stage1_stage2.mp4"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] model_step=$MODEL_STEP comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
