#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsphy-ours-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

TRAINING_JOB=107549
MODEL_STEP=3100
CONFIG=configs/train/train_lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_high2gpu_$TRAINING_JOB
CKPT=$TRAIN_ROOT/step-$MODEL_STEP.safetensors
TABLE=$TRAIN_ROOT/step-$MODEL_STEP.context_table.json
META=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
ACTIVE=4,8,12,19,3,7,13,18

for required in "$CKPT" "$TABLE" "$META"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

mapfile -t SELECTION < <(.venv/bin/python - "$META" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).open() if line.strip()]
groups = [(4.0, "neither"), (8.0, "red_only"), (12.0, "blue_only"), (19.0, "both")]
selected = []
labels = []
for group, expected_class in groups:
    for color in ("red", "blue"):
        candidates = [
            (index, row)
            for index, row in enumerate(rows)
            if float(row["friction_mu"]) == group
            and row["causal_class"] == expected_class
            and row["button_color"] == color
        ]
        lamp_off = [
            item for item in candidates
            if item[1].get("lamp_before") in (False, 0, "off", "false", "False")
        ]
        pool = lamp_off or candidates
        if not pool:
            raise SystemExit(f"No query for group={group} class={expected_class} color={color}")
        index, row = min(
            pool,
            key=lambda item: (
                abs(float(item[1]["event_window_index"]) - 16.5),
                int(item[1]["action_id"]),
                item[0],
            ),
        )
        selected.append(index)
        labels.append(
            f"{expected_class}:{color}:g{int(group)}:"
            f"event{int(row['event_window_index'])}:a{int(row['action_id'])}"
        )

print(",".join(map(str, selected)))
print(",".join(map(str, selected[0::2])))
print(";".join(labels))
PY
)
test "${#SELECTION[@]}" -eq 3 || { echo "[fatal] invalid query selection" >&2; exit 4; }
SOURCES=${SELECTION[0]}
ADAPT_SOURCES=${SELECTION[1]}
SOURCE_LAYOUT=${SELECTION[2]}

ROOT=results/lightswitch/physicalpress33jitter11to22_maincam_stage1_stage2_v1/methods/ours/step_$MODEL_STEP/seed_20260828
STAGE1_RAW=$ROOT/stage1_raw
STAGE2_RAW=$ROOT/stage2_mean_active_fixedt500_raw
COMPARE=$ROOT/gt_stage1_stage2
GRID=$ROOT/red_blue_grids
SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.safetensors
LOCAL_TABLE=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.context_table.json
mkdir -p "$ROOT" "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" "$GRID" \
  "$SHARED/trained_ckpts" "$MODEL"

(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"

(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then
    rsync -a "$CKPT" "$LOCAL_CKPT"
  fi
  rsync -a "$TABLE" "$LOCAL_TABLE"
) 8>"$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.lock"

cat > "$ROOT/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
model_checkpoint=$CKPT
model_step=$MODEL_STEP
context_table=$TABLE
active_groups=$ACTIVE
source_indices=$SOURCES
source_layout=$SOURCE_LAYOUT
query_initial_lamp=off_preferred
comparison=GT,Stage1_training_time_Z,Stage2_inference_time_Z
stage2_initial_context=mean_of_8_active_contexts
stage2_support=2_physical_press_chunks_per_condition
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_dtype=fp32
stage2_context_regularization=0.001
window=33_original_frames
event_window_index=11_to_22_inclusive
event_definition=generator_recorded_physical_button_trigger_only
camera=main_only_no_wrist
frame_stride=1
fps=30
EOF

SOURCE_LIST=$(printf '%s' "$SOURCES" | tr ',' ' ')
MISSING_STAGE1=
for source in $SOURCE_LIST; do
  stage1_video=$(find "$STAGE1_RAW" -maxdepth 1 -type f \
    -name "$(printf 'sample%04d_*' "$source").mp4" -print -quit)
  if [[ -n "$stage1_video" ]] && ffprobe -v error -show_entries format=duration \
      -of default=noprint_wrappers=1:nokey=1 "$stage1_video" >/dev/null 2>&1; then
    echo "[resume] stage1 source=$source already complete"
    continue
  fi
  if [[ -z "$MISSING_STAGE1" ]]; then
    MISSING_STAGE1=$source
  else
    MISSING_STAGE1=$MISSING_STAGE1,$source
  fi
done

if [[ -n "$MISSING_STAGE1" ]]; then
  .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" \
    --dataset_base_path "$BASE" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --frame_stride 1 \
    --output_path "$STAGE1_RAW" \
    --sample_indices "$MISSING_STAGE1" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 30 \
    --quality 6 \
    --seed 20260828
else
  echo "[resume] all stage1 query videos already complete"
fi

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --dataset_metadata_path "$META" \
  --dataset_base_path "$BASE" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_lightswitch_per_condition 2 \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$ROOT/context_trajectory.jsonl" \
  --resume_context_trajectory \
  --stage2_fixed_timestep_index 500 \
  --frame_stride 1 \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$ROOT/internal_comparisons_unused" \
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
  --seed 20260828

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
  --trajectory-path "$ROOT/context_trajectory.jsonl" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$ADAPT_SOURCES" \
  --output-png "$ROOT/context_trajectory_pca.png" \
  --output-svg "$ROOT/context_trajectory_pca.svg" \
  --output-csv "$ROOT/context_trajectory_summary.csv" \
  --title "LightSwitch physical-press step $MODEL_STEP: inference-time Z from active mean"

IFS=, read -r -a SOURCE_ARRAY <<< "$SOURCES"
LABELS=(neither red_only blue_only both)
for i in 0 1 2 3; do
  red_index=${SOURCE_ARRAY[$((2 * i))]}
  blue_index=${SOURCE_ARRAY[$((2 * i + 1))]}
  red_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  test -n "$red_file" -a -n "$blue_file" || {
    echo "[fatal] missing comparison class=${LABELS[$i]} red=$red_file blue=$blue_file" >&2
    exit 5
  }
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/${LABELS[$i]}_red_top_blue_bottom_gt_stage1_stage2.mp4"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/comparison_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/grid_videos.txt"
echo "[done] comparisons=$(wc -l < "$ROOT/comparison_videos.txt") grids=$(wc -l < "$ROOT/grid_videos.txt") root=$ROOT"
