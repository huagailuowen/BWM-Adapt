#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsphy-pool-eval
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

MODEL_STEP=3289
CONFIG=configs/train/train_lightswitch_physicalpress33jitter11to22_maincam_active12_standard_pooled_wm_2gpu_24h.yaml
CKPT=outputs/method_benchmarks/lightswitch_physicalpress33jitter11to22_maincam/standard_pooled_wm/seed_20260827/checkpoints/step-$MODEL_STEP.safetensors
META=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
ROOT=results/lightswitch/physicalpress33jitter11to22_maincam_stage1_stage2_v1/methods/standard_pooled_wm/step_$MODEL_STEP/seed_20260828
RAW=$ROOT/raw
COMPARE=$ROOT/gt_pooled
GRID=$ROOT/red_blue_grids

for required in "$CKPT" "$META"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
mkdir -p "$ROOT" "$RAW" "$COMPARE" "$GRID"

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
print(";".join(labels))
PY
)
test "${#SELECTION[@]}" -eq 2 || { echo "[fatal] invalid query selection" >&2; exit 4; }
SOURCES=${SELECTION[0]}
SOURCE_LAYOUT=${SELECTION[1]}
SOURCE_LIST=$(printf '%s' "$SOURCES" | tr ',' ' ')

SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/lightswitch-physicalpress-pooled-step-$MODEL_STEP.safetensors
mkdir -p "$MODEL" "$SHARED/trained_ckpts"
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
) 8>"$SHARED/trained_ckpts/lightswitch-physicalpress-pooled-step-$MODEL_STEP.lock"

cat > "$ROOT/evaluation_manifest.txt" <<EOF
model_checkpoint=$CKPT
model_step=$MODEL_STEP
source_indices=$SOURCES
source_layout=$SOURCE_LAYOUT
method=standard_pooled_world_model
adaptation=none
comparison=GT,Standard_Pooled_WM
window=33_original_frames
event_window_index=11_to_22_inclusive
event_definition=generator_recorded_physical_button_trigger_only
camera=main_only_no_wrist
frame_stride=1
fps=30
EOF

MISSING_CSV=
for source in $SOURCE_LIST; do
  video=$(find "$RAW" -maxdepth 1 -type f \
    -name "$(printf 'sample%04d_*' "$source").mp4" -print -quit)
  if [[ -n "$video" ]] && ffprobe -v error -show_entries format=duration \
      -of default=noprint_wrappers=1:nokey=1 "$video" >/dev/null 2>&1; then
    echo "[resume] pooled source=$source already complete"
    continue
  fi
  if [[ -z "$MISSING_CSV" ]]; then
    MISSING_CSV=$source
  else
    MISSING_CSV=$MISSING_CSV,$source
  fi
done

if [[ -n "$MISSING_CSV" ]]; then
  echo "[run] pooled missing_sources=$MISSING_CSV"
  .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" \
    --dataset_base_path "$BASE" \
    --frame_stride 1 \
    --output_path "$RAW" \
    --sample_indices "$MISSING_CSV" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 30 \
    --quality 6 \
    --seed 20260828
else
  echo "[resume] all pooled query videos already complete"
fi

for source in $SOURCE_LIST; do
  video=$(find "$RAW" -maxdepth 1 -type f \
    -name "$(printf 'sample%04d_*' "$source").mp4" -print -quit)
  test -n "$video" || { echo "[fatal] missing pooled video source=$source" >&2; exit 5; }
  ffprobe -v error -show_entries format=duration \
    -of default=noprint_wrappers=1:nokey=1 "$video" >/dev/null
done

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Standard_Pooled_WM=$RAW" \
  --output-dir "$COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 30 \
  --quality 6

IFS=, read -r -a SOURCE_ARRAY <<< "$SOURCES"
LABELS=(neither red_only blue_only both)
for i in 0 1 2 3; do
  red_index=${SOURCE_ARRAY[$((2 * i))]}
  blue_index=${SOURCE_ARRAY[$((2 * i + 1))]}
  red_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$COMPARE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  test -n "$red_file" -a -n "$blue_file" || {
    echo "[fatal] missing comparison class=${LABELS[$i]}" >&2
    exit 6
  }
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/${LABELS[$i]}_red_top_blue_bottom_gt_pooled.mp4"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/comparison_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/grid_videos.txt"
echo "[done] comparisons=$(wc -l < "$ROOT/comparison_videos.txt") grids=$(wc -l < "$ROOT/grid_videos.txt") root=$ROOT"
