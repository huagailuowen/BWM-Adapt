#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsev-xfer
#SBATCH -p yejin
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

PARENT_JOB=95707
MODEL_STEP=4100
CONTEXT_STEP=4300
CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event33_group20_c32_3wave1400_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_randominitial_abs_eef_event33_group20_c32_3wave1400_high4gpu_95498
CKPT=$TRAIN_ROOT/step-4100.safetensors
TABLE=$TRAIN_ROOT/phase-0802-1738-step-004300-all_context-curriculum_phase_end.context_table.json
META=data/lightswitch_randominitial_absolute_eef_event33_group20_20260801/event_centered_group20_train.jsonl
ROOT=outputs/infer_lightswitch_event33_m4100_c4300_gt_stage1_stage2_95707
TRAJECTORY=$ROOT/context_trajectory.jsonl
SOURCES=89,41,16,3
ACTIVE=1,6,13,19,0,7,11,17,2,9,12,18
TRANSFER=$ROOT/environment_support_to_unseen
RAW=$TRANSFER/stage2_adapted_raw
GRIDS=$TRANSFER/gt_vs_stage2_2x5_grids
TARGET_PLAN=$TRANSFER/unseen_target_plan.json
LOCAL_ROOT=/tmp/$USER/lightswitch_event33_95707_xfer_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED_ROOT/trained_ckpts/lightswitch-event33-step-${MODEL_STEP}.safetensors
CKPT_LOCK=$SHARED_ROOT/trained_ckpts.lock

[[ -s "$CKPT" ]] || { echo "Missing model checkpoint: $CKPT" >&2; exit 3; }
[[ -s "$TABLE" ]] || { echo "Missing context table: $TABLE" >&2; exit 3; }
[[ -s "$TRAJECTORY" ]] || { echo "Missing completed Stage2 trajectory: $TRAJECTORY" >&2; exit 3; }
mkdir -p "$RAW" "$GRIDS" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then
    mkdir -p "$(dirname "$LOCAL_CKPT")"
    for candidate in \
      /tmp/$USER/lightswitch_event33_95707_xfer_95736/model-step-4100.safetensors \
      /tmp/$USER/lightswitch_event33_m4100_c4300_95707/model-step-4100.safetensors; do
      if [[ -s "$candidate" ]]; then
        ln "$candidate" "$LOCAL_CKPT"
        break
      fi
    done
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT" "$LOCAL_CKPT"
  fi
) 8>"$CKPT_LOCK"

# Select five targets per environment from episodes that were absent from both
# the eight-chunk support batch and the Stage2 query episode.
TARGETS=$(.venv/bin/python - "$META" "$TRAJECTORY" "$TARGET_PLAN" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

metadata_path, trajectory_path, output_path = map(Path, sys.argv[1:])
metadata = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
trajectory = [json.loads(line) for line in trajectory_path.read_text().splitlines() if line.strip()]
sources = (89, 41, 16, 3)
latest = {}
for row in trajectory:
    source = int(row["sample_index"])
    if source in sources and (source not in latest or int(row["inner_step"]) > int(latest[source]["inner_step"])):
        latest[source] = row

plan = []
mappings = []
for source in sources:
    row = metadata[source]
    mu = float(row["friction_mu"])
    support_indices = [int(value) for value in latest[source].get("support_indices", [])]
    support_episodes = {int(metadata[index]["episode_index"]) for index in support_indices}
    excluded_episodes = support_episodes | {int(row["episode_index"])}
    candidates = [
        index
        for index, candidate in enumerate(metadata)
        if abs(float(candidate["friction_mu"]) - mu) <= 1e-8
        and int(candidate["episode_index"]) not in excluded_episodes
        and index not in support_indices
    ]
    by_color = defaultdict(list)
    for index in candidates:
        by_color[str(metadata[index]["button_color"])].append(index)
    selected = by_color["red"][:2] + by_color["blue"][:2]
    for index in candidates:
        if index not in selected:
            selected.append(index)
        if len(selected) == 5:
            break
    if len(selected) != 5:
        raise ValueError(f"source={source}: need five unseen targets, found {len(selected)}")
    selected.sort(key=lambda index: (int(metadata[index]["episode_index"]), int(metadata[index]["event_frame"])))
    mappings.append(f"{source}:" + ",".join(str(index) for index in selected))
    plan.append(
        {
            "source_index": source,
            "causal_class": row["causal_class"],
            "context_group_id": int(row["context_group_id"]),
            "query_episode": int(row["episode_index"]),
            "support_indices": support_indices,
            "support_episodes": sorted(support_episodes),
            "target_indices": selected,
            "target_episodes": sorted({int(metadata[index]["episode_index"]) for index in selected}),
            "target_button_colors": [metadata[index]["button_color"] for index in selected],
        }
    )
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
print(";".join(mappings))
PY
)

cat > "$TRANSFER/experiment_manifest.txt" <<EOF
parent_evaluation_job=$PARENT_JOB
model_step=$MODEL_STEP
context_step=$CONTEXT_STEP
stage2_trajectory=$TRAJECTORY
stage2_sources=$SOURCES
support_per_environment=8_balanced_chunks
target_per_environment=5_unseen_chunks
target_exclusion=all_support_episodes_and_query_episode
target_mapping=$TARGETS
grid_layout=GT_top_Stage2_adapted_bottom_x_5_targets
pca_markers=Stage1_circle_Stage2_triangle
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$TRAJECTORY" \
  --frame_stride 1 \
  --source_indices "$SOURCES" \
  --target_indices_by_source "$TARGETS" \
  --targets_per_source 5 \
  --raw_output_path "$RAW" \
  --grid_output_path "$GRIDS" \
  --plan_output_path "$TRANSFER/transfer_plan.json" \
  --parameter_label environment \
  --condition_fields "lamp_before,lamp_after" \
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 30 \
  --quality 6 \
  --seed 20260803

.venv/bin/python scripts/analyze_lightswitch_context_endpoints_pca.py \
  --table-path "$TABLE" \
  --trajectory-path "$TRAJECTORY" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$SOURCES" \
  --output-png "$ROOT/context_trajectory_pca_circle_triangle.png" \
  --output-svg "$ROOT/context_trajectory_pca_circle_triangle.svg" \
  --output-csv "$ROOT/context_trajectory_pca_circle_triangle.csv" \
  --title "LightSwitch model ${MODEL_STEP} / context ${CONTEXT_STEP}: Stage2 environment endpoints"

# Make the requested circle/triangle rendering the canonical PCA in this run.
cp "$ROOT/context_trajectory_pca_circle_triangle.png" "$ROOT/context_trajectory_pca.png"
cp "$ROOT/context_trajectory_pca_circle_triangle.svg" "$ROOT/context_trajectory_pca.svg"

# The parent run completed all eight comparisons before the old PCA failed.
mkdir -p "$ROOT/environment_redblue_grids"
for spec in \
  "neither 89 88" \
  "red_only 41 43" \
  "blue_only 16 20" \
  "both 3 1"; do
  read -r label red_index blue_index <<< "$spec"
  red_file=$(find "$ROOT/gt_stage1_stage2" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$ROOT/gt_stage1_stage2" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  [[ -n "$red_file" && -n "$blue_file" ]] || exit 4
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$ROOT/environment_redblue_grids/${label}_red_top_blue_bottom_gt_stage1_stage2.mp4"
done

find "$GRIDS" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$TRANSFER/unseen_grid_videos.txt"
find "$ROOT/environment_redblue_grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/grid_videos.txt"
echo "[summary] unseen_grids=$(wc -l < "$TRANSFER/unseen_grid_videos.txt") base_grids=$(wc -l < "$ROOT/grid_videos.txt") root=$ROOT"
