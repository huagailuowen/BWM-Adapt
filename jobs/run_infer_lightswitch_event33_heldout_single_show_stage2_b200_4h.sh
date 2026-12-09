#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsev-1ood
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

MODEL_STEP=4100
CONTEXT_STEP=4300
CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event33_group20_c32_3wave1400_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_randominitial_abs_eef_event33_group20_c32_3wave1400_high4gpu_95498
CKPT=$TRAIN_ROOT/step-4100.safetensors
TABLE=$TRAIN_ROOT/phase-0802-1738-step-004300-all_context-curriculum_phase_end.context_table.json
META=data/lightswitch_randominitial_absolute_eef_event33_group20_20260801/event_centered_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
ROOT=outputs/infer_lightswitch_event33_m4100_c4300_gt_stage1_stage2_95707
OUT=$ROOT/single_show_chunk_heldout_groups
SUPPORT_META=$OUT/single_show_support.jsonl
STAGE2_RAW=$OUT/stage2_raw
COMPARE=$OUT/gt_stage2
ACTIVE=1,6,13,19,0,7,11,17,2,9,12,18
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED_ROOT/trained_ckpts/lightswitch-event33-step-${MODEL_STEP}.safetensors
CKPT_LOCK=$SHARED_ROOT/trained_ckpts.lock

[[ -s "$CKPT" ]] || { echo "Missing model checkpoint: $CKPT" >&2; exit 3; }
[[ -s "$TABLE" ]] || { echo "Missing context table: $TABLE" >&2; exit 3; }
mkdir -p "$STAGE2_RAW" "$COMPARE" "$OUT/internal_comparisons_unused" "$SHARED_ROOT" logs/slurm

# Randomly choose one of the two held-out groups for every causal class.  The
# support is one red-button/lamp-off chunk.  Red and blue queries come from a
# different episode in that same held-out group.
SELECTION=$(.venv/bin/python - "$META" "$SUPPORT_META" <<'PY'
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

metadata_path, support_path = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
active = {1, 6, 13, 19, 0, 7, 11, 17, 2, 9, 12, 18}
class_groups = {
    "neither": range(0, 5),
    "red_only": range(5, 10),
    "blue_only": range(10, 15),
    "both": range(15, 20),
}
rng = random.Random(20260803)
support_rows = []
query_indices = []
adapt_indices = []
manifest = []

for causal_class in ("neither", "red_only", "blue_only", "both"):
    heldout = [group for group in class_groups[causal_class] if group not in active]
    group_id = rng.choice(heldout)
    by_episode = defaultdict(list)
    for index, row in enumerate(rows):
        if int(row["context_group_id"]) == group_id:
            by_episode[int(row["episode_index"])].append((index, row))

    query = None
    for episode, items in sorted(by_episode.items()):
        red = [(index, row) for index, row in items if row["button_color"] == "red" and int(row["lamp_before"]) == 0]
        blue = [(index, row) for index, row in items if row["button_color"] == "blue" and int(row["lamp_before"]) == 0]
        if red and blue:
            query = (episode, red[0], blue[0])
            break
    if query is None:
        raise ValueError(f"No red/blue lamp-off query pair for {causal_class}/g{group_id}")
    query_episode, (red_index, red_row), (blue_index, blue_row) = query

    support = None
    for episode, items in sorted(by_episode.items()):
        if episode == query_episode:
            continue
        candidates = [
            (index, row)
            for index, row in items
            if row["button_color"] == "red" and int(row["lamp_before"]) == 0
        ]
        if candidates:
            support = candidates[0]
            break
    if support is None:
        raise ValueError(f"No non-query support for {causal_class}/g{group_id}")
    support_index, support_row = support
    copied = dict(support_row)
    copied["original_metadata_index"] = support_index
    support_rows.append(copied)
    query_indices.extend((red_index, blue_index))
    adapt_indices.append(red_index)
    manifest.append(
        {
            "causal_class": causal_class,
            "heldout_group_id": group_id,
            "all_heldout_candidates": heldout,
            "support_original_index": support_index,
            "support_episode": int(support_row["episode_index"]),
            "support_lamp_toggled": bool(support_row["lamp_toggled"]),
            "red_query_index": red_index,
            "blue_query_index": blue_index,
            "query_episode": query_episode,
        }
    )

support_path.parent.mkdir(parents=True, exist_ok=True)
with support_path.open("w") as handle:
    for row in support_rows:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
(support_path.parent / "heldout_selection_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
)
print(",".join(map(str, query_indices)) + "|" + ",".join(map(str, adapt_indices)))
PY
)
SOURCES=${SELECTION%%|*}
ADAPT_SOURCES=${SELECTION##*|}

cat > "$OUT/experiment_manifest.txt" <<EOF
model_step=$MODEL_STEP
context_step=$CONTEXT_STEP
domain=heldout_inactive_context_groups
comparison=GT,Stage2_single_show
stage2_initial_context=mean_of_12_active_contexts
support_count_per_environment=1
support_policy=red_button_lamp_initially_off_from_separate_episode
query_policy=red_and_blue_lamp_initially_off_from_same_non_support_episode
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
source_indices=$SOURCES
adapt_source_indices=$ADAPT_SOURCES
EOF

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

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$SUPPORT_META" \
  --support_count 1 \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$TABLE" \
  --ttt_context_table_path "$TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
  --stage2_fixed_timestep_index 500 \
  --frame_stride 1 \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT/internal_comparisons_unused" \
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
  --seed 20260803

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage2_one_show_heldout=$STAGE2_RAW" \
  --output-dir "$COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 30 \
  --quality 6

.venv/bin/python scripts/analyze_lightswitch_context_endpoints_pca.py \
  --table-path "$TABLE" \
  --trajectory-path "$OUT/context_trajectory.jsonl" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$ADAPT_SOURCES" \
  --output-png "$OUT/context_pca_circle_triangle.png" \
  --output-svg "$OUT/context_pca_circle_triangle.svg" \
  --output-csv "$OUT/context_pca_circle_triangle.csv" \
  --title "LightSwitch context 4300: held-out groups with one showcase"

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT/comparison_videos.txt") output=$OUT"
