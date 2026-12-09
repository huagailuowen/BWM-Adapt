#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=action-cond-eef
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_absolute_eef_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
SOURCE_META=data/lightswitch_fixedclose_nopause_absolute_eef_bwm_10fps41_20260716/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_absolute_eef_200eps_hai-machine_lerobot
CKPT=outputs/frozen_eval_checkpoints/90325/step-3374.safetensors
TABLE=outputs/frozen_eval_checkpoints/90325/step-3374.context_table.json
OUT_DIR=outputs/infer_action_condition_absolute_eef_lightswitch_step3374_same_start_swap_${SLURM_JOB_ID}
META_DIR=$OUT_DIR/metadata
CORRECT_DIR=$OUT_DIR/correct_action_raw
SWAPPED_DIR=$OUT_DIR/same_start_swapped_action_raw
COMPARE_DIR=$OUT_DIR/comparisons
GRID_DIR=$OUT_DIR/grids
LOCAL_ROOT=/tmp/$USER/lightswitch_absolute_action_follow_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$META_DIR" "$CORRECT_DIR" "$SWAPPED_DIR" "$COMPARE_DIR" "$GRID_DIR" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

SOURCE_META="$SOURCE_META" BASE="$BASE" META_DIR="$META_DIR" \
  .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

source_meta = Path(os.environ["SOURCE_META"])
base = Path(os.environ["BASE"])
meta_dir = Path(os.environ["META_DIR"])
rows = [json.loads(line) for line in source_meta.read_text().splitlines() if line.strip()]

# Each pair is in the same blue_only environment and begins at raw frame zero.
# The target presses red; the donor presses blue.
pairs = [
    (28, 94),
    (58, 101),
    (173, 108),
    (187, 115),
    (269, 136),
    (333, 144),
    (376, 180),
    (448, 239),
    (455, 426),
    (484, 514),
]


def read_action(row):
    table = pq.read_table(base / row["action"], columns=["action"])
    return np.asarray(table.to_pydict()["action"], dtype=np.float32)


correct_rows = []
swapped_rows = []
records = []
for eval_index, (target_index, donor_index) in enumerate(pairs):
    target = dict(rows[target_index])
    donor = rows[donor_index]
    if target["causal_class"] != donor["causal_class"]:
        raise RuntimeError(f"Environment mismatch for {target_index}->{donor_index}")
    if int(target["start_frame"]) != int(donor["start_frame"]):
        raise RuntimeError(f"Start-frame mismatch for {target_index}->{donor_index}")
    if target.get("covered_button_colors") != ["red"]:
        raise RuntimeError(f"Target {target_index} is not a red-button chunk")
    if donor.get("covered_button_colors") != ["blue"]:
        raise RuntimeError(f"Donor {donor_index} is not a blue-button chunk")

    target_actions = read_action(target)
    donor_actions = read_action(donor)
    start = int(target["start_frame"])
    start_diff = donor_actions[start] - target_actions[start]
    if not np.allclose(start_diff, 0.0, rtol=0.0, atol=1e-8):
        raise RuntimeError(
            f"Absolute-EEF action start mismatch for {target_index}->{donor_index}: {start_diff}"
        )

    target["source_sample_index"] = target_index
    target["action_source_sample_index"] = target_index
    correct_rows.append(target)
    swapped = dict(target)
    swapped["action"] = donor["action"]
    swapped["action_source_sample_index"] = donor_index
    swapped["action_source_episode_index"] = int(donor["episode_index"])
    swapped_rows.append(swapped)
    records.append(
        {
            "eval_index": eval_index,
            "target_sample_index": target_index,
            "target_episode_index": int(target["episode_index"]),
            "donor_sample_index": donor_index,
            "donor_episode_index": int(donor["episode_index"]),
            "raw_start_frame": start,
            "target_button": "red",
            "swapped_button": "blue",
            "action_start_l2": float(np.linalg.norm(start_diff)),
            "action_start_max_abs": float(np.abs(start_diff).max()),
        }
    )

for name, payload in (("correct.jsonl", correct_rows), ("swapped.jsonl", swapped_rows)):
    (meta_dir / name).write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in payload)
    )
(meta_dir / "pair_manifest.json").write_text(
    json.dumps(
        {
            "constraint": "target and donor absolute-EEF action vectors are identical at the target first frame",
            "environment": "blue_only",
            "correct_action": "red-button trajectory",
            "swapped_action": "blue-button trajectory from another episode",
            "records": records,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
PY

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

run_infer() {
  local gpu=$1
  local metadata=$2
  local output=$3
  local log=$4
  CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --dataset_metadata_path "$metadata" \
    --frame_stride 3 \
    --output_path "$output" \
    --sample_indices 0-9 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 10 \
    --quality 6 \
    --seed 20260717 \
    >"$log" 2>&1
}

run_infer 0 "$META_DIR/correct.jsonl" "$CORRECT_DIR" "$OUT_DIR/correct_action.log" &
PID0=$!
run_infer 1 "$META_DIR/swapped.jsonl" "$SWAPPED_DIR" "$OUT_DIR/swapped_action.log" &
PID1=$!
wait "$PID0"
wait "$PID1"

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META_DIR/correct.jsonl" \
  --dataset-base-path "$BASE" \
  --pred "Correct_action=$CORRECT_DIR" \
  --pred "Same-start_swapped_action=$SWAPPED_DIR" \
  --output-dir "$COMPARE_DIR" \
  --indices 0-9 \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6 \
  --output-suffix "_gt_correct_vs_same_start_swapped_action"

.venv/bin/python scripts/make_gt_two_pred_10case_grid.py \
  --metadata-path "$META_DIR/correct.jsonl" \
  --dataset-base-path "$BASE" \
  --prediction-dir-a "$CORRECT_DIR" \
  --prediction-label-a "Correct action" \
  --prediction-dir-b "$SWAPPED_DIR" \
  --prediction-label-b "Same-start swapped action" \
  --indices 0,1,2,3,4,5,6,7,8,9 \
  --output-path "$GRID_DIR/action_condition_blue_only_10cases_gt_correct_vs_same_start_swapped_3x10.mp4" \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6

find "$COMPARE_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=1 output=$OUT_DIR"
