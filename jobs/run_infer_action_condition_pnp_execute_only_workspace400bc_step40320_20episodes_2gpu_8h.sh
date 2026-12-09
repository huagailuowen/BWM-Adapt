#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=action-cond-pnp20
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu.yaml
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pnpDynamics/dynamic_carrier_physical_grasp_piecewise_formal_first20_execute_only_crf18_eef_absolute_xyz_action_2026-07-18_hai-machine
CKPT=outputs/workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu_90334/step-40320.safetensors
OUT_DIR=outputs/infer_action_condition_pnp_execute_only_workspace400bc_step40320_20episodes_${SLURM_JOB_ID}
META_DIR=$OUT_DIR/metadata
META=$META_DIR/full_episode.jsonl
RAW=$OUT_DIR/raw
COMPARE=$OUT_DIR/comparisons
GRID_DIR=$OUT_DIR/grids
LOCAL_ROOT=/tmp/$USER/action_condition_pnp20_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-40320.safetensors

mkdir -p "$META_DIR" "$RAW" "$COMPARE" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

BASE="$BASE" META="$META" OUT_DIR="$OUT_DIR" CKPT="$CKPT" \
  .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["BASE"])
metadata_path = Path(os.environ["META"])
output_dir = Path(os.environ["OUT_DIR"])
episodes = [
    json.loads(line)
    for line in (base / "meta" / "episodes.jsonl").read_text().splitlines()
    if line.strip()
]
if len(episodes) != 20:
    raise RuntimeError(f"Expected 20 episodes, found {len(episodes)}")

rows = []
for episode in sorted(episodes, key=lambda row: int(row["episode_index"])):
    episode_index = int(episode["episode_index"])
    length = int(episode["length"])
    action = f"data/chunk-000/episode_{episode_index:06d}.parquet"
    videos = [
        f"videos/chunk-000/observation.images.image/episode_{episode_index:06d}.mp4",
        f"videos/chunk-000/observation.images.wrist_image/episode_{episode_index:06d}.mp4",
    ]
    for relative_path in [action, *videos]:
        if not (base / relative_path).is_file():
            raise FileNotFoundError(base / relative_path)
    rows.append(
        {
            "sample_id": f"pnp_execute_only:ep{episode_index:06d}:full",
            "episode_index": episode_index,
            "source_dataset": "dynamic_carrier_physical_grasp_execute_only_first20",
            "source_split": "all_20",
            "start_frame": 0,
            "end_frame": length - 1,
            "length": length,
            "valid_frames": length,
            "total_frames": length,
            "frame_stride": 1,
            "video": videos,
            "action": action,
            "prompt": "predict the complete robot and object motion conditioned on the absolute-XYZ EEF action sequence",
            "task": "pnp_dynamic_carrier_action_condition_rollout",
            "episode_tasks": list(episode.get("tasks", [])),
        }
    )

metadata_path.write_text(
    "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    encoding="utf-8",
)
(output_dir / "evaluation_manifest.json").write_text(
    json.dumps(
        {
            "checkpoint": os.environ["CKPT"],
            "checkpoint_training_data": "workspace-rich 400 episodes",
            "evaluation_data": str(base),
            "episodes": 20,
            "total_raw_frames": sum(row["length"] for row in rows),
            "rollout": "first GT frame plus complete episode action sequence; autoregressive 41-frame windows",
            "physical_context": "none",
            "raw_action_schema": [
                "eef_target_x_m",
                "eef_target_y_m",
                "eef_target_z_m",
                "dax",
                "day",
                "daz",
                "gripper_open",
            ],
            "normalization": "workspace-rich training action statistics",
            "known_range_shift": {
                "x_above_training_max_percent": 19.32,
                "z_below_training_min_percent": 0.17,
            },
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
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

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

run_worker() {
  local gpu=$1
  local indices=$2
  local log=$3
  CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$META" \
    --frame_stride 1 \
    --output_path "$RAW" \
    --sample_indices "$indices" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260718 \
    >"$log" 2>&1
}

run_worker 0 0-9 "$OUT_DIR/infer_gpu0.log" &
PID0=$!
run_worker 1 10-19 "$OUT_DIR/infer_gpu1.log" &
PID1=$!
wait "$PID0"
wait "$PID1"

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Workspace400_BC=$RAW" \
  --output-dir "$COMPARE" \
  --indices 0-19 \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6 \
  --output-suffix "_gt_vs_workspace400bc_action_condition"

for spec in "group01:0,1,2,3,4,5,6,7,8,9" "group02:10,11,12,13,14,15,16,17,18,19"; do
  label=${spec%%:*}
  indices=${spec#*:}
  .venv/bin/python scripts/make_gt_pred_10case_grid.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --prediction-dir "$RAW" \
    --indices "$indices" \
    --environment-label "pnp_execute_only_$label" \
    --prediction-label "Workspace400 BC" \
    --output-path "$GRID_DIR/action_condition_pnp_${label}_10episodes_gt_vs_workspace400bc_2x10.mp4" \
    --width 224 \
    --height 224 \
    --columns 10 \
    --fps 20 \
    --quality 6
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
