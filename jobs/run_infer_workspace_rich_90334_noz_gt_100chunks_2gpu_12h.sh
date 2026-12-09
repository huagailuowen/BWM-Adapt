#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=wsrich-bc40k-eval100
#SBATCH -p yejin
#SBATCH --dependency=afterok:90334
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAIN_JOB=90334
TRAIN_OUT=outputs/workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu_90334
CONFIG=configs/train/train_workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu.yaml
META=data/workspace_rich_mu0100_actionbc_41f_stride40_20260716/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/various-action/libero_mu0100_workspace_rich_eef_absolute_xyz_action_400eps_lerobot_2026-07-16_hai-machine
OUT_DIR=outputs/infer_workspace_rich_noz_bc40k_gt_100chunks_${SLURM_JOB_ID}
RAW=$OUT_DIR/raw
GRID_DIR=$OUT_DIR/grids
LOCAL_ROOT=/tmp/$USER/workspace_rich_bc40k_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/final.safetensors

mkdir -p "$RAW" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

CKPT=$(find "$TRAIN_OUT" -maxdepth 1 -type f -name 'step-*.safetensors' -print | sort -V | tail -n 1)
if [ -z "$CKPT" ]; then
  echo "No completed training checkpoint found under $TRAIN_OUT" >&2
  exit 1
fi

META="$META" OUT_DIR="$OUT_DIR" CKPT="$CKPT" TRAIN_JOB="$TRAIN_JOB" \
  .venv/bin/python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

metadata_path = Path(os.environ["META"])
output_dir = Path(os.environ["OUT_DIR"])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]

by_episode = defaultdict(list)
for sample_index, row in enumerate(rows):
    by_episode[int(row["episode_index"])].append((sample_index, row))

episodes = sorted(by_episode)
if len(episodes) < 100:
    raise RuntimeError(f"Need at least 100 episodes, found {len(episodes)}")

selected = []
for selection_index in range(100):
    episode = episodes[(selection_index * len(episodes)) // 100]
    candidates = by_episode[episode]
    phase = selection_index % 10
    candidate_index = round(phase * (len(candidates) - 1) / 9)
    sample_index, row = candidates[candidate_index]
    selected.append(
        {
            "selection_index": selection_index,
            "group": selection_index // 10 + 1,
            "sample_index": sample_index,
            "episode_index": episode,
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "window_index": int(row["window_index"]),
        }
    )

indices = [item["sample_index"] for item in selected]
groups = [indices[offset : offset + 10] for offset in range(0, 100, 10)]
(output_dir / "sample_indices.txt").write_text(",".join(map(str, indices)) + "\n")
(output_dir / "worker0_indices.txt").write_text(",".join(map(str, indices[:50])) + "\n")
(output_dir / "worker1_indices.txt").write_text(",".join(map(str, indices[50:])) + "\n")
(output_dir / "sample_groups.txt").write_text(
    "\n".join(",".join(map(str, group)) for group in groups) + "\n"
)
(output_dir / "evaluation_manifest.json").write_text(
    json.dumps(
        {
            "training_job": int(os.environ["TRAIN_JOB"]),
            "checkpoint": os.environ["CKPT"],
            "comparison": ["ground_truth", "BC_clone_no_Z"],
            "selection": "100 uniformly spaced training episodes; within each group, chunks span early to late episode phases",
            "held_out": False,
            "chunk_frames": 41,
            "frame_stride": 1,
            "fps": 20,
            "grid_layout": "2 rows x 10 columns (GT above BC clone)",
            "samples": selected,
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

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

run_worker() {
  local gpu=$1
  local index_file=$2
  local log_file=$3
  CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --frame_stride 1 \
    --output_path "$RAW" \
    --sample_indices "$(cat "$index_file")" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260717 \
    >"$log_file" 2>&1
}

run_worker 0 "$OUT_DIR/worker0_indices.txt" "$OUT_DIR/infer_gpu0.log" &
PID0=$!
run_worker 1 "$OUT_DIR/worker1_indices.txt" "$OUT_DIR/infer_gpu1.log" &
PID1=$!
wait "$PID0"
wait "$PID1"

group_id=0
while IFS= read -r indices; do
  [ -n "$indices" ] || continue
  group_id=$((group_id + 1))
  label=$(printf 'group%02d' "$group_id")
  .venv/bin/python scripts/make_gt_pred_10case_grid.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --prediction-dir "$RAW" \
    --indices "$indices" \
    --environment-label "workspace_rich_$label" \
    --prediction-label "BC clone" \
    --output-path "$GRID_DIR/${label}_10chunks_gt_vs_bc_clone_2x10.mp4" \
    --width 224 \
    --height 224 \
    --columns 10 \
    --fps 20 \
    --quality 6
done < "$OUT_DIR/sample_groups.txt"

find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] raw=100 grids=$(wc -l < "$OUT_DIR/grid_videos.txt") checkpoint=$CKPT output=$OUT_DIR"
