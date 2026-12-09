#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=action-pnp-41f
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
OUT_DIR=outputs/infer_action_condition_pnp_workspace400bc_step40320_trainmatched41f_20episodes_${SLURM_JOB_ID}
META_DIR=$OUT_DIR/metadata
EPISODE_META=$META_DIR/full_episode.jsonl
CHUNK_META=$META_DIR/independent_41f_stride40.jsonl
RAW_CHUNKS=$OUT_DIR/raw_independent_chunks
STITCHED=$OUT_DIR/stitched_episodes
COMPARE=$OUT_DIR/comparisons
GRID_DIR=$OUT_DIR/grids
LOCAL_ROOT=/tmp/$USER/action_condition_pnp41f_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-40320.safetensors

mkdir -p "$META_DIR" "$RAW_CHUNKS" "$STITCHED" "$COMPARE" "$GRID_DIR" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

BASE="$BASE" EPISODE_META="$EPISODE_META" CHUNK_META="$CHUNK_META" OUT_DIR="$OUT_DIR" CKPT="$CKPT" \
  .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["BASE"])
episode_meta_path = Path(os.environ["EPISODE_META"])
chunk_meta_path = Path(os.environ["CHUNK_META"])
output_dir = Path(os.environ["OUT_DIR"])
episodes = [
    json.loads(line)
    for line in (base / "meta" / "episodes.jsonl").read_text().splitlines()
    if line.strip()
]
if len(episodes) != 20:
    raise RuntimeError(f"Expected 20 episodes, found {len(episodes)}")

episode_rows = []
chunk_rows = []
for episode in sorted(episodes, key=lambda row: int(row["episode_index"])):
    episode_index = int(episode["episode_index"])
    length = int(episode["length"])
    action = f"data/chunk-000/episode_{episode_index:06d}.parquet"
    videos = [
        f"videos/chunk-000/observation.images.image/episode_{episode_index:06d}.mp4",
        f"videos/chunk-000/observation.images.wrist_image/episode_{episode_index:06d}.mp4",
    ]
    common = {
        "episode_index": episode_index,
        "source_dataset": "dynamic_carrier_physical_grasp_execute_only_first20",
        "frame_stride": 1,
        "video": videos,
        "action": action,
        "prompt": "predict robot and object motion conditioned on the absolute-XYZ EEF action sequence",
        "task": "pnp_dynamic_carrier_action_condition_rollout",
        "episode_tasks": list(episode.get("tasks", [])),
    }
    episode_rows.append(
        {
            **common,
            "sample_id": f"pnp_execute_only:ep{episode_index:06d}:full",
            "start_frame": 0,
            "end_frame": length - 1,
            "length": length,
            "valid_frames": length,
            "total_frames": length,
        }
    )

    last_start = length - 41
    starts = list(range(0, last_start + 1, 40))
    if starts[-1] != last_start:
        starts.append(last_start)
    for window_index, start_frame in enumerate(starts):
        chunk_rows.append(
            {
                **common,
                "sample_id": (
                    f"pnp_execute_only:ep{episode_index:06d}:"
                    f"frames{start_frame:04d}-{start_frame + 40:04d}"
                ),
                "window_index": window_index,
                "start_frame": start_frame,
                "end_frame": start_frame + 40,
                "length": 41,
                "valid_frames": 41,
                "total_frames": length,
            }
        )

episode_meta_path.write_text(
    "".join(json.dumps(row, sort_keys=True) + "\n" for row in episode_rows)
)
chunk_meta_path.write_text(
    "".join(json.dumps(row, sort_keys=True) + "\n" for row in chunk_rows)
)
midpoint = (len(chunk_rows) + 1) // 2
(output_dir / "worker0_indices.txt").write_text(
    ",".join(str(index) for index in range(0, midpoint)) + "\n"
)
(output_dir / "worker1_indices.txt").write_text(
    ",".join(str(index) for index in range(midpoint, len(chunk_rows))) + "\n"
)
(output_dir / "evaluation_manifest.json").write_text(
    json.dumps(
        {
            "checkpoint": os.environ["CKPT"],
            "episodes": len(episode_rows),
            "independent_chunks": len(chunk_rows),
            "chunk_frames": 41,
            "chunk_stride": 40,
            "conditioning": "each chunk uses its own source GT first frame",
            "stitching": "earlier chunks own overlap; final overlapping tail chunk fills only unseen tail frames",
            "physical_context": "none",
            "normalization": "workspace-rich 400-episode training action statistics",
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
print(f"[metadata] episodes={len(episode_rows)} independent_chunks={len(chunk_rows)}")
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
  local log=$3
  CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$CHUNK_META" \
    --frame_stride 1 \
    --output_path "$RAW_CHUNKS" \
    --sample_indices "$(cat "$index_file")" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260718 \
    >"$log" 2>&1
}

run_worker 0 "$OUT_DIR/worker0_indices.txt" "$OUT_DIR/infer_gpu0.log" &
PID0=$!
run_worker 1 "$OUT_DIR/worker1_indices.txt" "$OUT_DIR/infer_gpu1.log" &
PID1=$!
wait "$PID0"
wait "$PID1"

.venv/bin/python scripts/stitch_independent_chunk_predictions.py \
  --chunk-metadata-path "$CHUNK_META" \
  --episode-metadata-path "$EPISODE_META" \
  --chunk-prediction-dir "$RAW_CHUNKS" \
  --output-dir "$STITCHED" \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$EPISODE_META" \
  --dataset-base-path "$BASE" \
  --pred "Workspace400_BC_trainmatched41f=$STITCHED" \
  --output-dir "$COMPARE" \
  --indices 0-19 \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6 \
  --output-suffix "_gt_vs_workspace400bc_trainmatched41f_action_condition"

for spec in "group01:0,1,2,3,4,5,6,7,8,9" "group02:10,11,12,13,14,15,16,17,18,19"; do
  label=${spec%%:*}
  indices=${spec#*:}
  .venv/bin/python scripts/make_gt_pred_10case_grid.py \
    --metadata-path "$EPISODE_META" \
    --dataset-base-path "$BASE" \
    --prediction-dir "$STITCHED" \
    --indices "$indices" \
    --environment-label "pnp_trainmatched41f_$label" \
    --prediction-label "Workspace400 BC train-matched 41f" \
    --output-path "$GRID_DIR/action_condition_pnp_trainmatched41f_${label}_gt_vs_workspace400bc_2x10.mp4" \
    --width 224 \
    --height 224 \
    --columns 10 \
    --fps 20 \
    --quality 6
done

find "$RAW_CHUNKS" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/chunk_videos.txt"
find "$STITCHED" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/stitched_videos.txt"
find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] chunks=$(wc -l < "$OUT_DIR/chunk_videos.txt") stitched=$(wc -l < "$OUT_DIR/stitched_videos.txt") comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
