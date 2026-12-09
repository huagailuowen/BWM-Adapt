#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90299-r8q16
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
CKPT=outputs/frozen_eval_checkpoints/90299/step-3696.safetensors
TABLE=outputs/frozen_eval_checkpoints/90299/step-3696.context_table.json
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot

# Eight spread-out red_only episodes. Each episode contributes one blue-event
# and one red-event window, for 16 query chunks total. These include all four
# red_only chunks used in the earlier full-noise evaluation.
QUERY_INDICES=7,8,281,277,470,475,754,755,848,849,967,968,1027,1026,1447,1446
ADAPT_SOURCE_INDEX=7
INITIAL_CONTEXT_SEED=2026072504

OUT=outputs/infer_lightswitch_90299_step3696_redonly_fullnoise_balanced8_16query_${SLURM_JOB_ID}
STAGE1_RAW=$OUT/stage1_raw
STAGE2_RAW=$OUT/stage2_raw
COMPARE=$OUT/gt_stage1_stage2
SUPPORT_POOL=$OUT/support_pool_excluding_query_episodes.jsonl
TRAJECTORY=$OUT/context_trajectory.jsonl
LOCAL=/tmp/$USER/lightswitch_90299_redonly_r8q16_${SLURM_JOB_ID}
SHARED=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL/model.safetensors
LOCAL_TABLE=$LOCAL/context_table.json

mkdir -p "$OUT" "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" "$LOCAL" "$SHARED" logs/slurm

cat > "$OUT/evaluation_manifest.txt" <<EOF
teacher_job=90299
checkpoint=$CKPT
context_table=$TABLE
environment=red_only
query_chunks=16
query_indices=$QUERY_INDICES
query_selection=8 spread-out episodes, one blue-event and one red-event chunk per episode
support_chunks=8
support_selection=exactly 2 each of blue_off, blue_on, red_off, red_on
support_query_episode_overlap=false
stage2_adaptations=1
stage2_final_context_reused_for_all_queries=true
stage2_initial_context=one shared Uniform(0,1) C32
stage2_initial_context_seed=$INITIAL_CONTEXT_SEED
stage2_fixed_timestep_index=0
stage2_timestep_semantics=scheduler maximum-noise endpoint
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_regularization=0
stage2_context_dtype=fp32
stage2_gradient_clip=1.0
frame_stride=3
comparison=GT,Stage1_endpoint,Stage2_fullnoise_balanced8
EOF

# Exclude every query episode from the support pool.
.venv/bin/python - "$META" "$SUPPORT_POOL" "$QUERY_INDICES" "$OUT/query_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

meta_path, pool_path, query_text, manifest_path = sys.argv[1:]
rows = [
    json.loads(line)
    for line in Path(meta_path).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
query_indices = [int(value) for value in query_text.split(",")]
query_episodes = {int(rows[index]["episode_index"]) for index in query_indices}
pool_rows = [row for row in rows if int(row["episode_index"]) not in query_episodes]
Path(pool_path).write_text(
    "".join(json.dumps(row, sort_keys=True) + "\n" for row in pool_rows),
    encoding="utf-8",
)
Path(manifest_path).write_text(
    json.dumps(
        {
            "query_indices": query_indices,
            "query_episode_indices": sorted(query_episodes),
            "query_count": len(query_indices),
            "support_pool_rows": len(pool_rows),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
if len(query_indices) != 16:
    raise SystemExit(f"Expected 16 query indices, got {len(query_indices)}")
PY

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

nvidia-smi

# Stage1 endpoint-C rollout for all 16 red_only queries.
.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --sample_indices "$QUERY_INDICES" \
  --output_path "$STAGE1_RAW" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260725

TTT_COMMON=(
  .venv/bin/python scripts/infer_stage2_ttt.py
  --config "$CONFIG"
  --model_paths "$LOCAL_MODEL"
  --ckpt_path "$LOCAL_CKPT"
  --stage2_ckpt_path "$LOCAL_CKPT"
  --support_metadata_path "$SUPPORT_POOL"
  --ttt_support_lightswitch_per_condition 2
  --ttt_support_gradient_accumulation
  --ttt_adapt_scope context
  --ttt_context_fp32
  --ttt_initial_context_random_shared
  --ttt_initial_context_random_seed "$INITIAL_CONTEXT_SEED"
  --ttt_initial_context_table_path "$LOCAL_TABLE"
  --ttt_context_table_path "$LOCAL_TABLE"
  --ttt_context_active_values 1
  --ttt_context_trajectory_path "$TRAJECTORY"
  --stage2_fixed_timestep_index 0
  --frame_stride 3
  --sample_indices "$ADAPT_SOURCE_INDEX"
  --output_path "$OUT/adapt_only_unused"
  --comparison_output_path "$OUT/internal_comparisons_unused"
  --stage2_inner_steps 80
  --stage2_inner_lr 3.0
  --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20"
  --stage2_inner_grad_clip 1.0
  --stage2_context_reg_weight 0.0
  --stage2_context_clamp_min 0.0
  --stage2_context_clamp_max 1.0
  --num_inference_steps 25
  --cfg_scale 1
  --fps 10
  --quality 6
  --seed 20260725
)

# Resolve the deterministic support plan without loading the model.
"${TTT_COMMON[@]}" --dry_run

# Hard precondition: all four button/initial-lamp buckets must contain exactly
# two chunks. Abort before TTT if the selector had to use a fallback.
.venv/bin/python - "$SUPPORT_POOL" "$OUT/support_plan.jsonl" "$BASE" "$OUT/support_condition_summary.json" <<'PY'
import collections
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

pool_path, plan_path, base_path, summary_path = sys.argv[1:]
rows = [
    json.loads(line)
    for line in Path(pool_path).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
plans = [
    json.loads(line)
    for line in Path(plan_path).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if len(plans) != 1:
    raise SystemExit(f"Expected one support plan, got {len(plans)}")

counts = collections.Counter()
records = []
for index in plans[0]["support_indices"]:
    row = rows[int(index)]
    colors = list(row.get("covered_button_colors") or [])
    if len(colors) != 1 or colors[0] not in ("red", "blue"):
        raise SystemExit(f"Invalid button colors for support index {index}: {colors}")
    parquet_path = Path(base_path) / row["action"]
    states = pq.read_table(
        parquet_path,
        columns=["observation.button_lamp_state"],
    ).column(0).to_pylist()
    initial_on = bool(float(states[int(row["start_frame"])][-1]) >= 0.5)
    bucket = f"{colors[0]}_{'on' if initial_on else 'off'}"
    counts[bucket] += 1
    records.append(
        {
            "support_pool_index": int(index),
            "sample_id": row.get("sample_id"),
            "episode_index": int(row["episode_index"]),
            "start_frame": int(row["start_frame"]),
            "bucket": bucket,
        }
    )

expected = {"blue_off": 2, "blue_on": 2, "red_off": 2, "red_on": 2}
summary = {"counts": dict(counts), "expected": expected, "records": records}
Path(summary_path).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
if dict(counts) != expected:
    raise SystemExit(f"Support is not exactly balanced: got {dict(counts)}, expected {expected}")
PY

# Adapt one red_only C once from the exact balanced-8 support batch.
"${TTT_COMMON[@]}" --adapt_only

FINAL_C=$(
  .venv/bin/python - "$TRAJECTORY" "$ADAPT_SOURCE_INDEX" <<'PY'
import json
import sys
from pathlib import Path

path, sample_text = sys.argv[1:]
sample_index = int(sample_text)
rows = [
    json.loads(line)
    for line in Path(path).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
candidates = [row for row in rows if int(row["sample_index"]) == sample_index]
if not candidates:
    raise SystemExit(f"No trajectory rows for sample_index={sample_index}")
final = max(candidates, key=lambda row: int(row["inner_step"]))
print(",".join(f"{float(value):.10g}" for value in final["context_flat"]))
PY
)
printf '%s\n' "$FINAL_C" > "$OUT/final_context.csv"

# Freeze and reuse that one learned C for all 16 red_only query chunks.
.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_override "$FINAL_C" \
  --frame_stride 3 \
  --sample_indices "$QUERY_INDICES" \
  --output_path "$STAGE2_RAW" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260725

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1_endpoint=$STAGE1_RAW" \
  --pred "Stage2_fullnoise_balanced8=$STAGE2_RAW" \
  --output-dir "$COMPARE" \
  --indices "$QUERY_INDICES" \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$TRAJECTORY" \
  --active-frictions 1 \
  --id-indices "$ADAPT_SOURCE_INDEX" \
  --ood-indices "" \
  --output-svg "$OUT/context_trajectory_pca.svg" \
  --output-csv "$OUT/context_trajectory_active_summary.csv" \
  --title "LightSwitch 90299 red_only: full-noise balanced-8, one shared random C32" \
  --parameter-label "environment"

find "$COMPARE" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' | sort \
  > "$OUT/comparison_videos.txt"
if [ "$(wc -l < "$OUT/comparison_videos.txt")" -ne 16 ]; then
  echo "Expected 16 GT/Stage1/Stage2 comparison videos" >&2
  exit 1
fi

touch "$OUT/complete"
echo "[summary] comparisons=16 output=$OUT"
