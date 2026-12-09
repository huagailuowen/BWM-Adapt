#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mbalfp-k2a70
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

TRAIN_JOB=91441
TRAIN_OUT=outputs/mass_balance_fixed_pose_c32_oldrandom_stride2_stage1_4300_${TRAIN_JOB}
CONFIG=configs/train/train_mass_balance_fixed_pose_20ratio_stride2_curriculum_c32_old_random_stage1_4300.yaml
META=data/mass_balance_fixed_pose_20ratio_stride2_41f_20260722/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass_balance/libero_mass_balance_fixed_pose_20ratio_15support_300eps_direct_approach_absolute_eef_lerobot_2026-07-22_hai-machine
CKPT=${TRAIN_OUT}/step-4300.safetensors
TABLE=${TRAIN_OUT}/step-4300.context_table.json
K1_CANDIDATES=results/mass_balance/fixed_pose_dense15_boundary_104381/methods/ours/action_evaluation/candidate_outcomes.jsonl

OUT_DIR=outputs/infer_mass_balance_fixed_pose_91441_stage2_k2_active70_${SLURM_JOB_ID}
STAGE2_RAW=${OUT_DIR}/stage2_raw
SUPPORT_RAW=${OUT_DIR}/support_raw
SUPPORT_COMPARE=${OUT_DIR}/support_comparisons
TRANSFER_ROOT=${OUT_DIR}/same_ratio_other_supports
RESULT_ROOT=results/mass_balance/fixed_pose_dense15_boundary_k2_active70_${SLURM_JOB_ID}
K2_META=${OUT_DIR}/k2_support_metadata.jsonl
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_ARTIFACT_ROOT=${SHARED_ROOT}/mass_balance_fixed_pose_91441_step4300
ARTIFACT_LOCK=${SHARED_ROOT}/mass_balance_fixed_pose_91441_step4300.lock
LOCAL_CKPT=${LOCAL_ARTIFACT_ROOT}/$(basename "$CKPT")
LOCAL_TABLE=${LOCAL_ARTIFACT_ROOT}/$(basename "$TABLE")

mkdir -p "$OUT_DIR" "$STAGE2_RAW" "$SUPPORT_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$RESULT_ROOT" \
  "$SHARED_ROOT" logs/slurm

if [ ! -f "$CKPT" ] || [ ! -f "$TABLE" ] || [ ! -f "$K1_CANDIDATES" ]; then
  echo "Missing checkpoint, table, or K=1 support outcome artifact" >&2
  echo "checkpoint=$CKPT table=$TABLE support_outcomes=$K1_CANDIDATES" >&2
  exit 3
fi

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared model cache ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  mkdir -p "$LOCAL_ARTIFACT_ROOT"
  if [ ! -f "$LOCAL_CKPT" ]; then
    rsync -a "$CKPT" "$LOCAL_CKPT"
  fi
  if [ ! -f "$LOCAL_TABLE" ]; then
    rsync -a "$TABLE" "$LOCAL_TABLE"
  fi
) 8>"$ARTIFACT_LOCK"

.venv/bin/python - <<PY
import json
from pathlib import Path

meta_path = Path("$META")
candidate_path = Path("$K1_CANDIDATES")
out_dir = Path("$OUT_DIR")
rows = [
    json.loads(line)
    for line in meta_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

# This reads only the observed action-7 support outcome. Query GT fields in the
# same file are never consulted when selecting the second probe.
observed_tilt_by_source = {}
for line in candidate_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    candidate = json.loads(line)
    source_index = int(candidate["source_index"])
    for member in candidate.get("member_records", []):
        if member.get("is_support") is True:
            observed_tilt_by_source[source_index] = float(member["ground_truth_value"])

ratio_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19]
window_index = 1
center_bin = 7
probe_magnitude_m = 0.07
balance_tolerance_deg = 3.0
sources = []
second_supports = {}
target_mappings = []
selection_rows = []
k2_rows = []

for ratio_index in ratio_indices:
    environment_rows = [
        index
        for index, row in enumerate(rows)
        if int(row["ratio_index"]) == ratio_index
        and int(row["window_index"]) == window_index
    ]
    center_matches = [
        index
        for index in environment_rows
        if int(rows[index]["support_bin_index"]) == center_bin
    ]
    if len(center_matches) != 1:
        raise ValueError(
            f"Expected one center support for ratio_index={ratio_index}, got {center_matches}"
        )
    source = center_matches[0]
    if source not in observed_tilt_by_source:
        raise KeyError(f"No observed support tilt for source={source}")
    observed_tilt = observed_tilt_by_source[source]

    # Positive tilt probes the negative-offset half; negative tilt probes the
    # positive-offset half. A balanced first observation uses positive offset
    # as the deterministic tie break.
    desired_offset = (
        -probe_magnitude_m
        if observed_tilt > balance_tolerance_deg
        else probe_magnitude_m
    )
    second = min(
        (index for index in environment_rows if index != source),
        key=lambda index: abs(float(rows[index]["sampled_support_offset_m"]) - desired_offset),
    )
    targets = [index for index in environment_rows if index not in {source, second}]
    if len(targets) != 13:
        raise ValueError(
            f"Expected 13 query actions for ratio_index={ratio_index}, got {len(targets)}"
        )

    sources.append(source)
    second_supports[source] = second
    target_mappings.append(f"{source}:" + ",".join(str(index) for index in targets))
    k2_rows.extend((rows[source], rows[second]))
    selection_rows.append(
        {
            "ratio_index": ratio_index,
            "mass_ratio": float(rows[source]["right_to_left_mass_ratio"]),
            "primary_support_index": source,
            "primary_support_bin": center_bin,
            "primary_support_offset_m": float(rows[source]["sampled_support_offset_m"]),
            "primary_observed_tilt_deg": observed_tilt,
            "second_probe_rule": "negative_70mm_if_tilt_gt_3deg_else_positive_70mm",
            "second_support_index": second,
            "second_support_bin": int(rows[second]["support_bin_index"]),
            "second_support_offset_m": float(rows[second]["sampled_support_offset_m"]),
            "support_window": [int(rows[source]["start_frame"]), int(rows[source]["end_frame"])],
            "target_indices": targets,
        }
    )

with Path("$K2_META").open("w", encoding="utf-8") as handle:
    for row in k2_rows:
        handle.write(json.dumps(row, sort_keys=True) + "\n")

active = sorted({float(row["friction_mu"]) for row in rows})
(out_dir / "source_indices.txt").write_text(
    ",".join(str(index) for index in sources) + "\n", encoding="utf-8"
)
(out_dir / "second_support_mapping.json").write_text(
    json.dumps({str(key): value for key, value in second_supports.items()}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
(out_dir / "target_mapping.txt").write_text(
    ";".join(target_mappings) + "\n", encoding="utf-8"
)
(out_dir / "active_ratios.txt").write_text(
    ",".join(f"{value:.10g}" for value in active) + "\n", encoding="utf-8"
)
(out_dir / "support_selection.json").write_text(
    json.dumps(selection_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY

SOURCES=$(tr -d '\n' < "$OUT_DIR/source_indices.txt")
TARGETS_BY_SOURCE=$(tr -d '\n' < "$OUT_DIR/target_mapping.txt")
ACTIVE=$(tr -d '\n' < "$OUT_DIR/active_ratios.txt")

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAIN_JOB
checkpoint=$CKPT
context_table=$TABLE
config=$CONFIG
support_size=2
primary_support=action7_center
second_probe_rule=negative_70mm_if_primary_tilt_gt_3deg_else_positive_70mm
support_selection_uses_query_ground_truth=false
support_window=40-120
stage2_initial_context=active_table_mean
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
query_actions_per_environment=13
video_fps=10
EOF

echo "[start] K=2 active support sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$K2_META" \
  --support_count 2 \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/full_table_context_trajectory.svg" \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/query_comparisons" \
  --render_support \
  --support_output_path "$SUPPORT_RAW" \
  --support_comparison_output_path "$SUPPORT_COMPARE" \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260723

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$SOURCES" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/active_mass_ratio_context_trajectory.svg" \
  --output-csv "$OUT_DIR/context_direction_summary.csv" \
  --parameter-label mass_ratio \
  --title "Fixed-pose mass balance C32: K=2 active probing"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --source_indices "$SOURCES" \
  --target_indices_by_source "$TARGETS_BY_SOURCE" \
  --targets_per_source 13 \
  --parameter_label mass_ratio \
  --condition_fields "right_to_left_mass_ratio,support_bin_index" \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260723

.venv/bin/python - <<PY
import json
from pathlib import Path

plan_path = Path("$TRANSFER_ROOT/transfer_plan.json")
metadata = [
    json.loads(line)
    for line in Path("$META").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
second = {
    int(key): int(value)
    for key, value in json.loads(
        Path("$OUT_DIR/second_support_mapping.json").read_text(encoding="utf-8")
    ).items()
}
plan = json.loads(plan_path.read_text(encoding="utf-8"))
for environment in plan:
    source = int(environment["source_index"])
    support_indices = [source, second[source]]
    environment["support_indices"] = support_indices
    environment["support_sample_ids"] = [
        metadata[index].get("sample_id") for index in support_indices
    ]
temporary = plan_path.with_suffix(".json.partial")
temporary.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(plan_path)
PY

ACTION_CONFIG=${OUT_DIR}/action_evaluation_k2_active70.yaml
ACTION_RESULT=${RESULT_ROOT}/methods/ours/action_evaluation
cat > "$ACTION_CONFIG" <<YAML
version: 1
task: mass_balance
method_name: ours_k2_active70
metadata_jsonl: $META
dataset_root: $BASE
output_dir: $ACTION_RESULT
transfer_plans:
  - {path: $TRANSFER_ROOT/transfer_plan.json, domain: id}
action_field: action_id
action_order_field: sampled_support_offset_m
selection_strategy: boundary_crossing
environment_report_fields: [ratio_index, mass_ratio]
action_report_fields: [action_id, support_bin_index, sampled_support_offset_m]
minimum_actions: 15
extractor: {main_view_width: 224, fps: 10.0}
outcome: {terminal_window: 5}
targets:
  - {id: balanced, kind: scalar_interval, min: -3.0, max: 3.0}
YAML

.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$ACTION_CONFIG"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py --config "$ACTION_CONFIG"

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/transfer_raw_videos.txt"

echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") \
grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") \
transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") \
action=$ACTION_RESULT output=$OUT_DIR"
