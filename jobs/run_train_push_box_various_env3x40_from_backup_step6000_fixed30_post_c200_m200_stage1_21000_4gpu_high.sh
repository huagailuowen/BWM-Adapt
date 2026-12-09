#!/usr/bin/env bash
#SBATCH -J pb3e-s6-f30-post
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -e logs/slurm/%x-%j.err

set -euo pipefail
cd ~/TTT-Physics/repos/BWM-Adapt
source ~/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE_CONFIG="configs/train/train_push_box_various_env3x40_10action_65_105_from_backup_step6000_fixed30_post_c200_m200_stage1_21000_4gpu.yaml"
SOURCE_DIR="outputs/backup-push_box_various_env3x40_newversion_96950_step6000"
SOURCE_STEP=6000
OUTPUT_DIR="outputs/push_box_various_env3x40_from_backup_step6000_fixed30_post_c200_m200_stage1_21000_${SLURM_JOB_ID}"
TARGET_UPDATES=21000
RUN_NAME="pb3e-s6-f30-post"
export SOURCE_DIR SOURCE_STEP OUTPUT_DIR TARGET_UPDATES

mkdir -p "$OUTPUT_DIR" tmp/slurm logs/slurm
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  printf '[error] another process already owns %s/.training.lock\n' "$OUTPUT_DIR" >&2
  exit 1
fi

if [[ ! -s "$SOURCE_DIR/curriculum_group_order_fixed30.json" ]]; then
  printf '[error] missing fixed-30 curriculum manifest\n' >&2
  exit 1
fi
if [[ ! -e "$OUTPUT_DIR/curriculum_group_order.json" ]]; then
  cp "$SOURCE_DIR/curriculum_group_order_fixed30.json" \
    "$OUTPUT_DIR/curriculum_group_order.json"
fi
if [[ ! -s "$SOURCE_DIR/initial_active_selection.json" ]]; then
  printf '[error] missing source initial-active manifest\n' >&2
  exit 1
fi
if [[ ! -e "$OUTPUT_DIR/initial_active_selection.json" ]]; then
  cp "$SOURCE_DIR/initial_active_selection.json" \
    "$OUTPUT_DIR/initial_active_selection.json"
fi

SOURCE_CKPT="$SOURCE_DIR/step-${SOURCE_STEP}.safetensors"
SOURCE_TABLE="$SOURCE_DIR/step-${SOURCE_STEP}.context_table.json"
SOURCE_MARKER="$SOURCE_DIR/.step-${SOURCE_STEP}.safetensors.complete"
if [[ ! -f "$SOURCE_MARKER" || ! -s "$SOURCE_TABLE" ]] || \
   [[ "$(stat -c %s "$SOURCE_CKPT" 2>/dev/null || printf 0)" -le 10000000000 ]]; then
  printf '[error] source step %s is not a complete model/context pair\n' "$SOURCE_STEP" >&2
  exit 1
fi

if [[ ! -e "$OUTPUT_DIR/source-step-${SOURCE_STEP}.context_table.json" ]]; then
  cp "$SOURCE_TABLE" "$OUTPUT_DIR/source-step-${SOURCE_STEP}.context_table.json"
fi
if [[ ! -e "$OUTPUT_DIR/source_lineage.json" ]]; then
  printf '{"source_job":96950,"source_step":%s,"source_output":"%s","source_checkpoint":"%s","source_context_table":"%s"}\n' \
    "$SOURCE_STEP" "$SOURCE_DIR" "$SOURCE_CKPT" "$SOURCE_TABLE" > "$OUTPUT_DIR/source_lineage.json"
fi

IFS='|' read -r START_STEP RESUME_CKPT RESUME_TABLE MODEL_STEP < <(
  python - <<'PY'
import os
import re
from pathlib import Path

destination = Path(os.environ["OUTPUT_DIR"])
source = Path(os.environ["SOURCE_DIR"])
source_step = int(os.environ["SOURCE_STEP"])
pairs = []
for ckpt in destination.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", ckpt.name)
    if not match:
        continue
    step = int(match.group(1))
    table = destination / f"step-{step}.context_table.json"
    marker = destination / f".step-{step}.safetensors.complete"
    if ckpt.stat().st_size > 10_000_000_000 and table.is_file() and table.stat().st_size > 0 and marker.is_file():
        pairs.append((step, ckpt, table))

pair_step, pair_ckpt, pair_table = max(
    pairs,
    key=lambda item: item[0],
    default=(
        source_step,
        source / f"step-{source_step}.safetensors",
        source / f"step-{source_step}.context_table.json",
    ),
)
safe_contexts = []
standalone_pattern = re.compile(r"step-(\d+)\.context_table\.json")
for table in destination.glob("step-*.context_table.json"):
    match = standalone_pattern.fullmatch(table.name)
    if match and table.stat().st_size > 0:
        safe_contexts.append((int(match.group(1)), table))
phase_pattern = re.compile(
    r"phase-\d{4}-\d{4}-step-(\d+)-"
    r"(new_context|new_context_mid|all_context|context)-"
    r"curriculum_phase_end\.context_table\.json"
)
for table in destination.glob("phase-*.context_table.json"):
    match = phase_pattern.fullmatch(table.name)
    if match and table.stat().st_size > 0:
        safe_contexts.append((int(match.group(1)), table))

context_step, context_table = max(
    safe_contexts,
    key=lambda item: item[0],
    default=(pair_step, pair_table),
)
if context_step > pair_step:
    print(f"{context_step}|{pair_ckpt}|{context_table}|{pair_step}")
else:
    print(f"{pair_step}|{pair_ckpt}|{pair_table}|{pair_step}")
PY
)

if (( START_STEP >= TARGET_UPDATES )); then
  printf '[complete] output=%s latest_safe_step=%s target=%s\n' \
    "$OUTPUT_DIR" "$START_STEP" "$TARGET_UPDATES"
  exit 0
fi

WAN_SOURCE="$PWD/models/Wan2.2-TI2V-5B"
WAN_LOCAL="/tmp/$USER/TTT-Physics/models/Wan2.2-TI2V-5B"
WAN_MARKER="$WAN_LOCAL/.bwm_stage_complete"
mkdir -p "$(dirname "$WAN_LOCAL")"
exec 9>"${WAN_LOCAL}.lock"
flock 9
if [[ ! -f "$WAN_MARKER" ]]; then
  mkdir -p "$WAN_LOCAL"
  rsync -a "$WAN_SOURCE/" "$WAN_LOCAL/"
  touch "$WAN_MARKER"
fi
flock -u 9

CKPT_SOURCE="$(readlink -f "$RESUME_CKPT")"
CKPT_LOCAL="/tmp/$USER/TTT-Physics/checkpoints/${RUN_NAME}-modelstep${MODEL_STEP}.safetensors"
mkdir -p "$(dirname "$CKPT_LOCAL")"
exec 8>"${CKPT_LOCAL}.lock"
flock 8
source_size="$(stat -c %s "$CKPT_SOURCE")"
local_size="$(stat -c %s "$CKPT_LOCAL" 2>/dev/null || printf 0)"
if [[ "$source_size" != "$local_size" ]]; then
  temporary="${CKPT_LOCAL}.tmp-$$"
  rm -f "$temporary"
  rsync -a "$CKPT_SOURCE" "$temporary"
  chmod 0444 "$temporary"
  mv -f "$temporary" "$CKPT_LOCAL"
fi
flock -u 8

restart_count="${SLURM_RESTART_COUNT:-0}"
RUN_CONFIG="tmp/slurm/${RUN_NAME}_${SLURM_JOB_ID}_r${restart_count}.yaml"
cp "$BASE_CONFIG" "$RUN_CONFIG"
RESUME_TABLE_ABS="$(readlink -f "$RESUME_TABLE")"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${WAN_LOCAL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"./${OUTPUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${CKPT_LOCAL}\"#" \
  -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${START_STEP}#" \
  -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"${RESUME_TABLE_ABS}\"#" \
  "$RUN_CONFIG"

printf '{"timestamp":"%s","job_id":"%s","restart_count":%s,"node":"%s","resume_step":%s,"model_step":%s,"checkpoint":"%s","context_table":"%s","source_job":96950}\n' \
  "$(date '+%m%d-%H%M')" "$SLURM_JOB_ID" "$restart_count" "$(hostname)" \
  "$START_STEP" "$MODEL_STEP" "$RESUME_CKPT" "$RESUME_TABLE" \
  >> "$OUTPUT_DIR/resume_history.jsonl"

printf '[launch] output=%s resume_step=%s model_step=%s target=%s ckpt=%s table=%s restart=%s\n' \
  "$OUTPUT_DIR" "$START_STEP" "$MODEL_STEP" "$TARGET_UPDATES" \
  "$RESUME_CKPT" "$RESUME_TABLE" "$restart_count"
hostname
nvidia-smi

PORT=$((29500 + SLURM_JOB_ID % 1000))
exec python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py \
  --config "$RUN_CONFIG"
