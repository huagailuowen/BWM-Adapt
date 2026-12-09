#!/usr/bin/env bash
#SBATCH -J pb3e-f30-6x5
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

BASE_CONFIG="configs/train/train_push_box_various_env3x40_10action_65_105_fixed30_post_c200_m200_perrank6env5action_stage1_21000_4gpu.yaml"
SOURCE_DIR="outputs/push_box_various_env3x40_from_backup_step6000_fixed30_post_c200_m200_stage1_21000_97212"
OUTPUT_ID="${RUN_OUTPUT_ID:-$SLURM_JOB_ID}"
OUTPUT_DIR="outputs/push_box_various_env3x40_from_97212_latest_fixed30_post_c200_m200_perrank6env5action_stage1_21000_${OUTPUT_ID}"
TARGET_UPDATES=21000
RUN_NAME="pb3e-f30-6x5"
export SOURCE_DIR OUTPUT_DIR TARGET_UPDATES

mkdir -p "$OUTPUT_DIR" tmp/slurm logs/slurm
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  printf '[error] another process owns %s/.training.lock\n' "$OUTPUT_DIR" >&2
  exit 1
fi

for manifest in curriculum_group_order.json initial_active_selection.json; do
  if [[ ! -s "$SOURCE_DIR/$manifest" ]]; then
    printf '[error] missing source manifest: %s\n' "$SOURCE_DIR/$manifest" >&2
    exit 1
  fi
  if [[ ! -e "$OUTPUT_DIR/$manifest" ]]; then
    cp "$SOURCE_DIR/$manifest" "$OUTPUT_DIR/$manifest"
  fi
done

IFS='|' read -r START_STEP RESUME_CKPT RESUME_TABLE MODEL_STEP SOURCE_KIND < <(
  python - <<'PY'
import os
import re
from pathlib import Path

source = Path(os.environ["SOURCE_DIR"])
output = Path(os.environ["OUTPUT_DIR"])

def latest_safe(directory):
    pairs = []
    for ckpt in directory.glob("step-*.safetensors"):
        match = re.fullmatch(r"step-(\d+)\.safetensors", ckpt.name)
        if not match:
            continue
        step = int(match.group(1))
        table = directory / f"step-{step}.context_table.json"
        marker = directory / f".step-{step}.safetensors.complete"
        if ckpt.stat().st_size > 10_000_000_000 and table.is_file() and table.stat().st_size > 0 and marker.is_file():
            pairs.append((step, ckpt, table))
    if not pairs:
        return None
    pair_step, pair_ckpt, pair_table = max(pairs, key=lambda item: item[0])
    safe_contexts = [(pair_step, pair_table)]
    phase_pattern = re.compile(
        r"phase-\d{4}-\d{4}-step-(\d+)-"
        r"(new_context|new_context_mid|all_context|context)-"
        r"curriculum_phase_end\.context_table\.json"
    )
    for table in directory.glob("phase-*.context_table.json"):
        match = phase_pattern.fullmatch(table.name)
        if match and table.stat().st_size > 0:
            safe_contexts.append((int(match.group(1)), table))
    context_step, context_table = max(safe_contexts, key=lambda item: item[0])
    return context_step, pair_ckpt, context_table, pair_step

selected = latest_safe(output)
kind = "destination"
if selected is None:
    selected = latest_safe(source)
    kind = "source"
if selected is None:
    raise RuntimeError(f"no complete model/context pair in {output} or {source}")
print("|".join(map(str, (*selected, kind))))
PY
)

if (( START_STEP >= TARGET_UPDATES )); then
  printf '[complete] output=%s step=%s target=%s\n' "$OUTPUT_DIR" "$START_STEP" "$TARGET_UPDATES"
  exit 0
fi

if [[ ! -e "$OUTPUT_DIR/source_lineage.json" ]]; then
  printf '{"source_job":97212,"safe_step":%s,"model_step":%s,"checkpoint":"%s","context_table":"%s"}\n' \
    "$START_STEP" "$MODEL_STEP" "$RESUME_CKPT" "$RESUME_TABLE" \
    > "$OUTPUT_DIR/source_lineage.json"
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
RESUME_TABLE_ABS="$(readlink -f "$RESUME_TABLE")"
cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${WAN_LOCAL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"./${OUTPUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${CKPT_LOCAL}\"#" \
  -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${START_STEP}#" \
  -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"${RESUME_TABLE_ABS}\"#" \
  "$RUN_CONFIG"

printf '{"timestamp":"%s","job_id":"%s","restart_count":%s,"node":"%s","resume_step":%s,"model_step":%s,"checkpoint":"%s","context_table":"%s","resume_source":"%s","per_rank_groups":6,"actions_per_group":5}\n' \
  "$(date '+%m%d-%H%M')" "$SLURM_JOB_ID" "$restart_count" "$(hostname)" \
  "$START_STEP" "$MODEL_STEP" "$RESUME_CKPT" "$RESUME_TABLE" "$SOURCE_KIND" \
  >> "$OUTPUT_DIR/resume_history.jsonl"

printf '[launch] output=%s resume_step=%s model_step=%s target=%s source=%s ckpt=%s table=%s restart=%s batch=6x5\n' \
  "$OUTPUT_DIR" "$START_STEP" "$MODEL_STEP" "$TARGET_UPDATES" "$SOURCE_KIND" \
  "$RESUME_CKPT" "$RESUME_TABLE" "$restart_count"
hostname
nvidia-smi

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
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
