#!/usr/bin/env bash
#SBATCH -J pb5-r10-c3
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

BASE_CONFIG="configs/train/train_push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_4gpu_3fric6action_initial5_add5_original1000_tailc200m200_alllr003_newlr009_model300_stage1_8700.yaml"
METADATA="data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl"
OUTPUT_ID="${RUN_OUTPUT_ID:-$SLURM_JOB_ID}"
OUTPUT_DIR="outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_original1000_tailc200m200_alllr003_newlr009_model300_3fric6action_stage1_8700_${OUTPUT_ID}"
TARGET_UPDATES=8700
RUN_NAME="pb5-r10-c3"
export OUTPUT_DIR TARGET_UPDATES

mkdir -p "$OUTPUT_DIR" tmp/slurm logs/slurm
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  printf '[error] another process owns %s/.training.lock\n' "$OUTPUT_DIR" >&2
  exit 1
fi
if [[ ! -s "$METADATA" ]]; then
  printf '[error] missing shared-friction metadata: %s\n' "$METADATA" >&2
  exit 1
fi

# Freeze the exact baseline curriculum order for a controlled ROI comparison.
if [[ ! -s "$OUTPUT_DIR/curriculum_group_order.json" ]]; then
  python - <<'PY'
import json
import os
from pathlib import Path

destination = Path(os.environ["OUTPUT_DIR"]) / "curriculum_group_order.json"
group_order = [
    0, 7, 14, 22, 29,
    18, 11, 4, 25, 16,
    9, 20, 2, 27, 15,
    13, 12, 17, 10, 19,
    8, 21, 6, 23, 5,
    24, 3, 26, 1, 28,
]
manifest = {
    "num_groups": 30,
    "initial_groups": 5,
    "add_groups": 5,
    "total_groups": 30,
    "num_strata": 1,
    "shared_initial_across_strata": False,
    "sampling": "fixed_from_unweighted_baseline_job_101590",
    "group_order": group_order,
}
temporary = destination.with_suffix(".json.tmp")
temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
temporary.replace(destination)
PY
fi

IFS='|' read -r START_STEP RESUME_CKPT RESUME_TABLE SOURCE_KIND < <(
  python - <<'PY'
import os
import re
from pathlib import Path

output = Path(os.environ["OUTPUT_DIR"])
pairs = []
for checkpoint in output.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", checkpoint.name)
    if not match:
        continue
    step = int(match.group(1))
    table = output / f"step-{step}.context_table.json"
    marker = output / f".step-{step}.safetensors.complete"
    if checkpoint.stat().st_size > 10_000_000_000 and table.is_file() and table.stat().st_size > 0 and marker.is_file():
        pairs.append((step, checkpoint, table))
if pairs:
    step, checkpoint, table = max(pairs, key=lambda item: item[0])
    print(f"{step}|{checkpoint}|{table}|destination")
else:
    print("0|ckpt/BLM/step-12000.safetensors||blm")
PY
)

if (( START_STEP >= TARGET_UPDATES )); then
  printf '[complete] output=%s step=%s target=%s\n' "$OUTPUT_DIR" "$START_STEP" "$TARGET_UPDATES"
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
if [[ "$SOURCE_KIND" == "blm" ]]; then
  CKPT_LOCAL="/tmp/$USER/TTT-Physics/checkpoints/BLM-step12000.safetensors"
else
  CKPT_LOCAL="/tmp/$USER/TTT-Physics/checkpoints/${RUN_NAME}-${OUTPUT_ID}-resume.safetensors"
fi
CKPT_SIGNATURE_FILE="${CKPT_LOCAL}.source"
mkdir -p "$(dirname "$CKPT_LOCAL")"
exec 8>"${CKPT_LOCAL}.lock"
flock 8
source_signature="${CKPT_SOURCE}|$(stat -c '%s|%Y' "$CKPT_SOURCE")"
cached_signature="$(cat "$CKPT_SIGNATURE_FILE" 2>/dev/null || true)"
if [[ ! -s "$CKPT_LOCAL" || "$source_signature" != "$cached_signature" ]]; then
  temporary="${CKPT_LOCAL}.tmp-$$"
  rm -f "$temporary"
  rsync -a "$CKPT_SOURCE" "$temporary"
  chmod 0444 "$temporary"
  mv -f "$temporary" "$CKPT_LOCAL"
  printf '%s\n' "$source_signature" > "$CKPT_SIGNATURE_FILE"
fi
flock -u 8

restart_count="${SLURM_RESTART_COUNT:-0}"
RUN_CONFIG="tmp/slurm/${RUN_NAME}_${SLURM_JOB_ID}_r${restart_count}.yaml"
cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${WAN_LOCAL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"./${OUTPUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${CKPT_LOCAL}\"#" \
  -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${START_STEP}#" \
  "$RUN_CONFIG"
if [[ -n "$RESUME_TABLE" ]]; then
  RESUME_TABLE_ABS="$(readlink -f "$RESUME_TABLE")"
  sed -i -E \
    -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"${RESUME_TABLE_ABS}\"#" \
    "$RUN_CONFIG"
fi

printf '{"timestamp":"%s","job_id":"%s","restart_count":%s,"node":"%s","resume_step":%s,"checkpoint":"%s","context_table":"%s","resume_source":"%s","roi_weight":10,"roi_views":[0],"initial_groups":5,"add_groups":5,"curriculum_steps":1400,"curriculum_variant":"original_1000_plus_c_model","all_context_lr":0.03,"new_context_lr":0.09,"per_rank_frictions":3,"actions_per_friction":6}\n' \
  "$(date '+%m%d-%H%M')" "$SLURM_JOB_ID" "$restart_count" "$(hostname)" \
  "$START_STEP" "$RESUME_CKPT" "$RESUME_TABLE" "$SOURCE_KIND" \
  >> "$OUTPUT_DIR/resume_history.jsonl"

printf '[launch] output=%s resume_step=%s target=%s source=%s batch=3x6 roi=agent:10x ckpt=%s table=%s restart=%s\n' \
  "$OUTPUT_DIR" "$START_STEP" "$TARGET_UPDATES" "$SOURCE_KIND" \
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
