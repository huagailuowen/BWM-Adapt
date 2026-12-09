#!/usr/bin/env bash
#SBATCH -J pb5-r10-c35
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
cd /afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE_CONFIG="configs/train/train_push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_4gpu_3fric6action_initial5_add5_1400_model300_stage1_8700.yaml"
METADATA="data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl"
SOURCE_ROOT="outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_initial5_add5_1400_model300_3fric6action_stage1_8700_102492"
SOURCE_STEP=3500
SOURCE_CKPT="$SOURCE_ROOT/step-${SOURCE_STEP}.safetensors"
SOURCE_TABLE="$SOURCE_ROOT/step-${SOURCE_STEP}.context_table.json"
OUTPUT_ID="${RUN_OUTPUT_ID:-${SLURM_JOB_ID}}"
OUTPUT_DIR="outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_resume3500_stage1_8700_${OUTPUT_ID}"
TARGET_UPDATES=8700
RUN_NAME="pb5-r10-c35"
export OUTPUT_DIR TARGET_UPDATES

mkdir -p "$OUTPUT_DIR" tmp/slurm logs/slurm
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  printf '[error] another process owns %s/.training.lock\n' "$OUTPUT_DIR" >&2
  exit 1
fi
for required in "$BASE_CONFIG" "$METADATA" "$SOURCE_CKPT" "$SOURCE_TABLE" "$SOURCE_ROOT/curriculum_group_order.json"; do
  if [[ ! -s "$required" ]]; then
    printf '[error] missing required source: %s\n' "$required" >&2
    exit 1
  fi
done
if [[ ! -s "$OUTPUT_DIR/curriculum_group_order.json" ]]; then
  cp "$SOURCE_ROOT/curriculum_group_order.json" "$OUTPUT_DIR/curriculum_group_order.json"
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
    source_root = Path("outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_initial5_add5_1400_model300_3fric6action_stage1_8700_102492")
    print(f"3500|{source_root / 'step-3500.safetensors'}|{source_root / 'step-3500.context_table.json'}|source102492")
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
# Do not create another per-job checkpoint copy in /tmp. The failed 103112
# launch filled haic-hgx-7 by duplicating the same 10+ GB checkpoint already
# staged by inference job 103113. Reuse that exact read-only file when this job
# lands on the same node; otherwise load the immutable AFS source directly.
INFER_CACHE="/tmp/$USER/pb5_r10_step3500_eval_103113/step-3500.safetensors"
if [[ "$START_STEP" == "3500" && -s "$INFER_CACHE" ]] && \
   [[ "$(stat -c '%s' "$INFER_CACHE")" == "$(stat -c '%s' "$CKPT_SOURCE")" ]]; then
  CKPT_LOCAL="$INFER_CACHE"
  CKPT_LOAD_SOURCE="inference_cache_103113"
else
  CKPT_LOCAL="$CKPT_SOURCE"
  CKPT_LOAD_SOURCE="afs_direct"
fi
# Remove only the known incomplete file created by the failed launch.
rm -f "/tmp/$USER/TTT-Physics/checkpoints/pb5-r10-c35-103112-resume.safetensors.tmp-2211331"

restart_count="${SLURM_RESTART_COUNT:-0}"
RUN_CONFIG="tmp/slurm/${RUN_NAME}_${SLURM_JOB_ID}_r${restart_count}.yaml"
cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${WAN_LOCAL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"./${OUTPUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${CKPT_LOCAL}\"#" \
  -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${START_STEP}#" \
  -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"$(readlink -f "$RESUME_TABLE")\"#" \
  "$RUN_CONFIG"

printf '{"timestamp":"%s","job_id":"%s","restart_count":%s,"node":"%s","resume_step":%s,"checkpoint":"%s","context_table":"%s","resume_source":"%s","checkpoint_load_source":"%s","optimizer":"fresh","roi_weight":10,"roi_views":[0]}\n' \
  "$(date '+%m%d-%H%M')" "$SLURM_JOB_ID" "$restart_count" "$(hostname)" "$START_STEP" \
  "$RESUME_CKPT" "$RESUME_TABLE" "$SOURCE_KIND" "$CKPT_LOAD_SOURCE" >> "$OUTPUT_DIR/resume_history.jsonl"
printf '[launch] output=%s resume_step=%s target=%s source=%s load_source=%s ckpt=%s table=%s\n' \
  "$OUTPUT_DIR" "$START_STEP" "$TARGET_UPDATES" "$SOURCE_KIND" "$CKPT_LOAD_SOURCE" "$RESUME_CKPT" "$RESUME_TABLE"
hostname
nvidia-smi

export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 NCCL_DEBUG=WARN
PORT=$((29500 + SLURM_JOB_ID % 1000))
exec python -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 4 --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG"
