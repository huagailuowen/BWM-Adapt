#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ballfric-r2300
#SBATCH -p yejin
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=350G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_ball_friction_8env_60f_c32_resume2300_model3e6_2gpu.yaml
RUN_CONFIG=tmp/run_configs/ballfric_resume2300_model3e6_2gpu_${SLURM_JOB_ID}.yaml
OUTPUT_DIR=outputs/real_ball_friction_8env_60f_c32_random_stable_post2300_4gpu_3env6skill_stage1_5500_98122
PROTECTED_BACKUP=/hai/scratch/cyzhou05/projects/TTT-Physics/checkpoint_backups/ballfric_98122_step2300
RESUME_CKPT=${PROTECTED_BACKUP}/step-2300.safetensors
RESUME_TABLE=${PROTECTED_BACKUP}/step-2300.context_table.json
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/ball_friction_20260809
LOCAL_ROOT=/tmp/${USER}/ballfric_resume2300_${SLURM_JOB_ID}
LOCAL_CKPT=${LOCAL_ROOT}/step-2300.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-2300.context_table.json

mkdir -p logs/slurm tmp/run_configs "$OUTPUT_DIR" "$SHARED_TMP_ROOT" "$LOCAL_ROOT"
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  echo "[error] another training process owns $OUTPUT_DIR/.training.lock" >&2
  exit 1
fi

for required in "$RESUME_CKPT" "$RESUME_TABLE" "$BASE_CONFIG"; do
  [[ -s "$required" ]] || { echo "[error] missing protected resume input: $required" >&2; exit 2; }
done
[[ $(stat -c %s "$RESUME_CKPT") -gt 10000000000 ]] || {
  echo "[error] protected step-2300 checkpoint is unexpectedly small" >&2
  exit 3
}

trap 'find "$LOCAL_ROOT" -depth -delete 2>/dev/null || true' EXIT
rsync -a "$RESUME_CKPT" "$LOCAL_CKPT"
rsync -a "$RESUME_TABLE" "$LOCAL_TABLE"

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock"

(
  flock 8
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 8>"${SHARED_TMP_ROOT}/real_ball_friction_20260809.lock"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  model_paths: .*|  model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  dataset_base_path: .*|  dataset_base_path: \"${LOCAL_DATA}\"|" \
  -e "s|^  output_path: .*|  output_path: \"./${OUTPUT_DIR}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e "s|^  grouped_context_resume_context_table: .*|  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"|" \
  -e "s|^  grouped_context_local_checkpoint_root: .*|  grouped_context_local_checkpoint_root: \"${LOCAL_ROOT}/checkpoints\"|" \
  "$RUN_CONFIG"

cat >> "$OUTPUT_DIR/resume_history.jsonl" <<EOF
{"job_id":"${SLURM_JOB_ID}","resume_step":2300,"model_lr":3e-6,"gpus":2,"optimizer":"fresh_at_launch_and_reset_each_model_phase","checkpoint":"${RESUME_CKPT}","context_table":"${RESUME_TABLE}"}
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUTPUT_DIR} resume_step=2300 gpus=2"
echo "[optimizer] fresh at launch; clear model Adam state at every model-phase entry"
echo "[lr] model_peak=3e-6 model_phase_warmup=30 context=0.015 context_radius=0.4"
echo "[protected] source=${PROTECTED_BACKUP}; training writes only output top-level steps >2300"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=${LOCAL_ROOT}/checkpoints

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters
