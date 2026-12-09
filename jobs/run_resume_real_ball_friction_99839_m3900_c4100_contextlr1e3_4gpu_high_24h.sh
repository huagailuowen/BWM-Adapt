#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ballfric7-r4100
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_ball_friction_7env_60f_c32_resume4100_contextlr1e3_4gpu.yaml
RUN_TAG=real_ball_friction_7env_c32_resume4100_contextlr1e3_4gpu
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUTPUT_DIR=outputs/${RUN_TAG}_${SLURM_JOB_ID}
SOURCE_RUN=outputs/real_ball_friction_7env_60f_1view_c32_random_oldmethod_4gpu_3env6skill_stage1_5500_99839
RESUME_CKPT=${SOURCE_RUN}/step-3900.safetensors
RESUME_TABLE=${SOURCE_RUN}/phase-0816-2002-step-004100-all_context-curriculum_phase_end.context_table.json
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/ball_friction_7env_1view_20260815
LOCAL_ROOT=/tmp/${USER}/ballfric7_resume4100_${SLURM_JOB_ID}
LOCAL_CKPT=${LOCAL_ROOT}/step-3900.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-4100.context_table.json

mkdir -p logs/slurm tmp/run_configs "$OUTPUT_DIR" "$SHARED_TMP_ROOT" "$LOCAL_ROOT"
exec 7>"$OUTPUT_DIR/.training.lock"
if ! flock -n 7; then
  echo "[error] another training process owns $OUTPUT_DIR/.training.lock" >&2
  exit 1
fi

for required in "$RESUME_CKPT" "$RESUME_TABLE" "$BASE_CONFIG"; do
  [[ -s "$required" ]] || { echo "[error] missing resume input: $required" >&2; exit 2; }
done
[[ $(stat -c %s "$RESUME_CKPT") -gt 10000000000 ]] || {
  echo "[error] step-3900 checkpoint is unexpectedly small" >&2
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
) 8>"${SHARED_TMP_ROOT}/real_ball_friction_7env_1view_20260815.lock"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  model_paths: .*|  model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  dataset_base_path: .*|  dataset_base_path: \"${LOCAL_DATA}\"|" \
  -e "s|^  output_path: .*|  output_path: \"./${OUTPUT_DIR}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e "s|^  grouped_context_resume_context_table: .*|  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"|" \
  -e "s|^  grouped_context_local_checkpoint_root: .*|  grouped_context_local_checkpoint_root: \"${LOCAL_ROOT}/checkpoints\"|" \
  "$RUN_CONFIG"

cat > "$OUTPUT_DIR/resume_history.jsonl" <<JSON
{"job_id":"${SLURM_JOB_ID}","resume_step":4100,"model_step":3900,"context_step":4100,"model_lr":1e-5,"context_lr":0.001,"model_weight_decay":0.01,"context_weight_decay":0.0,"gpus":4,"optimizer":"fresh_at_launch_then_continuous_across_phases","checkpoint":"${RESUME_CKPT}","context_table":"${RESUME_TABLE}"}
JSON

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUTPUT_DIR} resume_step=4100 gpus=4"
echo "[source] model_step=3900 context_step=4100 source_run=${SOURCE_RUN}"
echo "[schedule] model4101-4300; C4301-4500; model4501-4700; repeat C200/model200 through5500"
echo "[lr] model=1e-5 model_weight_decay=0.01 C=0.001 C_weight_decay=0"
echo "[optimizer] fresh at launch; continuous across phase changes; no displacement clipping"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=${LOCAL_ROOT}/checkpoints

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters
