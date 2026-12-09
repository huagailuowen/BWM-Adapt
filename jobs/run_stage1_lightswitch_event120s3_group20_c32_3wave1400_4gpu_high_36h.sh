#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsev120c32
#SBATCH -p yejin
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event120s3_group20_c32_3wave1400_stage1_4500.yaml
RUN_TAG=lightswitch_randominitial_abs_eef_event120s3_group20_c32_3wave1400_high4gpu
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${SHARED_ROOT}/ckpt/BLM/step-12000.safetensors
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_ROOT}/ckpt.lock

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_ROOT"
cp "$BASE_CONFIG" "$RUN_CONFIG"

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then
    mkdir -p "$(dirname "$LOCAL_CKPT")"
    rsync -a ckpt/BLM/step-12000.safetensors "$LOCAL_CKPT"
  fi
) 8>"$CKPT_LOCK"

sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt/BLM/step-12000.safetensors|${LOCAL_CKPT}|" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/experiment_manifest.txt" <<EOF
comparison_parent=lightswitch_event33_group20_job95498
controlled_difference=temporal_window_only
window=41_model_frames_stride3_raw_span120
groups=same_seeded_random_group20_membership
curriculum=same_300_plus_3x1400
structured_updates=4500
training_seed=20260801
world_size=4
per_gpu_batch=4_environments_x_4_event_windows
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket

s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} updates=4500"
echo "[window] num_frames=41 stride=3 raw_span=120 target_fps=10"
echo "[batch] per_gpu_environments=4 chunks_per_environment=4 per_gpu_microbatches=16 world_size=4"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters
