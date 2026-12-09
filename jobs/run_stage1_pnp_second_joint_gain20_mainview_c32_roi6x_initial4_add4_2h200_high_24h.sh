#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pnp-j2g-main
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_pnp_second_joint_gain20_position3_jointabs_stride3_mainview_c32_oldrandom_roi6x_initial4_add4_stage1_6500.yaml
RUN_TAG=pnp_second_joint_gain20_mainview_c32_oldrandom_roi6x_initial4_add4_stage1_6500
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${SHARED_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_STAGE=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}/checkpoints
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_ROOT}/ckpt.lock

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_ROOT" "$LOCAL_STAGE"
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
  -e "s|^  grouped_context_local_checkpoint_root: .*|  grouped_context_local_checkpoint_root: \"${LOCAL_STAGE}\"|" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/experiment_manifest.txt" <<EOF
dataset=libero_second_joint_gain_source_state_action_bank_20machine_3position_10source_600eps_lerobot_2026-08-29_hai-machine
dynamics=joint index 1 command response gain 0.5 to 2.0
views=observation.images.image only
context=one random C32 per target machine
window=121 raw frames stride3 producing 41 model frames
sampling_per_env=2 distinct positions x 3 distinct actions
focus_per_position=2 phase1 plus 1 general
batch_per_rank=3 env x 6 chunks = 18
effective_batch=2 ranks x 18 chunks = 36
curriculum_active_machines=4_to_8_to_12_to_16_to_20
curriculum=300 model warmup plus 5x1000 then C200/model200
structured_updates=6500
protected_checkpoint=2300
regular_checkpoint_policy=end_of_every_model_phase_keep_latest_2
spatial_loss_mode=fixed_polygon mean-normalized
spatial_loss_view=single main agent view index 0
spatial_loss_source=224x224
spatial_loss_roi_polygon=63,18;161,18;156,126;131,182;67,182;46,126
spatial_loss_roi_area_fraction_approx=0.322815
spatial_loss_roi_to_background_weight=6_to_1
spatial_loss_equal_mse_roi_share_approx=0.740947
action=raw absolute 7 joint targets plus absolute gripper padded 8 to 14
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} updates=6500"
echo "[views] one main agent view only; ROI6x on view0"
echo "[batch] per_rank=3 env x 2 positions x 3 actions = 18; world_size=2 effective=36"
echo "[schedule] active machines 4->8->12->16->20; curriculum through 5300; post C200/model200 through 6500"
echo "[checkpoint] model-phase ends; keep latest 2 plus protected step-2300"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=$LOCAL_STAGE
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters
