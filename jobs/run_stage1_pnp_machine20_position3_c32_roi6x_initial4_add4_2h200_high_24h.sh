#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pnp-c32-roi6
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

BASE_CONFIG=configs/train/train_pnp_machine20_position3_jointabs_stride3_c32_oldrandom_roi6x_initial4_add4_stage1_6500.yaml
RUN_TAG=pnp_machine20_position3_jointabs_stride3_c32_oldrandom_roi6x_initial4_add4_stage1_6500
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
dataset=libero_last_joint_source_state_action_bank_20machine_3position_10source_600eps_lerobot_2026-08-20_hai-machine
context=one_random_C32_per_target_machine
window=121_raw_frames_stride3_41_model_frames
sampling_per_env=2_distinct_positions_x_3_distinct_actions
focus_per_position=2_phase1_plus_1_general
batch_per_rank=3_env_x_6_chunks
effective_batch=2_ranks_x_18_chunks_36
curriculum_active_machines=4_to_8_to_12_to_16_to_20
curriculum=300_model_plus_5x1000_then_C200_model200
structured_updates=6500
protected_checkpoint=2300
regular_checkpoint_policy=end_of_every_model_phase_keep_latest_2
spatial_loss_mode=fixed_polygon_mean_normalized
spatial_loss_view=single_external_camera_index_0
spatial_loss_source=640x640
spatial_loss_roi_polygon=180,50;460,50;445,360;375,520;190,520;130,360
spatial_loss_roi_area_fraction=0.322815
spatial_loss_roi_to_background_weight=6_to_1
spatial_loss_equal_mse_roi_share=0.740947
action=raw_absolute_7_joint_targets_plus_absolute_gripper_padded_8_to_14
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
echo "[batch] per_rank=3 env x 2 positions x 3 actions; world_size=2 effective=36"
echo "[schedule] active machines 4->8->12->16->20; curriculum through 5300; post C200/model200 through 6500"
echo "[spatial_loss] external view ROI area=0.322815 weight=6 equal-MSE-share=0.740947"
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
