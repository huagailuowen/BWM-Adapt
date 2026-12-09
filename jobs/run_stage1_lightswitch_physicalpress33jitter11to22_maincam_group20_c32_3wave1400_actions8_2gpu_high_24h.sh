#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsphy33mc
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

BASE_CONFIG=configs/train/train_lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_stage1_4500.yaml
RUN_TAG=lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_high2gpu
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
dataset=robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
metadata=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl
event_definition=generator_recorded_physical_button_trigger_only
forbidden_crop_inputs=lamp_transition,controls_lamp,causal_class
window=33_original_frames_at_30fps
event_window_index=uniform_deterministic_11_to_22_inclusive
camera=main_only_no_wrist
action=unchanged_7d_absolute_eef_padded_to_bwm_14d
contexts=20_random_episode_groups_5_per_environment
curriculum=4_initial_then_4_per_wave_for_3_waves_12_active_8_heldout
schedule=300_model_plus_3x1400
new_context_lr=0.09
mid_new_context_lr=0.06
all_context_lr=0.03
structured_updates=4500
per_gpu_environments=4
actions_per_environment_per_update=8
per_gpu_microbatches=32
world_size=2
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
echo "[batch] per_gpu_environments=4 actions_per_environment=8 per_gpu_microbatches=32 world_size=2"
echo "[window] physical_press_event num_frames=33 frame_stride=1 event_window_index=11..22 camera=main_only"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters
