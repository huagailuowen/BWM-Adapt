#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pbdabs-r3500
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE_CONFIG=configs/train/train_push_box_dense_play_absolute_eef_4fric_41f_stride20_c32_3env6chunk_alt200_stage1_16300.yaml
SOURCE_OUTPUT=outputs/push_box_dense_play_absolute_eef_4fric_c32_3env6chunk_alt200_stage1_16300_20260720
SOURCE_CKPT=$SOURCE_OUTPUT/step-3500.safetensors
SOURCE_TABLE=$SOURCE_OUTPUT/step-3500.context_table.json
RESUME_STEP=3500
TARGET_UPDATES=16300
OUTPUT_DIR=outputs/push_box_dense_play_absolute_eef_4fric_c32_3env6chunk_alt200_stage1_resume3500_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/push_dense_abs4_c32_resume3500_${SLURM_JOB_ID}.yaml

SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED_ROOT/ckpt/push_dense_abs4_step3500.safetensors
MODEL_LOCK=$SHARED_ROOT/Wan2.2-TI2V-5B.lock
CKPT_LOCK=$SHARED_ROOT/push_dense_abs4_step3500.lock

[[ -s "$SOURCE_CKPT" ]] || { echo "Missing source checkpoint: $SOURCE_CKPT" >&2; exit 3; }
[[ -s "$SOURCE_TABLE" ]] || { echo "Missing source context table: $SOURCE_TABLE" >&2; exit 3; }
mkdir -p "$OUTPUT_DIR" tmp/run_configs logs/slurm "$SHARED_ROOT" "$(dirname "$LOCAL_CKPT")"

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
    rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
  fi
) 8>"$CKPT_LOCK"

SOURCE_TABLE_ABS=$(readlink -f "$SOURCE_TABLE")
cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${LOCAL_MODEL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"./${OUTPUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${LOCAL_CKPT}\"#" \
  "$RUN_CONFIG"

if grep -q '^  grouped_context_resume_context_table:' "$RUN_CONFIG"; then
  sed -i -E \
    -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"${SOURCE_TABLE_ABS}\"#" \
    -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${RESUME_STEP}#" \
    "$RUN_CONFIG"
else
  sed -i "/^  grouped_context_sampling_mode:/a\\
  grouped_context_resume_context_table: \"${SOURCE_TABLE_ABS}\"\\
  grouped_context_resume_step: ${RESUME_STEP}" "$RUN_CONFIG"
fi

# Keep an explicit handoff pair in the new output directory. These are
# symlinks, so checkpoint pruning cannot delete the original step-3500 files.
ln -sfn "$(readlink -f "$SOURCE_CKPT")" "$OUTPUT_DIR/step-3500.safetensors"
ln -sfn "$SOURCE_TABLE_ABS" "$OUTPUT_DIR/step-3500.context_table.json"

cat > "$OUTPUT_DIR/resume_manifest.txt" <<EOF
source_checkpoint=$(readlink -f "$SOURCE_CKPT")
source_context_table=$SOURCE_TABLE_ABS
resume_step=$RESUME_STEP
target_updates=$TARGET_UPDATES
optimizer_state=fresh
automatic_continuation=false
run_config=$RUN_CONFIG
EOF

PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "[launch] job=$SLURM_JOB_ID resume=$RESUME_STEP target=$TARGET_UPDATES output=$OUTPUT_DIR"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

set +e
timeout --signal=TERM --kill-after=180s 81000s \
  python -m accelerate.commands.launch \
    --multi_gpu \
    --num_machines 1 \
    --num_processes 2 \
    --num_cpu_threads_per_process 8 \
    --main_process_port "$PORT" \
    --mixed_precision bf16 \
    scripts/train_stage1_grouped_context.py \
    --config "$RUN_CONFIG"
STATUS=$?
set -e

if (( STATUS == 0 || STATUS == 124 || STATUS == 137 || STATUS == 143 )); then
  echo "[segment-end] status=$STATUS output=$OUTPUT_DIR"
  exit 0
fi
echo "[failed] status=$STATUS output=$OUTPUT_DIR" >&2
exit "$STATUS"
