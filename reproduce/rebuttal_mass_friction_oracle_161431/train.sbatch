#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --job-name=mf-oracle-z32-main-mb4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/tmp/massfric_oracle_training_20261108/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/tmp/massfric_oracle_training_20261108/%x-%j.err
set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
RUN=/hai/scratch/cyzhou05/tmp/massfric_oracle_training_20261108
BENCH=/hai/scratch/cyzhou05/tmp/massfric_singleview_efficiency_20261021
STARTED_AT=$(date +%s)
export BWM_ORACLE_DEADLINE=$((STARTED_AT + 84600))
export MF_TRAIN_LOCAL_ROOT=/tmp/${USER}/massfric_oracle_${SLURM_JOB_ID}
export MF_TRAIN_LOCAL_REPO=${MF_TRAIN_LOCAL_ROOT}/repo
export MF_TRAIN_MODEL_CACHE=/tmp/${USER}/bwm_shared_cache
export MF_TRAIN_SOURCE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_canonical_framewise_900eps_lerobot
export MF_TRAIN_TEMPLATE=${RUN}/train_mainview.yaml
export MF_TRAIN_OUTPUT=${REPO}/outputs/mass_friction100_canonical_mainview_oracle_z32_4h200_pergpu4e6a_mb4_active84_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR=${MF_TRAIN_LOCAL_ROOT}/triton
if [[ -e "$MF_TRAIN_OUTPUT" ]]; then
    printf 'Refusing to overwrite %s\n' "$MF_TRAIN_OUTPUT" >&2
    exit 1
fi
mkdir -p "$MF_TRAIN_OUTPUT/launch" "$MF_TRAIN_LOCAL_REPO" "$MF_TRAIN_MODEL_CACHE/ckpt/BLM"
cp "$RUN"/{train.sbatch,prepare_data.py,train_mainview.yaml} "$MF_TRAIN_OUTPUT/launch/"
cp "$REPO/scripts/train_mass_friction_oracle_cached.py" "$MF_TRAIN_OUTPUT/launch/"
printf '[launch] output=%s local=%s\n' "$MF_TRAIN_OUTPUT" "$MF_TRAIN_LOCAL_ROOT"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
LOCAL_SITE=${MF_TRAIN_MODEL_CACHE}/mf_local_runtime_20261021
(
    flock 7
    if [[ ! -f "$LOCAL_SITE/.full_ready" ]]; then
        mkdir -p "$LOCAL_SITE"
        if [[ ! -f "$LOCAL_SITE/.ready" ]]; then
            tar -xf "$BENCH/local_runtime.tar" -C "$LOCAL_SITE"
            touch "$LOCAL_SITE/.ready"
        fi
        tar -xf "$BENCH/extra_runtime.tar" -C "$LOCAL_SITE"
        touch "$LOCAL_SITE/.full_ready"
    fi
) 7>"${MF_TRAIN_MODEL_CACHE}/mf_local_runtime_20261021.lock"
tar -xf "$BENCH/trainer_code.tar" -C "$MF_TRAIN_LOCAL_REPO"
tar -xf "$RUN/current_training_code.tar" -C "$MF_TRAIN_LOCAL_REPO"
export PYTHONPATH="$LOCAL_SITE:$MF_TRAIN_LOCAL_REPO:$MF_TRAIN_LOCAL_REPO/scripts:${PYTHONPATH:-}"
MODEL=${MF_TRAIN_MODEL_CACHE}/Wan2.2-TI2V-5B
CHECKPOINT=${MF_TRAIN_MODEL_CACHE}/ckpt/BLM/step-12000.safetensors
(
    flock 9
    if [[ ! -f "$MODEL/.copy_complete" ]]; then
        mkdir -p "$MODEL"
        rsync -a "$REPO/models/Wan2.2-TI2V-5B/" "$MODEL/"
        touch "$MODEL/.copy_complete"
    fi
) 9>"${MF_TRAIN_MODEL_CACHE}/Wan2.2-TI2V-5B.lock"
(
    flock 8
    if [[ ! -s "$CHECKPOINT" ]]; then
        rsync -a "$REPO/ckpt/BLM/step-12000.safetensors" "$CHECKPOINT.partial-${SLURM_JOB_ID}"
        mv "$CHECKPOINT.partial-${SLURM_JOB_ID}" "$CHECKPOINT"
    fi
) 8>"${MF_TRAIN_MODEL_CACHE}/ckpt.lock"
cd "$MF_TRAIN_LOCAL_REPO"
"$REPO/.venv/bin/python" "$RUN/prepare_data.py"
"$REPO/.venv/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
    scripts/train_mass_friction_oracle_cached.py --config "$MF_TRAIN_OUTPUT/config.yaml"
date -Is
