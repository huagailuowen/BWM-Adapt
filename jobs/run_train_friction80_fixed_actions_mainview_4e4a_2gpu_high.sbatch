#!/usr/bin/env bash
#SBATCH --job-name=fric80-fixed-4e4a35
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --qos=yejin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint="141G|180G"
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BWM_REQUIRE_CUDA=1 BWM_EXPECTED_WORLD_SIZE=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="$REPO/outputs/friction80_fixed_actions_mainview_c32_2gpu_4e4a_active35_20261117"
LOCAL="/tmp/cyzhou05/bwm_fixed_actions_$SLURM_JOB_ID"
export BWM_WALLCLOCK_CHECKPOINT_AT=$(( $(date +%s) + 84600 ))
printf 'Job=%s node=%s output=%s local=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$OUT" "$LOCAL"
nvidia-smi -L
df -h /tmp
python -u scripts/train_stage1_cached_mainview.py stage --output "$OUT" --local "$LOCAL"
python -u -m accelerate.commands.launch --multi_gpu --num_processes 2 \
  --num_cpu_threads_per_process 4 --mixed_precision bf16 \
  --main_process_port "$((20000 + SLURM_JOB_ID % 30000))" \
  scripts/train_stage1_cached_mainview.py train --output "$OUT" --local "$LOCAL"
