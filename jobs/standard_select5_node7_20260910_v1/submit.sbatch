#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --job-name=std97-select5-node7
#SBATCH --nodelist=haic-hgx-7
#SBATCH --gres=gpu:5
#SBATCH --constraint=180G
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.err
set -euo pipefail
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
info=$(scontrol show job "$SLURM_JOB_ID" -o)
start=${info#* StartTime=}
start=${start%% *}
start_epoch=$(date -d "$start" +%s)
export BWM_STANDARD_DEADLINE_EPOCH=$((start_epoch + 84600))
export PYTHONUNBUFFERED=1
printf '[allocation] job=%s node=%s start=%s visible=%s slurm_gpus=%s deadline=%s\n' \
    "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$start" "${CUDA_VISIBLE_DEVICES:-}" \
    "${SLURM_JOB_GPUS:-}" "$BWM_STANDARD_DEADLINE_EPOCH"
exec .venv/bin/python jobs/standard_select5_node7_20260910_v1/launch.py
