#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-ttt-cache
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err
set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$REPO/results/efficiency_analysis/support_k/ttt_cached_levels/job_${SLURM_JOB_ID}/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_ttt_cached_levels_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/ckpt/BLM/step-12000.safetensors"
CKPT="$CACHE/trained_ckpts/event80-ttt-uniform8-109313-step2000.safetensors"
SOURCE_CKPT=outputs/method_benchmarks/pushbox_friction_event80/ttt_kqv_oneminute_uniform8_3envpergpu_job109313/checkpoints/step-2000.safetensors
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$(dirname "$BLM")" "$(dirname "$CKPT")" logs/methods
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$BLM" ]]; then rsync -a ckpt/BLM/step-12000.safetensors "$BLM"; fi
) 8>"$CACHE/ckpt.lock"
(
  flock 7
  if [[ ! -s "$CKPT" ]]; then rsync -a "$SOURCE_CKPT" "$CKPT"; fi
) 7>"$CACHE/trained_ckpts/event80-ttt-uniform8-109313-step2000.lock"
export EFF_RESULT_DIR="$RUN"
.venv/bin/python "${EFF_TTT_BENCH_ENTRY:-scripts/evaluation/benchmark_event80_ttt_cached_levels.py}" \
  --config configs/train/train_push_box_event80_ttt_kqv_oneminute_uniform8_3envpergpu_2gpu_24h.yaml \
  --model_paths "$MODEL" --ckpt_path "$BLM" --ttt_checkpoint_path "$CKPT" \
  --sample_indices 1,2,3,4,5 --support_indices 0,6,7,8 \
  --output_path "$SCRATCH/videos" --num_inference_steps 25 \
  --cfg_scale 1 --fps 20 --quality 6 --seed 20260708
