#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls675-zseed
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=01:30:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
CKPT=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299/step-3696.safetensors
TABLE=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299/step-3696.context_table.json
FAILED_TRAJECTORY=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429/stage2_balanced8_fixed_t500_80step_90435/context_trajectory.jsonl
OUTPUT_ROOT=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429/sample0675_boundary_study/seedcheck_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/$USER/lightswitch_90299_sample0675_seedcheck_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$OUTPUT_ROOT" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

for SEED in 20260719 20260720; do
  OUTPUT=$OUTPUT_ROOT/seed_${SEED}
  mkdir -p "$OUTPUT"
  timeout 2400 .venv/bin/python scripts/infer_context_boundary_sweep.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --context_table_path "$LOCAL_TABLE" \
    --failed_trajectory_path "$FAILED_TRAJECTORY" \
    --sample_index 675 \
    --oracle_group 2 \
    --target_groups 0 1 3 \
    --target_line_specs "0:0.26,0.27,0.28,0.29,1.0;1:0.34,0.35,0.36,0.37,1.0;3:1.0" \
    --failed_alphas "0.42,0.43,0.44,0.45" \
    --radial_directions 0 \
    --frame_stride 3 \
    --sweep_output_path "$OUTPUT" \
    --skip_existing \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 10 \
    --quality 6 \
    --seed "$SEED"
done

echo "[summary] output=$OUTPUT_ROOT"
