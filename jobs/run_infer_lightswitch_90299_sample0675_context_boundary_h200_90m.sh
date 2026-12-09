#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls675-zbound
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
OUTPUT=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429/sample0675_boundary_study/sweep_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/$USER/lightswitch_90299_sample0675_boundary_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$OUTPUT" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUTPUT/experiment_manifest.txt" <<EOF
sample_index=675
sample_semantics=environment2_blue_only_blue_press_initially_off
oracle_context=environment2_stage1_table
fixed_generation_seed=20260717
directions=environment0,environment1,environment3,failed_stage2_endpoint,three_random_radial
line_alphas=0.05,0.1,0.2,0.3,0.4,0.55,0.7,0.85,1.0
radial_radii=0.05,0.1,0.2,0.35,0.5
frame_stride=3
num_inference_steps=25
wall_time_limit=90_minutes
EOF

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

timeout 5250 .venv/bin/python scripts/infer_context_boundary_sweep.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --context_table_path "$LOCAL_TABLE" \
  --failed_trajectory_path "$FAILED_TRAJECTORY" \
  --sample_index 675 \
  --oracle_group 2 \
  --target_groups 0 1 3 \
  --line_alphas "0.05,0.1,0.2,0.3,0.4,0.55,0.7,0.85,1.0" \
  --radial_radii "0.05,0.1,0.2,0.35,0.5" \
  --radial_directions 3 \
  --radial_seed 20260717 \
  --frame_stride 3 \
  --sweep_output_path "$OUTPUT" \
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260717

echo "[summary] output=$OUTPUT"
