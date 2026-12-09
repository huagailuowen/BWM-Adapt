#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls675-flowloss
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
CKPT=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299/step-3696.safetensors
SWEEP_ROOT=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429/sample0675_boundary_study/refine_90453
METADATA=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
OUTPUT=outputs/infer_lightswitch_90299_step3696_joint_stage1_stage2_grid_pca_90429/sample0675_boundary_study/flow_loss_eval_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/$USER/lightswitch_90299_sample0675_flowloss_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors

mkdir -p "$OUTPUT" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUTPUT/experiment_manifest.txt" <<EOF
sample_index=675
latent_source=$SWEEP_ROOT/sweep_manifest.json
semantic_labels=$SWEEP_ROOT/boundary_metrics.csv
num_latent_points=102
random_t_draws_per_point=16
fixed_t500_draws_per_point=16
common_random_numbers=true
flow_loss=weighted_mse_over_all_predicted_future_latents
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

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/evaluate_lightswitch_latent_flow_loss.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --frame_stride 3 \
  --analysis_manifest_path "$SWEEP_ROOT/sweep_manifest.json" \
  --analysis_metrics_path "$SWEEP_ROOT/boundary_metrics.csv" \
  --analysis_support_metadata_path "$METADATA" \
  --analysis_output_path "$OUTPUT" \
  --analysis_sample_index 675 \
  --analysis_draws 16 \
  --analysis_fixed_timestep 500 \
  --analysis_seed 20260721 \
  --seed 20260721

echo "[summary] output=$OUTPUT"
