#!/usr/bin/env bash
#SBATCH --job-name=tilt4-gauss5
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
PARENT=${1:?multistart output directory required}
REFERENCE=$REPO/outputs/infer_tilt_fixed_actions_main120_step12000_20env_k1
SOURCE=$REPO/outputs/friction80_fixed_actions_mainview_c32_2gpu_6e8a_active35_20261108/protected_checkpoints/step-12000/step-12000.safetensors
TABLE=${SOURCE%.safetensors}.context_table.json
RUNTIME_SEED=20260708
SEEDS=(20261129 20261130 20261131 20261132 20261133)
CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
FILES=(diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth)
for candidate in "$WAN" /tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B; do
  complete=true
  for file in "${FILES[@]}"; do if [[ ! -s "$candidate/$file" ]]; then complete=false; fi; done
  if [[ "$complete" == true ]]; then WAN=$candidate; break; fi
done
CHECKPOINT=$CACHE/event80_checkpoints/fixed_actions_main120_161154_step12000.safetensors
mkdir -p "$CACHE" "$WAN" "$(dirname "$CHECKPOINT")" "$PARENT"
nvidia-smi -L
df -h /tmp
(
  flock 9
  for file in "${FILES[@]}"; do
    if [[ ! -s "$WAN/$file" ]]; then
      rsync -aL --partial "models/Wan2.2-TI2V-5B/$file" "$WAN/$file.partial"
      mv "$WAN/$file.partial" "$WAN/$file"
    fi
  done
) 9>"$CACHE/staging.lock"
(
  flock 8
  if [[ ! -s "$CHECKPOINT" ]] || [[ $(stat -c %s "$CHECKPOINT") != $(stat -Lc %s "$SOURCE") ]]; then
    rsync -aL --partial "$SOURCE" "$CHECKPOINT.partial"
    mv "$CHECKPOINT.partial" "$CHECKPOINT"
  fi
) 8>"$CHECKPOINT.lock"
printf '%s\n' "$SLURM_JOB_ID" > "$PARENT/slurm_job_id.txt"
for INITIALIZATION_SEED in "${SEEDS[@]}"; do
  OUT=$PARENT/seed$INITIALIZATION_SEED
  if [[ -f "$OUT/.evaluation_complete" ]]; then continue; fi
  python scripts/evaluation/fixed_actions_multiseed.py prepare --output-dir "$OUT" \
    --reference-dir "$REFERENCE" --checkpoint "$SOURCE" --table "$TABLE" --seed "$RUNTIME_SEED" \
    --initialization-seed "$INITIALIZATION_SEED" --mu-indices 0,15,16,14
  PROTOCOL=$OUT/protocol
  source "$PROTOCOL/indices.env"
  if [[ ! -f "$OUT/.raw_complete" ]]; then
    mkdir -p "$OUT/raw/initial_z"
    python scripts/evaluation/infer_fixed_actions_entry.py stage1 --config "$PROTOCOL/inference_config.yaml" \
      --model_paths "$WAN" --ckpt_path "$CHECKPOINT" --sample_indices "$ALL_INDICES" \
      --physical_context_override "$INITIAL_Z" --output_path "$OUT/raw/initial_z" --skip_existing \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed "$RUNTIME_SEED"
    ARM_OUT=$OUT/arms/normal
    mkdir -p "$ARM_OUT/raw/support" "$ARM_OUT/transfer/raw"
    python scripts/evaluation/infer_fixed_actions_entry.py stage2 --config "$PROTOCOL/inference_config.yaml" \
      --model_paths "$WAN" --ckpt_path "$CHECKPOINT" --stage2_ckpt_path "$CHECKPOINT" \
      --dataset_metadata_path "$PROTOCOL/evaluation_metadata.jsonl" \
      --support_metadata_path "$PROTOCOL/evaluation_metadata.jsonl" --stage2_group_keys mu_index \
      --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 --ttt_support_gradient_accumulation \
      --ttt_initial_context_table_path "$PROTOCOL/initial_gaussian.context_table.json" \
      --ttt_context_table_path "$PROTOCOL/active35.context_table.json" --ttt_context_active_values "$ACTIVE_FRICTIONS" \
      --sample_indices "$NORMAL_SUPPORTS" --output_path "$ARM_OUT/raw/support" \
      --comparison_output_path "$ARM_OUT/support_comparisons" \
      --ttt_context_trajectory_path "$ARM_OUT/context_trajectory.jsonl" \
      --ttt_transfer_targets_by_source "$NORMAL_TRANSFER_MAP" --ttt_transfer_output_path "$ARM_OUT/transfer/raw" \
      --ttt_transfer_plan_output_path "$ARM_OUT/transfer/transfer_plan.json" \
      --ttt_transfer_skip_existing --skip_existing --resume_context_trajectory \
      --stage2_inner_steps 40 --stage2_inner_lr 3.0 --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
      --stage2_inner_grad_clip 1 --stage2_context_reg_weight 0.001 \
      --stage2_context_clamp_min 0 --stage2_context_clamp_max 1 \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed "$RUNTIME_SEED"
    touch "$OUT/.raw_complete"
  fi
  python scripts/evaluation/fixed_actions_multiseed.py index --output-dir "$OUT" --seed "$RUNTIME_SEED"
  if [[ ! -f "$OUT/.metrics_complete" ]]; then
    python scripts/evaluation/evaluate_event80_benchmark.py --config "$PROTOCOL/evaluation_config.yaml"
    touch "$OUT/.metrics_complete"
  fi
  python scripts/evaluation/fixed_actions_multiseed.py finish --output-dir "$OUT" --seed "$RUNTIME_SEED"
  python scripts/evaluation/report_tilt_fixed_actions_multistart.py --output-dir "$PARENT" --reference-dir "$REFERENCE"
done
python scripts/evaluation/report_tilt_fixed_actions_multistart.py --output-dir "$PARENT" --reference-dir "$REFERENCE"
