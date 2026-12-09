#!/usr/bin/env bash
#SBATCH --job-name=fixed-tilt20-7300
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
OUT=${1:?OUTPUT_DIR required}
MODE=${2:?standard or support_quality required}
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_tilt_fixed_actions_20env_200eps_main120_mjpeg_lerobot_2026-11-08_hai-machine
SOURCE=${3:?permanent step7300 checkpoint required}
TABLE=${4:?matching permanent Z table required}
SEED=${5:-20260708}
if [[ -f "$OUT/.evaluation_complete" ]]; then exit 0; fi
python scripts/evaluation/event80_fixed_actions_tilt_7300.py prepare --output-dir "$OUT" --mode "$MODE" --dataset-root "$DATASET" \
  --checkpoint "$SOURCE" --table "$TABLE" --seed "$SEED" --workers 4
PROTOCOL=$OUT/protocol
if [[ ! -f "$OUT/.raw_complete" ]]; then
  CACHE=/tmp/$USER/bwm_shared
  WAN=$CACHE/Wan2.2-TI2V-5B
  FILES=(diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth)
  for candidate in "$WAN" /tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B; do
    complete=true
    for file in "${FILES[@]}"; do if [[ ! -s "$candidate/$file" ]]; then complete=false; fi; done
    if [[ "$complete" == true ]]; then WAN=$candidate; break; fi
  done
  CHECKPOINT=$CACHE/event80_checkpoints/fixed_actions_main120_161154_step7300.safetensors
  mkdir -p "$CACHE" "$WAN" "$(dirname "$CHECKPOINT")" "$OUT/raw/initial_z"
  nvidia-smi -L
  df -h /tmp
  (
    flock 9
    for file in "${FILES[@]}"; do
      if [[ ! -s "$WAN/$file" ]]; then
        printf '[stage] %s\n' "$file"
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
  source "$PROTOCOL/indices.env"
  printf '%s\n' "$SLURM_JOB_ID" > "$OUT/slurm_job_id.txt"
  python scripts/evaluation/infer_fixed_actions_entry.py stage1 --config "$PROTOCOL/inference_config.yaml" \
    --model_paths "$WAN" --ckpt_path "$CHECKPOINT" --sample_indices "$ALL_INDICES" \
    --physical_context_override "$INITIAL_Z" --output_path "$OUT/raw/initial_z" --skip_existing \
    --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed "$SEED"
  for ARM in $ARMS; do
    SUPPORT_KEY=${ARM^^}_SUPPORTS
    TRANSFER_KEY=${ARM^^}_TRANSFER_MAP
    ARM_OUT=$OUT/arms/$ARM
    mkdir -p "$ARM_OUT/raw/support" "$ARM_OUT/transfer/raw"
    python scripts/evaluation/infer_fixed_actions_entry.py stage2 --config "$PROTOCOL/inference_config.yaml" \
      --model_paths "$WAN" --ckpt_path "$CHECKPOINT" --stage2_ckpt_path "$CHECKPOINT" \
      --dataset_metadata_path "$PROTOCOL/evaluation_metadata.jsonl" \
      --support_metadata_path "$PROTOCOL/evaluation_metadata.jsonl" --stage2_group_keys mu_index \
      --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 --ttt_support_gradient_accumulation \
      --ttt_initial_context_table_path "$PROTOCOL/active35.context_table.json" \
      --ttt_context_table_path "$PROTOCOL/active35.context_table.json" --ttt_context_active_values "$ACTIVE_FRICTIONS" \
      --sample_indices "${!SUPPORT_KEY}" --output_path "$ARM_OUT/raw/support" \
      --comparison_output_path "$ARM_OUT/support_comparisons" \
      --ttt_context_trajectory_path "$ARM_OUT/context_trajectory.jsonl" \
      --ttt_transfer_targets_by_source "${!TRANSFER_KEY}" --ttt_transfer_output_path "$ARM_OUT/transfer/raw" \
      --ttt_transfer_plan_output_path "$ARM_OUT/transfer/transfer_plan.json" \
      --ttt_transfer_skip_existing --skip_existing --resume_context_trajectory \
      --stage2_inner_steps 40 --stage2_inner_lr 3.0 --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
      --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
      --stage2_context_clamp_min 0 --stage2_context_clamp_max 1 \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed "$SEED"
  done
  touch "$OUT/.raw_complete"
fi
python scripts/evaluation/event80_fixed_actions_tilt_7300.py index --output-dir "$OUT" --mode "$MODE" --dataset-root "$DATASET" \
  --checkpoint "$SOURCE" --table "$TABLE" --seed "$SEED"
if [[ ! -f "$OUT/.metrics_complete" ]]; then
  python scripts/evaluation/evaluate_event80_benchmark.py --config "$PROTOCOL/evaluation_config.yaml"
  touch "$OUT/.metrics_complete"
fi
python scripts/evaluation/event80_fixed_actions_tilt_7300.py finish --output-dir "$OUT" --mode "$MODE" --dataset-root "$DATASET" \
  --checkpoint "$SOURCE" --table "$TABLE" --seed "$SEED"
