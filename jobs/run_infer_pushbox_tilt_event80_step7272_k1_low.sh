#!/usr/bin/env bash
#SBATCH --job-name=tilt-fric80-k1
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
OUT_DIR=${1:?Usage: sbatch this-script OUTPUT_DIR}
if [[ -f "$OUT_DIR/.complete" ]]; then exit 0; fi
PROTOCOL=$OUT_DIR/protocol
CONFIG=$PROTOCOL/inference_config.yaml
META=$PROTOCOL/evaluation_metadata.jsonl
TABLE=$PROTOCOL/active35.context_table.json
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_tilt/libero_push_box_gravity_equivalent_15env_10action_noleak_lerobot_2026-11-06_hai-machine
SOURCE_CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
CACHE=/tmp/$USER/bwm_shared
WAN_LOCAL=$CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$CACHE/event80_checkpoints/ours_step7272.safetensors
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$CACHE/event80_checkpoints" "$OUT_DIR/raw/initial_z" "$OUT_DIR/raw/stage2_support" "$OUT_DIR/transfer/raw"
source "$PROTOCOL/indices.env"
nvidia-smi -L
df -h /tmp
(
  flock 9
  complete=true
  for file in diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    if [[ ! -s "$WAN_LOCAL/$file" ]]; then complete=false; fi
  done
  if [[ "$complete" != true ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
  fi
) 9>"$CACHE/staging.lock"
(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]] || [[ $(stat -c %s "$LOCAL_CKPT") != $(stat -Lc %s "$SOURCE_CKPT") ]]; then
    rsync -aL --partial "$SOURCE_CKPT" "${LOCAL_CKPT}.partial"
    mv "${LOCAL_CKPT}.partial" "$LOCAL_CKPT"
  fi
) 8>"${LOCAL_CKPT}.lock"
python - "$OUT_DIR" "$SLURM_JOB_ID" <<'PY'
from pathlib import Path
import json
import sys
import cv2
root=Path(sys.argv[1])
(root/'slurm_job_id.txt').write_text(sys.argv[2]+'\n')
# Only invalidate interrupted baseline videos belonging to this output.
for path in (root/'raw/initial_z').glob('sample*.mp4'):
    reader=cv2.VideoCapture(str(path))
    valid=reader.isOpened() and int(reader.get(cv2.CAP_PROP_FRAME_COUNT))==41
    if valid:
        reader.set(cv2.CAP_PROP_POS_FRAMES,40)
        valid=bool(reader.read()[0])
    reader.release()
    if not valid:
        path.unlink()
PY
TTT_COMMAND=(python scripts/infer_stage2_ttt.py --config "$CONFIG" --model_paths "$WAN_LOCAL" \
  --ckpt_path "$LOCAL_CKPT" --stage2_ckpt_path "$LOCAL_CKPT" \
  --dataset_metadata_path "$META" --support_metadata_path "$META" \
  --stage2_group_keys context_group_id --ttt_support_same_as_query \
  --ttt_adapt_scope context --ttt_context_fp32 --ttt_support_gradient_accumulation \
  --ttt_initial_context_table_path "$TABLE" --ttt_context_table_path "$TABLE" \
  --ttt_context_active_values "$ACTIVE_FRICTIONS" \
  --sample_indices "$SUPPORTS" --output_path "$OUT_DIR/raw/stage2_support" \
  --comparison_output_path "$OUT_DIR/support_comparisons" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_internal.svg" \
  --ttt_transfer_targets_by_source "$TRANSFER_MAP" \
  --ttt_transfer_output_path "$OUT_DIR/transfer/raw" \
  --ttt_transfer_plan_output_path "$OUT_DIR/transfer/transfer_plan.json" \
  --ttt_transfer_skip_existing --skip_existing --resume_context_trajectory \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0 --stage2_context_clamp_max 1 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708)

"${TTT_COMMAND[@]}" --dry_run

python scripts/infer.py --config "$CONFIG" --model_paths "$WAN_LOCAL" --ckpt_path "$LOCAL_CKPT" \
  --sample_indices "$ALL_INDICES" --physical_context_override "$INITIAL_Z" \
  --output_path "$OUT_DIR/raw/initial_z" --skip_existing \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708

"${TTT_COMMAND[@]}"

python scripts/evaluation/prepare_pushbox_tilt_transfer.py finish \
  --dataset-root "$DATASET" --output-dir "$OUT_DIR"
