#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-red-bc-eval
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_redonly_noz_actionbc_bs16_10k_1gpu.yaml
CKPT=outputs/frozen_eval_checkpoints/90046/step-74000.safetensors
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/red_only_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
SOURCES=0,36,80,115,159,197,240,276,320,356
OUT_DIR=outputs/infer_lightswitch_fixedclose_redonly_noz_bc_step74000_gt_10cases_${SLURM_JOB_ID}
RAW=$OUT_DIR/raw
COMPARE=$OUT_DIR/gt_vs_bc_noz
LOCAL_ROOT=/tmp/$USER/lightswitch_redonly_noz_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-74000.safetensors

mkdir -p "$RAW" "$COMPARE" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=90046
checkpoint=$CKPT
comparison=GT,BC_noZ
sample_indices=$SOURCES
frame_stride=3
source_fps=30
target_fps=10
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

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --frame_stride 3 \
  --output_path "$RAW" \
  --sample_indices "$SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260716

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "BC_noZ=$RAW" \
  --output-dir "$COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 10 \
  --quality 6

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR"
