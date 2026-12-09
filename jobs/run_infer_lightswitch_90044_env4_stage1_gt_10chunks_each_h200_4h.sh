#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90044-s1x40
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

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_alternating_independent_windows_stage1_16300.yaml
CKPT=outputs/frozen_eval_checkpoints/90044/step-4195.safetensors
TABLE=outputs/frozen_eval_checkpoints/90044/step-4195.context_table.json
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
NEITHER=87,15,2,125,373,221,483,731,833,324
RED_ONLY=72,45,9,24,228,56,929,987,215,781
BLUE_ONLY=28,240,175,97,119,149,454,114,107,142
BOTH=65,203,38,83,170,266,260,135,201,1185
ALL=$NEITHER,$RED_ONLY,$BLUE_ONLY,$BOTH
OUT_DIR=outputs/infer_lightswitch_90044_step4195_env4_stage1_gt_10chunks_each_${SLURM_JOB_ID}
RAW=$OUT_DIR/stage1_raw
COMPARE=$OUT_DIR/gt_vs_stage1
LOCAL_ROOT=/tmp/$USER/lightswitch_90044_stage1x40_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context_table.json

mkdir -p "$RAW" "$COMPARE/neither" "$COMPARE/red_only" "$COMPARE/blue_only" "$COMPARE/both" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=90044
checkpoint=$CKPT
context_table=$TABLE
frame_stride=3
neither=$NEITHER
red_only=$RED_ONLY
blue_only=$BLUE_ONLY
both=$BOTH
selection=10 distinct episodes per environment; starts span raw frames 0,80,160,240,320,400,~434,~450,~465,~480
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

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --output_path "$RAW" \
  --sample_indices "$ALL" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260716

for spec in \
  "neither:$NEITHER" \
  "red_only:$RED_ONLY" \
  "blue_only:$BLUE_ONLY" \
  "both:$BOTH"; do
  label=${spec%%:*}
  indices=${spec#*:}
  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1=$RAW" \
    --output-dir "$COMPARE/$label" \
    --indices "$indices" \
    --width 224 \
    --height 224 \
    --fps 10 \
    --quality 6
done

for label in neither red_only blue_only both; do
  find "$COMPARE/$label" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/${label}_videos.txt"
  echo "[summary] environment=$label comparisons=$(wc -l < "$OUT_DIR/${label}_videos.txt")"
done
echo "[done] output=$OUT_DIR"
