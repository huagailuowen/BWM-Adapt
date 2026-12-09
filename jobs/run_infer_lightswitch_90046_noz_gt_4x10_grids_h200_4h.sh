#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90046-grid40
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

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_redonly_noz_actionbc_bs16_10k_1gpu.yaml
CKPT=outputs/frozen_eval_checkpoints/90046/step-74000.safetensors
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/red_only_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
GRID1=28,15,23,10,54,48,239,275,93,187
GRID2=65,109,59,97,126,106,210,151,340,231
GRID3=73,255,131,177,156,142,289,173,217,354
GRID4=189,299,220,308,251,295,347,333,267,318
ALL=$GRID1,$GRID2,$GRID3,$GRID4
ROOT_OUT=outputs/infer_lightswitch_fixedclose_redonly_noz_bc_step74000_gt_10cases_90185
OUT_DIR=$ROOT_OUT/expanded_4x10
RAW=$OUT_DIR/raw
GRID_DIR=$OUT_DIR/grids
LOCAL_ROOT=/tmp/$USER/lightswitch_90046_grid40_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-74000.safetensors

mkdir -p "$RAW" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=90046
checkpoint=$CKPT
comparison=GT,BC_noZ
frame_stride=3
grid1=$GRID1
grid2=$GRID2
grid3=$GRID3
grid4=$GRID4
selection=40 previously untested episodes; each grid spans early/middle/late raw-frame windows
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
  --sample_indices "$ALL" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260716

for spec in \
  "set01:$GRID1" \
  "set02:$GRID2" \
  "set03:$GRID3" \
  "set04:$GRID4"; do
  label=${spec%%:*}
  indices=${spec#*:}
  .venv/bin/python scripts/make_gt_pred_10case_grid.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --prediction-dir "$RAW" \
    --indices "$indices" \
    --environment-label "red_only_$label" \
    --prediction-label "BC_noZ" \
    --output-path "$GRID_DIR/red_only_${label}_10chunks_gt_bc_noz_grid.mp4" \
    --width 224 \
    --height 224 \
    --fps 10 \
    --quality 6
done

find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] raw=40 grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
