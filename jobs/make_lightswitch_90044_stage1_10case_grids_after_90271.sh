#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90044-grid40
#SBATCH -p yejin
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
OUT_DIR=outputs/infer_lightswitch_90044_step4195_env4_stage1_gt_10chunks_each_90271
RAW=$OUT_DIR/stage1_raw
GRID_DIR=$OUT_DIR/grids

mkdir -p "$GRID_DIR" logs/slurm
for spec in \
  "neither:87,15,2,125,373,221,483,731,833,324" \
  "red_only:72,45,9,24,228,56,929,987,215,781" \
  "blue_only:28,240,175,97,119,149,454,114,107,142" \
  "both:65,203,38,83,170,266,260,135,201,1185"; do
  label=${spec%%:*}
  indices=${spec#*:}
  .venv/bin/python scripts/make_gt_pred_10case_grid.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --prediction-dir "$RAW" \
    --indices "$indices" \
    --environment-label "$label" \
    --output-path "$GRID_DIR/${label}_10chunks_gt_stage1_grid.mp4" \
    --width 224 \
    --height 224 \
    --fps 10 \
    --quality 6
done

find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$GRID_DIR"
