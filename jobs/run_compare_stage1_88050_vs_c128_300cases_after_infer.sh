#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-cmp-3way-300
#SBATCH -p yejin
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --dependency=afterok:88101
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export PYTHONUNBUFFERED=1

INDICES=$(cat tmp/infer_stage1_88050_4chunk_300_indices.txt)
WITH_FRIC_DIR=outputs/infer_stage1_88050_4chunk_300cases_88093/raw
WITHOUT_FRIC_DIR=outputs/infer_stage1_c128_fixed_4chunk_300cases_88101/raw
OUT_DIR=outputs/infer_stage1_gt_wfric_wofric_4chunk_300cases_${SLURM_JOB_ID}
CMP_DIR="$OUT_DIR/comparisons"
mkdir -p "$CMP_DIR"

.venv/bin/python scripts/make_gt_wfric_wofric_comparison.py \
  --metadata-path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --dataset-base-path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29 \
  --with-fric-dir "$WITH_FRIC_DIR" \
  --without-fric-dir "$WITHOUT_FRIC_DIR" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$CMP_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR with_fric=$WITH_FRIC_DIR without_fric=$WITHOUT_FRIC_DIR"
