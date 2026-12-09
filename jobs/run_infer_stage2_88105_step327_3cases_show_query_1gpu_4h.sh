#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-inf-s2-x5-327
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

OUT_DIR=outputs/infer_stage2_88105_step327_3cases_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50.yaml \
  --stage2_ckpt_path outputs/push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50_2gpu_88105/step-327.safetensors \
  --support_metadata_path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --support_count 2 \
  --ttt_adapt_scope context \
  --sample_indices 0,400,1000 \
  --output_path "$OUT_DIR/query_raw" \
  --baseline_pred_dir outputs/infer_stage1_88050_4chunk_300cases_88093/raw \
  --comparison_output_path "$OUT_DIR/query_comparisons" \
  --render_support \
  --support_output_path "$OUT_DIR/show_raw" \
  --support_comparison_output_path "$OUT_DIR/show_comparisons" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

find "$OUT_DIR" -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") output=$OUT_DIR"
