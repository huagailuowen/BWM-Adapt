#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-inf-ttte2e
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

BASE_CONFIG=configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu.yaml
RUN_CONFIG=tmp/run_configs/infer_ttte2e_87832_step500_${SLURM_JOB_ID}.yaml
OUT_DIR=outputs/infer_ttte2e_87832_step500_compare_3cases_${SLURM_JOB_ID}
TTTE2E_RAW="$OUT_DIR/ttte2e_raw"
CMP_DIR="$OUT_DIR/comparisons"
mkdir -p tmp/run_configs "$TTTE2E_RAW" "$CMP_DIR"

.venv/bin/python - <<PY
from pathlib import Path
path = Path("${RUN_CONFIG}")
text = Path("${BASE_CONFIG}").read_text()
replacements = {
    'stage2_tasks_per_epoch: 40000': 'stage2_tasks_per_epoch: 1000',
    'stage2_show_eval_weight: 0.1': 'stage2_show_eval_weight: 0.2',
    'stage2_inner_steps: 10': 'stage2_inner_steps: 20',
    'ttte2e_inner_lr: 0.02': 'ttte2e_inner_lr: 0.60\\n  ttte2e_inner_lr_schedule: "5@0.60,5@0.30,5@0.10,5@0.03"',
    'ttte2e_outer_dit_layers: "last_half"': 'ttte2e_outer_dit_layers: "last_half"\\n  ttte2e_outer_objective: "hybrid_loss_relative_improve"\\n  ttte2e_relative_improve_weight: 5.0',
    'ckpt_path: "STAGE1_ADAPTER_WARMUP_FINAL_CKPT_PLACEHOLDER"': 'ckpt_path: "outputs/push_box_6fric_hidden_straight_stage1_adapter_warmup_all_layers_gate007_4000_87779/step-4000.safetensors"',
    'output_path: "./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu_PENDING_JOB"': 'output_path: "${TTTE2E_RAW}"',
}
for src, dst in replacements.items():
    if src not in text:
        raise RuntimeError(f"missing replacement anchor: {src}")
    text = text.replace(src, dst)
path.write_text(text)
print(f"[run_config] {path}", flush=True)
PY

.venv/bin/python scripts/infer_stage2_ttte2e.py \
  --config "$RUN_CONFIG" \
  --stage2_ckpt_path outputs/push_box_6fric_stage2_warmup_lasthalf_sched06_03_01_003_hybrid_q1_s02_imp5_500step_2gpu_87832/step-500.safetensors \
  --support_metadata_path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --support_count 2 \
  --sample_indices 0,400,1000 \
  --output_path "$TTTE2E_RAW" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --dataset-base-path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29 \
  --pred "oracleC_stage1=outputs/infer_stage1_88050_4chunk_300cases_88093/raw" \
  --pred "x5_latentC_TTT=outputs/infer_stage2_88105_step327_3cases_88158/query_raw" \
  --pred "fixedC128_stage1=outputs/compare_stage1_stage2_c128_3cases_88160/c128_raw" \
  --pred "TTTe2e_87832=$TTTE2E_RAW" \
  --output-dir "$CMP_DIR" \
  --indices 0,400,1000 \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$OUT_DIR" -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") output=$OUT_DIR"
