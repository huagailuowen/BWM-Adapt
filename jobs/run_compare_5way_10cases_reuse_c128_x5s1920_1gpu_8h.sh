#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-5way10-s1920
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

INDICES=0,80,200,400,480,600,680,800,1000,1080
OUT_DIR=outputs/compare_5way_10cases_x5s1920_${SLURM_JOB_ID}
C128_RAW=outputs/compare_5way_10cases_88294/fixed_c128_raw
X5_RAW="$OUT_DIR/x5_latentc_ttt_raw"
TTTE2E_RAW="$OUT_DIR/ttte2e_87832_raw"
CMP_DIR="$OUT_DIR/comparisons"
SHEET_DIR="$OUT_DIR/sheets"
mkdir -p "$X5_RAW" "$TTTE2E_RAW" "$CMP_DIR" "$SHEET_DIR" tmp/run_configs

X5_CKPT=outputs/push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50_2gpu_88105/step-1920.safetensors
if [ ! -f "$X5_CKPT" ]; then
  echo "Missing x5 checkpoint: $X5_CKPT" >&2
  exit 2
fi
for IDX in 0 80 200 400 480 600 680 800 1000 1080; do
  if ! find "$C128_RAW" -maxdepth 1 -name "sample$(printf '%04d' "$IDX")_*.mp4" | grep -q .; then
    echo "Missing reused c128 raw for index $IDX under $C128_RAW" >&2
    exit 3
  fi
done

echo "[start] indices=${INDICES} output=${OUT_DIR} x5_ckpt=${X5_CKPT} c128_reused=${C128_RAW}"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50.yaml \
  --stage2_ckpt_path "$X5_CKPT" \
  --support_metadata_path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --support_count 2 \
  --ttt_adapt_scope context \
  --sample_indices "$INDICES" \
  --output_path "$X5_RAW" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

TTTE2E_CONFIG=tmp/run_configs/infer_ttte2e_87832_step500_10cases_reusec128_${SLURM_JOB_ID}.yaml
.venv/bin/python - <<PY
from pathlib import Path
base = Path("configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu.yaml")
path = Path("${TTTE2E_CONFIG}")
text = base.read_text()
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
print(f"[ttte2e_config] {path}", flush=True)
PY

.venv/bin/python scripts/infer_stage2_ttte2e.py \
  --config "$TTTE2E_CONFIG" \
  --stage2_ckpt_path outputs/push_box_6fric_stage2_warmup_lasthalf_sched06_03_01_003_hybrid_q1_s02_imp5_500step_2gpu_87832/step-500.safetensors \
  --support_metadata_path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --support_count 2 \
  --sample_indices "$INDICES" \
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
  --pred "x5_latentC_TTT=$X5_RAW" \
  --pred "fixedC128_stage1=$C128_RAW" \
  --pred "TTTe2e_87832=$TTTE2E_RAW" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python - <<PY
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image, ImageDraw

cmp_dir = Path("${CMP_DIR}")
sheet_dir = Path("${SHEET_DIR}")
sheet_dir.mkdir(parents=True, exist_ok=True)
frame_ids = [0, 20, 40, 60, 80]
for mp4 in sorted(cmp_dir.glob("*.mp4")):
    reader = imageio.get_reader(str(mp4))
    frames = []
    try:
        for idx in frame_ids:
            frame = reader.get_data(idx)[:, :, :3]
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 90, 24), fill=(0, 0, 0))
            draw.text((5, 6), f"f={idx}", fill=(255, 255, 255))
            frames.append(image)
    finally:
        reader.close()
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * len(frames), h), (255, 255, 255))
    for pos, image in enumerate(frames):
        sheet.paste(image, (pos * w, 0))
    out = sheet_dir / (mp4.stem + "_sheet.jpg")
    sheet.save(out, quality=92)
    print(f"[sheet] {out}", flush=True)
PY

find "$OUT_DIR" -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
find "$SHEET_DIR" -maxdepth 1 -name '*.jpg' -printf '%p\n' | sort > "$OUT_DIR/sheets.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") sheets=$(wc -l < "$OUT_DIR/sheets.txt") output=$OUT_DIR"
