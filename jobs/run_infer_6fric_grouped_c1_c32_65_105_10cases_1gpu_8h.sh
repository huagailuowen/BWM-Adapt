#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=inf6f-gc-10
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

INDICES=0,25,50,75,100,125,150,175,200,250
META=data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight_65_105_c1latent/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29

C1_CONFIG=configs/train/train_push_box_6fric_65_105_grouped_c1_sharedinit_alternating4f4a_stage1_6k.yaml
C32_CONFIG=configs/train/train_push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k.yaml
C1_CKPT=outputs/push_box_6fric_65_105_grouped_c1_sharedinit_alternating4f4a_stage1_6k_2gpu_88729/step-3727.safetensors
C1_TABLE=outputs/push_box_6fric_65_105_grouped_c1_sharedinit_alternating4f4a_stage1_6k_2gpu_88729/step-4000.context_table.json
C32_CKPT=outputs/push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k_2gpu_88730/step-5000.safetensors
C32_TABLE=outputs/push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k_2gpu_88730/step-5000.context_table.json

OUT_DIR=outputs/infer_6fric_65_105_grouped_c1_c32_10cases_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_infer_6fric_gc_${SLURM_JOB_ID}
LOCAL_MODEL=${LOCAL_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/ckpts
mkdir -p "$OUT_DIR" "$LOCAL_MODEL" "$LOCAL_CKPT"

echo "[start] indices=${INDICES} output=${OUT_DIR} local_root=${LOCAL_ROOT}"
echo "[ckpt] c1_model=${C1_CKPT}"
echo "[ckpt] c1_table=${C1_TABLE}"
echo "[ckpt] c32_model=${C32_CKPT}"
echo "[ckpt] c32_table=${C32_TABLE}"
echo "[stage] copy model to ${LOCAL_MODEL}"
rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
echo "[stage] copy checkpoints/context tables"
rsync -a "$C1_CKPT" "$LOCAL_CKPT/c1_step3727.safetensors"
rsync -a "$C1_TABLE" "$LOCAL_CKPT/c1_step4000.context_table.json"
rsync -a "$C32_CKPT" "$LOCAL_CKPT/c32_step5000.safetensors"
rsync -a "$C32_TABLE" "$LOCAL_CKPT/c32_step5000.context_table.json"
du -sh "$LOCAL_ROOT" || true

.venv/bin/python scripts/infer.py \
  --config "$C1_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c1_step3727.safetensors" \
  --physical_context_table_path "$LOCAL_CKPT/c1_step4000.context_table.json" \
  --output_path "$OUT_DIR/c1_raw" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708

.venv/bin/python scripts/infer.py \
  --config "$C32_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c32_step5000.safetensors" \
  --physical_context_table_path "$LOCAL_CKPT/c32_step5000.context_table.json" \
  --output_path "$OUT_DIR/c32_raw" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "C1_grouped=$OUT_DIR/c1_raw" \
  --pred "C32_grouped=$OUT_DIR/c32_raw" \
  --output-dir "$OUT_DIR/gt_c1_c32_compare" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python - <<PY
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image, ImageDraw

out_dir = Path("${OUT_DIR}")
cmp_dir = out_dir / "gt_c1_c32_compare"
sheet_dir = out_dir / "sheets"
sheet_dir.mkdir(parents=True, exist_ok=True)
for mp4 in sorted(cmp_dir.glob("*.mp4")):
    reader = imageio.get_reader(str(mp4))
    frames = []
    try:
        n = reader.count_frames()
        for idx in [0, min(10, n - 1), min(20, n - 1), min(30, n - 1), min(40, n - 1)]:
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
    dst = sheet_dir / f"{mp4.stem}_sheet.jpg"
    sheet.save(dst, quality=92)
    print(f"[sheet] {dst}", flush=True)
PY

find "$OUT_DIR" -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
find "$OUT_DIR/sheets" -maxdepth 1 -name '*.jpg' -printf '%p\n' | sort > "$OUT_DIR/sheets.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") sheets=$(wc -l < "$OUT_DIR/sheets.txt") output=$OUT_DIR"
