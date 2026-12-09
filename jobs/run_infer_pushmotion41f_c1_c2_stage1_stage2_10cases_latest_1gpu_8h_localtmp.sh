#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=p41-c1c2-latest-h200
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

INDICES=4,99,885,1766,2647,3528,4409,5285,6167,7929
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_pushmotion41f_10chunk_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
OUT_DIR=outputs/infer_pushmotion41f_c1_c2_stage1_stage2_latest_10cases_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_p41_c1c2_latest_infer_${SLURM_JOB_ID}
LOCAL_MODEL=${LOCAL_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/ckpts
mkdir -p "$OUT_DIR" "$LOCAL_MODEL" "$LOCAL_CKPT"

C1_STAGE1=outputs/push_box_event_tap_segmented80_pushmotion41f_10chunk_oracle_c1_stage1_40k_ga8_2gpu_88513/step-40000.safetensors
C2_STAGE1=outputs/push_box_event_tap_segmented80_pushmotion41f_10chunk_oracle_c2_mu_peakx_stage1_40k_ga8_2gpu_88514/step-40000.safetensors
C1_STAGE2=outputs/push_box_event_tap_segmented80_pushmotion41f_10chunk_c1_stage2_ttt_x5_warmup50_2gpu_88515/step-2490.safetensors
C2_STAGE2=outputs/push_box_event_tap_segmented80_pushmotion41f_10chunk_c2_mu_peakx_stage2_ttt_x5_warmup50_2gpu_88516/step-2500.safetensors

echo "[start] indices=${INDICES} output=${OUT_DIR} local_root=${LOCAL_ROOT}"
echo "[ckpt] c1_stage2=${C1_STAGE2}"
echo "[ckpt] c2_stage2=${C2_STAGE2}"
echo "[stage] copy model to ${LOCAL_MODEL}"
rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
echo "[stage] copy checkpoints"
rsync -a "$C1_STAGE1" "$LOCAL_CKPT/c1_stage1_step40000.safetensors"
rsync -a "$C1_STAGE2" "$LOCAL_CKPT/c1_stage2_step2490.safetensors"
rsync -a "$C2_STAGE1" "$LOCAL_CKPT/c2_stage1_step40000.safetensors"
rsync -a "$C2_STAGE2" "$LOCAL_CKPT/c2_stage2_step2500.safetensors"
echo "[stage] done"
du -sh "$LOCAL_ROOT" || true

.venv/bin/python scripts/infer.py \
  --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_oracle_c1_stage1_40k_ga8.yaml \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c1_stage1_step40000.safetensors" \
  --output_path "$OUT_DIR/c1_stage1_raw" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260707

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_c1_stage2_ttt_x5_warmup50.yaml \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c1_stage1_step40000.safetensors" \
  --stage2_ckpt_path "$LOCAL_CKPT/c1_stage2_step2490.safetensors" \
  --support_metadata_path "$META" \
  --support_count 2 \
  --ttt_adapt_scope context \
  --sample_indices "$INDICES" \
  --output_path "$OUT_DIR/c1_stage2_raw" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260707

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "C1_stage1_oracle=$OUT_DIR/c1_stage1_raw" \
  --pred "C1_stage2_TTT=$OUT_DIR/c1_stage2_raw" \
  --output-dir "$OUT_DIR/c1_gt_stage1_stage2" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/infer.py \
  --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_oracle_c2_mu_peakx_stage1_40k_ga8.yaml \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c2_stage1_step40000.safetensors" \
  --output_path "$OUT_DIR/c2_stage1_raw" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260707

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_c2_mu_peakx_stage2_ttt_x5_warmup50.yaml \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT/c2_stage1_step40000.safetensors" \
  --stage2_ckpt_path "$LOCAL_CKPT/c2_stage2_step2500.safetensors" \
  --support_metadata_path "$META" \
  --support_count 2 \
  --ttt_adapt_scope context \
  --sample_indices "$INDICES" \
  --output_path "$OUT_DIR/c2_stage2_raw" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260707

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "C2_stage1_oracle=$OUT_DIR/c2_stage1_raw" \
  --pred "C2_stage2_TTT=$OUT_DIR/c2_stage2_raw" \
  --output-dir "$OUT_DIR/c2_gt_stage1_stage2" \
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
sheet_dir = out_dir / "sheets"
sheet_dir.mkdir(parents=True, exist_ok=True)
for cmp_dir in [out_dir / "c1_gt_stage1_stage2", out_dir / "c2_gt_stage1_stage2"]:
    for mp4 in sorted(cmp_dir.glob("*.mp4")):
        reader = imageio.get_reader(str(mp4))
        frames = []
        try:
            n = reader.count_frames()
            for idx in [0, min(10, n-1), min(20, n-1), min(30, n-1), min(40, n-1)]:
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
        dst = sheet_dir / f"{cmp_dir.name}_{mp4.stem}_sheet.jpg"
        sheet.save(dst, quality=92)
        print(f"[sheet] {dst}", flush=True)
PY

find "$OUT_DIR" -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
find "$OUT_DIR/sheets" -maxdepth 1 -name '*.jpg' -printf '%p\n' | sort > "$OUT_DIR/sheets.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") sheets=$(wc -l < "$OUT_DIR/sheets.txt") output=$OUT_DIR"
