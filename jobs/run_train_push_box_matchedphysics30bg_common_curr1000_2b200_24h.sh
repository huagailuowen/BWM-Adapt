#!/usr/bin/env bash
#SBATCH -J pb30a20-c1k-common
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --qos=yejin
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/methods/%x-%j.out
#SBATCH -e logs/methods/%x-%j.err

set -euo pipefail
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN

BASE_CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_ours_c32_roi10x_mainview_8env6action_common_curr1000_lr003_2b200_24h.yaml
METADATA=data/push_box_matchedphysics30bg_uniform20fric_10action_65_105_shared_20260903/train.jsonl
OUTPUT_ID=${RUN_OUTPUT_ID:-$SLURM_JOB_ID}
OUTPUT_DIR=outputs/pushbox_matchedphysics30bg_active20/ours_c32_roi10x_mainview_8env6action_common_curr1000_lr003_2b200/$OUTPUT_ID
TARGET_UPDATES=8700
mkdir -p "$OUTPUT_DIR" tmp/run_configs logs/methods
exec 7>"$OUTPUT_DIR/.training.lock"
flock -n 7 || { echo "training lock is already held: $OUTPUT_DIR" >&2; exit 1; }

if [[ ! -s "$OUTPUT_DIR/curriculum_group_order.json" ]]; then
  cat > "$OUTPUT_DIR/curriculum_group_order.json.tmp" <<'JSON'
{
  "num_groups": 20,
  "initial_groups": 5,
  "add_groups": 5,
  "total_groups": 20,
  "num_strata": 1,
  "sampling": "uniform20_four_range_spanning_waves",
  "group_order": [0, 4, 8, 12, 16, 1, 5, 9, 13, 17, 2, 6, 10, 14, 18, 3, 7, 11, 15, 19]
}
JSON
  mv "$OUTPUT_DIR/curriculum_group_order.json.tmp" "$OUTPUT_DIR/curriculum_group_order.json"
fi

IFS='|' read -r START_STEP RESUME_CKPT RESUME_TABLE SOURCE_KIND < <(
  "$ROOT/.venv/bin/python" - "$OUTPUT_DIR" <<'PY'
import re, sys
from pathlib import Path
output = Path(sys.argv[1])
pairs = []
for checkpoint in output.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", checkpoint.name)
    if not match:
        continue
    step = int(match.group(1))
    table = output / f"step-{step}.context_table.json"
    marker = output / f".step-{step}.safetensors.complete"
    if checkpoint.stat().st_size > 10_000_000_000 and table.is_file() and table.stat().st_size and marker.is_file():
        pairs.append((step, checkpoint, table))
if pairs:
    step, checkpoint, table = max(pairs)
    print(f"{step}|{checkpoint}|{table}|destination")
else:
    print("0|ckpt/BLM/step-12000.safetensors||blm")
PY
)
(( START_STEP < TARGET_UPDATES )) || exit 0

CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
BLM=$CACHE/BLM-step-12000.safetensors
mkdir -p "$CACHE"
(
  flock 9
  if [[ ! -s "$WAN/diffusion_pytorch_model-00003-of-00003.safetensors" || ! -s "$WAN/Wan2.2_VAE.pth" ]]; then
    mkdir -p "$WAN"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN/"
  fi
  if [[ ! -s "$BLM" ]]; then
    rsync -aL --partial ckpt/BLM/step-12000.safetensors "$BLM.partial"
    mv "$BLM.partial" "$BLM"
  fi
) 9>"$CACHE/staging.lock"

if [[ "$SOURCE_KIND" == destination ]]; then
  SOURCE=$(readlink -f "$RESUME_CKPT")
  LOCAL_CKPT=$CACHE/pb30a20-ours-o8x6r-$OUTPUT_ID-resume.safetensors
  rsync -aL --partial "$SOURCE" "$LOCAL_CKPT"
else
  LOCAL_CKPT=$BLM
fi
RUN_CONFIG=tmp/run_configs/pb30a20_ours_common_c1k_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}.yaml
sed \
  -e "s|models/Wan2.2-TI2V-5B|$WAN|" \
  -e "s|ckpt/BLM/step-12000.safetensors|$LOCAL_CKPT|" \
  -e "s|__JOB_ID__|$OUTPUT_ID|" \
  -e "s|^  grouped_context_resume_step:.*|  grouped_context_resume_step: $START_STEP|" \
  "$BASE_CONFIG" > "$RUN_CONFIG"
if [[ -n "$RESUME_TABLE" ]]; then
  sed -i "s|^  grouped_context_resume_context_table:.*|  grouped_context_resume_context_table: \"$(readlink -f "$RESUME_TABLE")\"|" "$RUN_CONFIG"
fi

PORT=$((20000 + SLURM_JOB_ID % 20000))
exec "$ROOT/.venv/bin/python" -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 2 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG"
