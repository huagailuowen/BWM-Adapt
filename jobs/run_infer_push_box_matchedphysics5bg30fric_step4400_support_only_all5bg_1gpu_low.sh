#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb5-e44-bg50z
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh

CONFIG=configs/train/train_push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_4gpu_3fric6action_initial5_add5_original1000_tailc200m200_alllr003_newlr009_model300_stage1_8700.yaml
META=data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl
SOURCE_PROTOCOL=outputs/infer_push_box_matchedphysics5bg30fric_misresume104188_step4400_id5_ood5_k1_oracle_informative_support25_60_transfer_grid_105611/protocol
TRAIN_ROOT=outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_resume4000_stage1_8700_104188
CKPT=$TRAIN_ROOT/step-4400.safetensors
TABLE=$TRAIN_ROOT/step-4400.context_table.json
OUT_DIR=outputs/infer_push_box_matchedphysics5bg30fric_step4400_support_only_10fric_5bg_50z_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/$USER/pb5_e44_bg50z_${SLURM_JOB_ID}
WAN_LOCAL=/tmp/$USER/TTT-Physics/models/Wan2.2-TI2V-5B
WAN_MARKER=$WAN_LOCAL/.bwm_stage_complete
CKPT_CACHE=/tmp/$USER/TTT-Physics/checkpoints/pb5_misresume104188_step4400.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-4400.context_table.json
PCA_BASIS=/afs/ir/users/c/y/cyzhou05/TTT-Physics/tmp/pushbox_multibackground_5bg_PCA/pca_info.json
TRAIN_PCA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/tmp/pushbox_multibackground_5bg_PCA/training_time.csv

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$(dirname "$WAN_LOCAL")" \
  "$(dirname "$CKPT_CACHE")" logs/slurm
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
source "$SOURCE_PROTOCOL/indices.env"

# Keep each original informative friction/action pair; vary only the background.
SAMPLES=$(python - "$SOURCE_PROTOCOL/support_query_manifest.json" "$META" "$OUT_DIR/support_plan.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
metadata = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip()]
lookup = {}
for index, row in enumerate(metadata):
    key = (int(row["context_group_id"]), int(row["action_id"]), int(row["environment_index"]))
    if key in lookup:
        raise RuntimeError(f"Duplicate friction/action/background row: {key}")
    lookup[key] = (index, row)

plan = []
for background in range(5):
    for record in source["environments"]:
        group = int(record["context_group_id"])
        action = int(record["selection"]["support_action_id"])
        original_index = int(record["support_indices"][0])
        index, row = lookup[(group, action, background)]
        original = metadata[original_index]
        if int(original["environment_index"]) != 0:
            raise RuntimeError(f"Expected original support on background 0: {original_index}")
        if (int(row["start_frame"]), int(row["end_frame"])) != (
            int(original["start_frame"]), int(original["end_frame"])
        ):
            raise RuntimeError(f"Unaligned support window: {index}")
        plan.append({
            "sample_index": index,
            "domain": record["domain"],
            "context_group_id": group,
            "physical_friction_mu": row["physical_friction_mu"],
            "action_id": action,
            "environment_index": background,
            "environment_id": row["environment_id"],
            "start_frame": row["start_frame"],
            "end_frame": row["end_frame"],
            "source_bg0_support_index": original_index,
        })

if len(plan) != 50 or len({row["sample_index"] for row in plan}) != 50:
    raise RuntimeError("Expected 50 distinct support chunks")
with Path(sys.argv[3]).open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(plan[0]))
    writer.writeheader()
    writer.writerows(plan)
print(",".join(str(row["sample_index"]) for row in plan))
PY
)

(
  flock 9
  if [[ ! -f "$WAN_MARKER" ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -a models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
    touch "$WAN_MARKER"
  fi
) 9>"${WAN_LOCAL}.lock"

(
  flock 9
  expected_size=$(stat -c '%s' "$CKPT")
  if [[ ! -s "$CKPT_CACHE" || $(stat -c '%s' "$CKPT_CACHE") != "$expected_size" ]]; then
    rm -f "$CKPT_CACHE"
    rsync -a "$CKPT" "$CKPT_CACHE"
  fi
) 9>"${CKPT_CACHE}.lock"
rsync -a "$TABLE" "$LOCAL_TABLE"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
source_inference=$SOURCE_PROTOCOL
checkpoint=$CKPT
context_table=$TABLE
metadata=$META
support_plan=$OUT_DIR/support_plan.csv
support_count=50
support_policy=same_original_informative_friction_and_action_in_each_of_five_backgrounds
window=65-105
query_inference=disabled
stage2_initial_context=mean_of_15_active_training_time_Z_entries
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
stage2_support_roi=main_camera_fixed_polygon_normalized_10x
pca_basis=$PCA_BASIS
EOF

python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$WAN_LOCAL" \
  --ckpt_path "$CKPT_CACHE" --stage2_ckpt_path "$CKPT_CACHE" \
  --dataset_metadata_path "$META" --support_metadata_path "$META" \
  --stage2_group_keys context_group_id --support_count 1 \
  --ttt_support_same_as_query --adapt_only \
  --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_support_gradient_accumulation --ttt_context_active_values "$ACTIVE_CONTEXT_IDS" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_pca.svg" \
  --sample_indices "$SAMPLES" --output_path "$OUT_DIR/predictions_unused" \
  --skip_existing --resume_context_trajectory \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260825

python - "$OUT_DIR" "$PCA_BASIS" "$TRAIN_PCA" <<'PY'
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
basis = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
plan = list(csv.DictReader((out / "support_plan.csv").open(encoding="utf-8", newline="")))
latest = {}
for line in (out / "context_trajectory.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    if int(row["inner_step"]) == 40:
        latest[int(row["sample_index"])] = row

columns = list(plan[0]) + ["inner_step", "pc1", "pc2"] + [f"latent_{i:02d}" for i in range(1, 33)]
projected = []
for item in plan:
    sample_index = int(item["sample_index"])
    if sample_index not in latest:
        raise RuntimeError(f"Missing final Z for support sample {sample_index}")
    z = [float(value) for value in latest[sample_index]["context_flat"]]
    if len(z) != 32:
        raise RuntimeError(f"Expected 32-D Z for sample {sample_index}")
    centered = [value - float(mean) for value, mean in zip(z, basis["mean32"])]
    row = dict(item)
    row.update({
        "inner_step": 40,
        "pc1": sum(value * float(axis) for value, axis in zip(centered, basis["pc1"])),
        "pc2": sum(value * float(axis) for value, axis in zip(centered, basis["pc2"])),
    })
    row.update({f"latent_{i:02d}": value for i, value in enumerate(z, start=1)})
    projected.append(row)

with (out / "test_time_all_5_backgrounds.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    writer.writerows(projected)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(11, 7), facecolor="white")
with Path(sys.argv[3]).open(encoding="utf-8", newline="") as handle:
    training = list(csv.DictReader(handle))
ax.scatter([float(r["pc1"]) for r in training], [float(r["pc2"]) for r in training],
           c="#697980", marker="o", s=42, label="training-time Z", alpha=0.8)
colors = ["#16658c", "#d48a28", "#168b78", "#bd5362", "#765db2"]
for background, color in enumerate(colors):
    selected = [r for r in projected if int(r["environment_index"]) == background]
    ax.scatter([r["pc1"] for r in selected], [r["pc2"] for r in selected],
               c=color, marker="^", s=92, edgecolors="black", linewidths=0.7,
               label=f"inference-time support bg{background}")
ax.set(xlabel="PC1", ylabel="PC2", title="Matched friction/action: 40-step Z after support on each background")
ax.legend(frameon=False, ncol=2)
ax.grid(alpha=0.16)
fig.tight_layout()
fig.savefig(out / "support_only_50z_pca_by_background.svg", facecolor="white")
plt.close(fig)
print(f"[complete] 50 adapted Z values, CSV and PCA: {out}", flush=True)
PY
