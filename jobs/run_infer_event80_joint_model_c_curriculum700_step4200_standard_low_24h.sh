#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-joint700-s4200
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

CONFIG=configs/train/train_push_box_event80_joint_model_c_curriculum700_c32_active35_2gpu_24h.yaml
CKPT=outputs/method_benchmarks/pushbox_friction_event80/joint_model_latent_training_curriculum700/seed_20260708/checkpoints/step-4200.safetensors
TABLE=outputs/method_benchmarks/pushbox_friction_event80/joint_model_latent_training_curriculum700/seed_20260708/checkpoints/step-4200.context_table.json
ACTIVE_MANIFEST=configs/methods/event80/manifests/ours_88823_step7272_active35.yaml
PROTOCOL=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/protocol/support_query_manifest.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine

for required in "$CONFIG" "$CKPT" "$TABLE" "$ACTIVE_MANIFEST" "$PROTOCOL" "$META"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

BENCHMARK=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1
OUT=$BENCHMARK/methods/joint_model_latent_training_curriculum700/step_4200/seed_20260708
ANALYSIS=$OUT/analysis
STAGE1_RAW=$OUT/training_time/raw
STAGE2_SUPPORT_RAW=$OUT/inference_time/support_raw
STAGE2_RAW=$OUT/inference_time/query_raw
TRANSFER_PLAN=$OUT/inference_time/transfer_plan.json
TRAJECTORY=$OUT/inference_time/context_trajectory.jsonl
SUPPORT_COMPARE=$OUT/visualizations/support_gt_training_inference
TRAINING_GRIDS=$OUT/visualizations/training_time_grids_support_plus_queries
INFERENCE_GRIDS=$OUT/visualizations/inference_time_grids_support_plus_queries
mkdir -p "$ANALYSIS" "$STAGE1_RAW" "$STAGE2_SUPPORT_RAW" "$STAGE2_RAW" \
  "$SUPPORT_COMPARE" "$TRAINING_GRIDS" "$INFERENCE_GRIDS" logs/slurm

SHARED_CACHE=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED_CACHE/trained_ckpts/event80-joint700-step4300.safetensors
LOCAL_TABLE=$SHARED_CACHE/trained_ckpts/event80-joint700-step4300.context_table.json
LOCAL_ACTIVE_TABLE=$SHARED_CACHE/trained_ckpts/event80-joint700-step4300.active30.context_table.json
mkdir -p "$LOCAL_MODEL" "$SHARED_CACHE/trained_ckpts"

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" && ! -f "$LOCAL_MODEL/.bwm_stage_complete" ]]; then
    echo "[stage] populate shared Wan cache"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  else
    echo "[stage] reuse shared Wan cache"
  fi
) 9>"$SHARED_CACHE/Wan2.2-TI2V-5B.lock"

(
  flock 8
  if [[ ! -f "$LOCAL_CKPT.complete" ]]; then
    echo "[stage] cache step-4200 checkpoint"
    rm -f "$LOCAL_CKPT.partial"
    rsync -a --partial "$CKPT" "$LOCAL_CKPT.partial"
    mv "$LOCAL_CKPT.partial" "$LOCAL_CKPT"
    touch "$LOCAL_CKPT.complete"
  else
    echo "[stage] reuse cached step-4200 checkpoint"
  fi
  rsync -a "$TABLE" "$LOCAL_TABLE"
) 8>"$SHARED_CACHE/trained_ckpts/event80-joint700-step4300.lock"

# Build the active-only table and quantify the learned friction geometry. PCA
# is fitted only on the 35 environments seen by training; inactive random rows
# never affect the axes, plot bounds, or correlations.
.venv/bin/python - "$LOCAL_TABLE" "$META" "$ACTIVE_MANIFEST" "$LOCAL_ACTIVE_TABLE" "$ANALYSIS" <<'PY'
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

table_path, metadata_path, manifest_path, active_table_path, output_dir = map(Path, sys.argv[1:])
output_dir.mkdir(parents=True, exist_ok=True)
table = json.loads(table_path.read_text())
manifest = yaml.safe_load(manifest_path.read_text())
active_ids = [int(value) for value in manifest["selection"]["active_environment_ids"]]
# Step 4200 is the end of wave 6. The final five environments are first
# activated at step 4201 and must not enter this checkpoint's PCA or mean-Z.
last_wave_ids = {3, 39, 41, 71, 76}
active_ids = [value for value in active_ids if value not in last_wave_ids]
if len(active_ids) != 30:
    raise RuntimeError(f"Expected 30 active environments at step 4200, got {len(active_ids)}")
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]

mu_by_id = {}
for row in rows:
    mu_by_id.setdefault(int(row["mu_index"]), float(row["friction_mu"]))
active_mus = np.asarray([mu_by_id[index] for index in active_ids], dtype=np.float64)

records = table["records"]
record_mus = np.asarray([float(record["friction_mu"]) for record in records])
active_records = []
contexts = []
for mu in active_mus:
    index = int(np.argmin(np.abs(record_mus - mu)))
    if abs(float(record_mus[index]) - float(mu)) > 1e-5:
        raise KeyError(f"No context-table row for active friction {mu:g}")
    active_records.append(records[index])
    contexts.append(np.asarray(records[index]["context"], dtype=np.float64).reshape(-1))
contexts = np.stack(contexts)

active_table = dict(table)
active_table["records"] = active_records
active_table["num_groups"] = len(active_records)
active_table_path.write_text(json.dumps(active_table, indent=2) + "\n")
(output_dir / "active_friction_values.txt").write_text(
    ",".join(f"{value:.9g}" for value in active_mus) + "\n"
)

centered = contexts - contexts.mean(axis=0, keepdims=True)
_, singular, components = np.linalg.svd(centered, full_matrices=False)
scores = centered @ components[:2].T
variance = np.square(singular)
explained = variance / max(float(variance.sum()), 1e-12)

def correlation(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.std() == 0 or right.std() == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])

def ranks(values):
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(order), dtype=np.float64)
    result[order] = np.arange(len(order), dtype=np.float64)
    return result

if correlation(active_mus, scores[:, 0]) < 0:
    scores[:, 0] *= -1
    components[0] *= -1

design = np.column_stack([np.ones(len(scores)), scores])
coefficients, *_ = np.linalg.lstsq(design, active_mus, rcond=None)
predicted_mu = design @ coefficients
mu_ss = float(np.square(active_mus - active_mus.mean()).sum())
pc12_r2 = 1.0 - float(np.square(active_mus - predicted_mu).sum()) / max(mu_ss, 1e-12)

mu_differences = []
latent_distances = []
for left in range(len(active_mus)):
    for right in range(left + 1, len(active_mus)):
        mu_differences.append(abs(float(active_mus[left] - active_mus[right])))
        latent_distances.append(float(np.linalg.norm(contexts[left] - contexts[right])))

summary = {
    "checkpoint_step": 4200,
    "active_environment_count": len(active_ids),
    "latent_dimension": int(contexts.shape[1]),
    "pc1_explained_variance": float(explained[0]),
    "pc2_explained_variance": float(explained[1]),
    "pc1_pc2_cumulative_variance": float(explained[:2].sum()),
    "pearson_friction_pc1": correlation(active_mus, scores[:, 0]),
    "spearman_friction_pc1": correlation(ranks(active_mus), ranks(scores[:, 0])),
    "pearson_friction_pc2": correlation(active_mus, scores[:, 1]),
    "spearman_friction_pc2": correlation(ranks(active_mus), ranks(scores[:, 1])),
    "linear_r2_friction_from_pc1_pc2": pc12_r2,
    "pearson_pairwise_mu_gap_vs_latent_distance": correlation(mu_differences, latent_distances),
    "spearman_pairwise_mu_gap_vs_latent_distance": correlation(
        ranks(mu_differences), ranks(latent_distances)
    ),
}
(output_dir / "training_time_context_pca_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

with (output_dir / "training_time_context_pca.csv").open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["mu_index", "friction_mu", "pc1", "pc2"])
    for mu_index, mu, score in sorted(
        zip(active_ids, active_mus, scores), key=lambda item: item[1]
    ):
        writer.writerow([mu_index, float(mu), float(score[0]), float(score[1])])

ordered = np.argsort(active_mus)
xmin, xmax = float(scores[:, 0].min()), float(scores[:, 0].max())
ymin, ymax = float(scores[:, 1].min()), float(scores[:, 1].max())
xpad = max((xmax - xmin) * 0.1, 1e-3)
ypad = max((ymax - ymin) * 0.1, 1e-3)
xmin, xmax = xmin - xpad, xmax + xpad
ymin, ymax = ymin - ypad, ymax + ypad
left, top, width, height = 90.0, 100.0, 930.0, 590.0
sx = lambda value: left + (float(value) - xmin) / (xmax - xmin) * width
sy = lambda value: top + height - (float(value) - ymin) / (ymax - ymin) * height

def color(mu):
    ratio = (float(mu) - float(active_mus.min())) / max(
        float(active_mus.max() - active_mus.min()), 1e-12
    )
    low = np.asarray([37, 99, 235], dtype=np.float64)
    high = np.asarray([220, 38, 38], dtype=np.float64)
    rgb = np.rint(low * (1.0 - ratio) + high * ratio).astype(int)
    return "#" + "".join(f"{value:02x}" for value in rgb)

svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="790" viewBox="0 0 1160 790">',
    '<rect width="100%" height="100%" fill="#ffffff"/>',
    '<text x="90" y="43" font-family="DejaVu Sans,sans-serif" font-size="23" font-weight="700" fill="#111827">Joint Model + C, step 4200: active-30 training-time Z</text>',
    f'<text x="90" y="72" font-family="DejaVu Sans,sans-serif" font-size="13" fill="#4b5563">PCA uses active rows only | PC1 {explained[0]*100:.1f}% | PC2 {explained[1]*100:.1f}% | Spearman(mu, PC1) {summary["spearman_friction_pc1"]:.3f}</text>',
    f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#ffffff" stroke="#9ca3af"/>',
]
for index in range(6):
    x = left + width * index / 5
    y = top + height * index / 5
    svg.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+height}" stroke="#e5e7eb"/>')
    svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
path = " ".join(f"{sx(scores[index,0]):.2f},{sy(scores[index,1]):.2f}" for index in ordered)
svg.append(f'<polyline points="{path}" fill="none" stroke="#6b7280" stroke-width="1.3" stroke-dasharray="5 5" opacity="0.65"/>')
for index in ordered:
    x, y = sx(scores[index, 0]), sy(scores[index, 1])
    mu = float(active_mus[index])
    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color(mu)}" stroke="#111827" stroke-width="1.2"><title>mu_index={active_ids[index]} friction_mu={mu:.6g}</title></circle>')
    svg.append(f'<text x="{x+9:.2f}" y="{y-8:.2f}" font-family="DejaVu Sans,sans-serif" font-size="9" fill="#374151">{mu:.4g}</text>')
svg.extend([
    f'<text x="{left+width/2}" y="738" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-size="14" fill="#1f2937">PC1 ({explained[0]*100:.1f}% active variance)</text>',
    f'<text x="28" y="{top+height/2}" transform="rotate(-90 28 {top+height/2})" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-size="14" fill="#1f2937">PC2 ({explained[1]*100:.1f}% active variance)</text>',
    '<defs><linearGradient id="mu" x1="0" x2="1"><stop offset="0" stop-color="#2563eb"/><stop offset="1" stop-color="#dc2626"/></linearGradient></defs>',
    '<rect x="1040" y="180" width="18" height="320" fill="url(#mu)" transform="rotate(90 1049 340)" opacity="0"/>',
    '<rect x="1060" y="170" width="18" height="330" fill="url(#mu)"/>',
    '<text x="1088" y="183" font-family="DejaVu Sans,sans-serif" font-size="11" fill="#374151">high mu</text>',
    '<text x="1088" y="501" font-family="DejaVu Sans,sans-serif" font-size="11" fill="#374151">low mu</text>',
    '</svg>',
])
(output_dir / "training_time_context_pca.svg").write_text("\n".join(svg) + "\n")
print("[pca] " + json.dumps(summary, sort_keys=True), flush=True)
PY

mapfile -t PROTOCOL_VALUES < <(
  .venv/bin/python - "$PROTOCOL" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1]))
environments = data["environments"]
supports = [int(index) for env in environments for index in env["support_indices"]]
id_supports = [int(index) for env in environments if env["domain"] == "id" for index in env["support_indices"]]
ood_supports = [int(index) for env in environments if env["domain"] == "ood" for index in env["support_indices"]]
all_indices = [int(index) for env in environments for index in [*env["support_indices"], *env["query_indices"]]]
mapping = ";".join(
    f'{int(env["support_indices"][0])}:' + ",".join(str(int(index)) for index in env["query_indices"])
    for env in environments
)
print(",".join(map(str, supports)))
print(",".join(map(str, id_supports)))
print(",".join(map(str, ood_supports)))
print(",".join(map(str, all_indices)))
print(mapping)
PY
)
SUPPORTS=${PROTOCOL_VALUES[0]}
ID_SUPPORTS=${PROTOCOL_VALUES[1]}
OOD_SUPPORTS=${PROTOCOL_VALUES[2]}
ALL_INDICES=${PROTOCOL_VALUES[3]}
TARGET_MAP=${PROTOCOL_VALUES[4]}
ACTIVE_MUS=$(cat "$ANALYSIS/active_friction_values.txt")

.venv/bin/python - "$OUT/protocol.json" "$CKPT" "$TABLE" "$PROTOCOL" <<'PY'
import json
import sys
from pathlib import Path

output, checkpoint, table, manifest = sys.argv[1:]
Path(output).write_text(json.dumps({
    "method": "joint_model_latent_training_curriculum700",
    "training_job_id": 111217,
    "training_budget": "2 H200 GPUs for 24 hours",
    "configured_steps": 4900,
    "observed_final_step": 4319,
    "evaluated_checkpoint_step": 4200,
    "checkpoint": checkpoint,
    "context_table": table,
    "support_query_manifest": manifest,
    "active_environment_count": 30,
    "stage2_initial_context": "mean of active-30 training-time table",
    "stage2_support_size": 1,
    "stage2_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
    "stage2_context_dtype": "fp32",
    "query_policy": "adapt on one informative support, freeze Z, infer nine disjoint same-environment actions",
}, indent=2) + "\n")
PY
printf '%s\n' "$CKPT" > "$OUT/source_checkpoint.txt"

echo "[stage1] generate all 100 training-time predictions with table Z"
.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --sample_indices "$ALL_INDICES" \
  --output_path "$STAGE1_RAW" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708 \
  --skip_existing

echo "[stage2] adapt each informative support once and infer all disjoint queries"
.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$TRAJECTORY" \
  --sample_indices "$SUPPORTS" \
  --output_path "$STAGE2_SUPPORT_RAW" \
  --comparison_output_path "$OUT/inference_time/internal_support_comparisons" \
  --ttt_transfer_targets_by_source "$TARGET_MAP" \
  --ttt_transfer_output_path "$STAGE2_RAW" \
  --ttt_transfer_plan_output_path "$TRANSFER_PLAN" \
  --ttt_transfer_skip_existing \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708 \
  --skip_existing \
  --resume_context_trajectory

.venv/bin/python scripts/analyze_context_endpoints_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$TRAJECTORY" \
  --active-frictions "$ACTIVE_MUS" \
  --id-indices "$ID_SUPPORTS" \
  --ood-indices "$OOD_SUPPORTS" \
  --output-svg "$ANALYSIS/training_and_inference_context_pca.svg" \
  --output-csv "$ANALYSIS/inference_context_endpoints.csv" \
  --title "Joint Model + C, step 4200: training-time table and K=1 inference-time Z"

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$DATASET" \
  --pred "Training_time_Z=$STAGE1_RAW" \
  --pred "Inference_time_Z=$STAGE2_SUPPORT_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$SUPPORTS" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" \
  --dataset-root "$DATASET" \
  --transfer-plan "$TRANSFER_PLAN" \
  --prediction-root "$STAGE1_RAW" \
  --output-dir "$TRAINING_GRIDS" \
  --width 224 --height 224 --fps 20 --quality 6 --columns 5 \
  --support-size 1 --prediction-label "training-time query"

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" \
  --dataset-root "$DATASET" \
  --transfer-plan "$TRANSFER_PLAN" \
  --prediction-root "$STAGE2_RAW" \
  --output-dir "$INFERENCE_GRIDS" \
  --width 224 --height 224 --fps 20 --quality 6 --columns 5 \
  --support-size 1 --prediction-label "inference-time query"

find "$OUT" -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT/video_manifest.txt"
echo "[done] output=$OUT videos=$(wc -l < "$OUT/video_manifest.txt")"
