#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-ours7272-pca
#SBATCH -p yejin-lo
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"

TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
MANIFEST=configs/methods/event80/manifests/ours_88823_step7272_active35.yaml
OUT=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/methods/ours/step_7272/seed_20260708/analysis
mkdir -p "$OUT" logs/slurm

.venv/bin/python - "$TABLE" "$META" "$MANIFEST" "$OUT/training_time_active35_pca_summary.json" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
import yaml

table_path, metadata_path, manifest_path, output_path = map(Path, sys.argv[1:])
table = json.loads(table_path.read_text())
metadata = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
manifest = yaml.safe_load(manifest_path.read_text())
active_ids = [int(value) for value in manifest["selection"]["active_environment_ids"]]

mu_by_id = {}
for row in metadata:
    mu_by_id.setdefault(int(row["mu_index"]), float(row["friction_mu"]))
mus = np.asarray([mu_by_id[index] for index in active_ids], dtype=np.float64)
record_mus = np.asarray([float(record["friction_mu"]) for record in table["records"]])
contexts = []
for mu in mus:
    index = int(np.argmin(np.abs(record_mus - mu)))
    if abs(float(record_mus[index]) - float(mu)) > 1e-5:
        raise KeyError(f"Missing context row for mu={mu:g}")
    contexts.append(np.asarray(table["records"][index]["context"], dtype=np.float64).reshape(-1))
contexts = np.stack(contexts)

def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return result

def corr(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return float(np.corrcoef(left, right)[0, 1])

centered = contexts - contexts.mean(axis=0, keepdims=True)
_, singular, components = np.linalg.svd(centered, full_matrices=False)
scores = centered @ components[:2].T
variance = np.square(singular)
explained = variance / max(float(variance.sum()), 1e-12)
if corr(mus, scores[:, 0]) < 0:
    scores[:, 0] *= -1

design = np.column_stack([np.ones(len(scores)), scores])
coefficients, *_ = np.linalg.lstsq(design, mus, rcond=None)
predicted = design @ coefficients
total = float(np.square(mus - mus.mean()).sum())
mu_gaps = []
latent_distances = []
for left in range(len(mus)):
    for right in range(left + 1, len(mus)):
        mu_gaps.append(abs(float(mus[left] - mus[right])))
        latent_distances.append(float(np.linalg.norm(contexts[left] - contexts[right])))

summary = {
    "checkpoint_step": 7272,
    "active_environment_count": len(active_ids),
    "latent_dimension": int(contexts.shape[1]),
    "pc1_explained_variance": float(explained[0]),
    "pc2_explained_variance": float(explained[1]),
    "pc1_pc2_cumulative_variance": float(explained[:2].sum()),
    "pearson_friction_pc1": corr(mus, scores[:, 0]),
    "spearman_friction_pc1": corr(average_ranks(mus), average_ranks(scores[:, 0])),
    "pearson_friction_pc2": corr(mus, scores[:, 1]),
    "spearman_friction_pc2": corr(average_ranks(mus), average_ranks(scores[:, 1])),
    "linear_r2_friction_from_pc1_pc2": 1.0 - float(np.square(mus - predicted).sum()) / max(total, 1e-12),
    "pearson_pairwise_mu_gap_vs_latent_distance": corr(mu_gaps, latent_distances),
    "spearman_pairwise_mu_gap_vs_latent_distance": corr(
        average_ranks(mu_gaps), average_ranks(latent_distances)
    ),
    "context_clamp_fraction_le_1e-6_or_ge_1_minus_1e-6": float(
        np.mean((contexts <= 1e-6) | (contexts >= 1.0 - 1e-6))
    ),
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True), flush=True)
PY
