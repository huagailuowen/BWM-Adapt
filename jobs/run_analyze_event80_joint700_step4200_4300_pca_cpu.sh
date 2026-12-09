#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-joint-pca
#SBATCH -p yejin-lo
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"

BASE=outputs/method_benchmarks/pushbox_friction_event80/joint_model_latent_training_curriculum700/seed_20260708/checkpoints
TABLE4200=$BASE/step-4200.context_table.json
TABLE4300=$BASE/step-4300.context_table.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
MANIFEST=configs/methods/event80/manifests/ours_88823_step7272_active35.yaml
OUT=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/methods/joint_model_latent_training_curriculum700/step_4300/seed_20260708/analysis/checkpoint_comparison
mkdir -p "$OUT" logs/slurm

for required in "$TABLE4200" "$TABLE4300" "$META" "$MANIFEST"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

.venv/bin/python - "$TABLE4200" "$TABLE4300" "$META" "$MANIFEST" "$OUT" <<'PY'
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

table4200_path, table4300_path, metadata_path, manifest_path, output_dir = map(Path, sys.argv[1:])
output_dir.mkdir(parents=True, exist_ok=True)

metadata = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
mu_by_id = {}
for row in metadata:
    mu_by_id.setdefault(int(row["mu_index"]), float(row["friction_mu"]))

manifest = yaml.safe_load(manifest_path.read_text())
active35 = [int(value) for value in manifest["selection"]["active_environment_ids"]]
# The seventh wave starts at step 4201. These are its five newly activated
# friction values, in the order emitted by the training log.
last_wave_mus = np.asarray([0.155556, 0.0068, 0.183333, 0.0725, 0.0775])
last_wave_ids = {
    min(active35, key=lambda index: abs(mu_by_id[index] - target_mu))
    for target_mu in last_wave_mus
}
active30 = [index for index in active35 if index not in last_wave_ids]
if len(active30) != 30 or len(last_wave_ids) != 5:
    raise RuntimeError(f"Expected active30/new5 split, got {len(active30)}/{len(last_wave_ids)}")

def load_contexts(path, active_ids):
    table = json.loads(path.read_text())
    records = table["records"]
    record_mus = np.asarray([float(record["friction_mu"]) for record in records])
    vectors = []
    for environment_id in active_ids:
        mu = mu_by_id[environment_id]
        record_index = int(np.argmin(np.abs(record_mus - mu)))
        if abs(float(record_mus[record_index]) - mu) > 1e-5:
            raise KeyError(f"No table row for env={environment_id} mu={mu:g}")
        vectors.append(np.asarray(records[record_index]["context"], dtype=np.float64).reshape(-1))
    return np.stack(vectors)

def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks

def corr(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.std() == 0 or right.std() == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])

def spearman(left, right):
    return corr(average_ranks(left), average_ranks(right))

def friction_color(mu, mu_min, mu_max):
    ratio = (float(mu) - mu_min) / max(mu_max - mu_min, 1e-12)
    low = np.asarray([37, 99, 235], dtype=np.float64)
    high = np.asarray([220, 38, 38], dtype=np.float64)
    rgb = np.rint(low * (1.0 - ratio) + high * ratio).astype(int)
    return "#" + "".join(f"{value:02x}" for value in rgb)

def analyze(path, active_ids, checkpoint_step, slug):
    mus = np.asarray([mu_by_id[index] for index in active_ids], dtype=np.float64)
    contexts = load_contexts(path, active_ids)
    centered = contexts - contexts.mean(axis=0, keepdims=True)
    _, singular, components = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ components[:2].T
    variance = np.square(singular)
    explained = variance / max(float(variance.sum()), 1e-12)
    if corr(mus, scores[:, 0]) < 0:
        scores[:, 0] *= -1
        components[0] *= -1

    design = np.column_stack([np.ones(len(scores)), scores])
    coefficients, *_ = np.linalg.lstsq(design, mus, rcond=None)
    predicted = design @ coefficients
    total = float(np.square(mus - mus.mean()).sum())

    mu_gaps = []
    latent_distances = []
    nearest_mu_gaps = []
    distances = np.linalg.norm(contexts[:, None, :] - contexts[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    for left in range(len(mus)):
        nearest = int(np.argmin(distances[left]))
        nearest_mu_gaps.append(abs(float(mus[left] - mus[nearest])))
        for right in range(left + 1, len(mus)):
            mu_gaps.append(abs(float(mus[left] - mus[right])))
            latent_distances.append(float(distances[left, right]))

    summary = {
        "checkpoint_step": checkpoint_step,
        "active_environment_count": len(active_ids),
        "active_environment_ids": active_ids,
        "latent_dimension": int(contexts.shape[1]),
        "pc1_explained_variance": float(explained[0]),
        "pc2_explained_variance": float(explained[1]),
        "pc1_pc2_cumulative_variance": float(explained[:2].sum()),
        "pearson_friction_pc1": corr(mus, scores[:, 0]),
        "spearman_friction_pc1": spearman(mus, scores[:, 0]),
        "pearson_friction_pc2": corr(mus, scores[:, 1]),
        "spearman_friction_pc2": spearman(mus, scores[:, 1]),
        "linear_r2_friction_from_pc1_pc2": 1.0 - float(np.square(mus - predicted).sum()) / max(total, 1e-12),
        "pearson_pairwise_mu_gap_vs_latent_distance": corr(mu_gaps, latent_distances),
        "spearman_pairwise_mu_gap_vs_latent_distance": spearman(mu_gaps, latent_distances),
        "mean_nearest_latent_neighbor_mu_gap": float(np.mean(nearest_mu_gaps)),
        "context_clamp_fraction_le_1e-6_or_ge_1_minus_1e-6": float(
            np.mean((contexts <= 1e-6) | (contexts >= 1.0 - 1e-6))
        ),
    }
    (output_dir / f"{slug}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output_dir / f"{slug}_points.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mu_index", "friction_mu", "pc1", "pc2"])
        for environment_id, mu, score in sorted(
            zip(active_ids, mus, scores), key=lambda item: item[1]
        ):
            writer.writerow([environment_id, float(mu), float(score[0]), float(score[1])])

    xmin, xmax = float(scores[:, 0].min()), float(scores[:, 0].max())
    ymin, ymax = float(scores[:, 1].min()), float(scores[:, 1].max())
    xpad = max((xmax - xmin) * 0.1, 1e-3)
    ypad = max((ymax - ymin) * 0.1, 1e-3)
    xmin, xmax = xmin - xpad, xmax + xpad
    ymin, ymax = ymin - ypad, ymax + ypad
    left, top, width, height = 90.0, 105.0, 920.0, 575.0
    sx = lambda value: left + (float(value) - xmin) / (xmax - xmin) * width
    sy = lambda value: top + height - (float(value) - ymin) / (ymax - ymin) * height
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="790" viewBox="0 0 1160 790">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="90" y="43" font-family="DejaVu Sans,sans-serif" font-size="23" font-weight="700" fill="#111827">Joint Model + C, step {checkpoint_step}: active-{len(active_ids)} Z</text>',
        f'<text x="90" y="73" font-family="DejaVu Sans,sans-serif" font-size="13" fill="#4b5563">Active rows only | PC1 {explained[0]*100:.1f}% | PC2 {explained[1]*100:.1f}% | Spearman(mu, PC1) {summary["spearman_friction_pc1"]:.3f}</text>',
        f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#ffffff" stroke="#9ca3af"/>',
    ]
    for grid_index in range(6):
        x = left + width * grid_index / 5
        y = top + height * grid_index / 5
        svg.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+height}" stroke="#e5e7eb"/>')
        svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
    order = np.argsort(mus)
    path_points = " ".join(f"{sx(scores[index,0]):.2f},{sy(scores[index,1]):.2f}" for index in order)
    svg.append(f'<polyline points="{path_points}" fill="none" stroke="#6b7280" stroke-width="1.2" stroke-dasharray="5 5" opacity="0.6"/>')
    for index in order:
        x, y = sx(scores[index, 0]), sy(scores[index, 1])
        mu = float(mus[index])
        color = friction_color(mu, float(mus.min()), float(mus.max()))
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color}" stroke="#111827" stroke-width="1.2"><title>mu_index={active_ids[index]} friction_mu={mu:.6g}</title></circle>')
        svg.append(f'<text x="{x+9:.2f}" y="{y-8:.2f}" font-family="DejaVu Sans,sans-serif" font-size="9" fill="#374151">{mu:.4g}</text>')
    svg.extend([
        f'<text x="{left+width/2}" y="730" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-size="14" fill="#1f2937">PC1 ({explained[0]*100:.1f}% active variance)</text>',
        f'<text x="28" y="{top+height/2}" transform="rotate(-90 28 {top+height/2})" text-anchor="middle" font-family="DejaVu Sans,sans-serif" font-size="14" fill="#1f2937">PC2 ({explained[1]*100:.1f}% active variance)</text>',
        '<defs><linearGradient id="mu" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#2563eb"/><stop offset="1" stop-color="#dc2626"/></linearGradient></defs>',
        '<rect x="1060" y="180" width="18" height="310" fill="url(#mu)"/>',
        '<text x="1088" y="193" font-family="DejaVu Sans,sans-serif" font-size="11" fill="#374151">high friction</text>',
        '<text x="1088" y="491" font-family="DejaVu Sans,sans-serif" font-size="11" fill="#374151">low friction</text>',
        '</svg>',
    ])
    (output_dir / f"{slug}_pca.svg").write_text("\n".join(svg) + "\n")
    return summary, contexts

summary4200, contexts4200 = analyze(table4200_path, active30, 4200, "step4200_active30")
summary4300, contexts4300 = analyze(table4300_path, active35, 4300, "step4300_active35")
contexts4300_shared = load_contexts(table4300_path, active30)
drift = np.linalg.norm(contexts4300_shared - contexts4200, axis=1)
drift_rows = sorted(
    zip(active30, [mu_by_id[index] for index in active30], drift),
    key=lambda item: item[1],
)
with (output_dir / "step4200_to_4300_shared30_drift.csv").open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["mu_index", "friction_mu", "context_delta_l2"])
    writer.writerows((index, mu, float(value)) for index, mu, value in drift_rows)

comparison = {
    "step4200": summary4200,
    "step4300": summary4300,
    "new_wave_environment_ids": sorted(last_wave_ids),
    "new_wave_friction_values": sorted(mu_by_id[index] for index in last_wave_ids),
    "shared30_context_drift_l2_mean": float(drift.mean()),
    "shared30_context_drift_l2_median": float(np.median(drift)),
    "shared30_context_drift_l2_max": float(drift.max()),
    "shared30_pairwise_geometry_pearson": corr(
        np.linalg.norm(contexts4200[:, None, :] - contexts4200[None, :, :], axis=-1).reshape(-1),
        np.linalg.norm(contexts4300_shared[:, None, :] - contexts4300_shared[None, :, :], axis=-1).reshape(-1),
    ),
}
(output_dir / "step4200_vs_4300_summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
print("[comparison] " + json.dumps(comparison, sort_keys=True), flush=True)
PY

echo "[done] output=$OUT"
