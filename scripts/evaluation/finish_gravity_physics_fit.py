#!/usr/bin/env python3
"""Fit Gravity and summarize physical decoders with pairwise ranking accuracy."""

import csv
import html
import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "results/latent_seed_analysis"
IMPROVED = ANALYSIS / "physics_latent_fit_improved_20261110"
REPORT = IMPROVED / "fitted_functions_exact"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.np = np
    return module


def ranking_accuracy(truth, prediction):
    first, second = np.triu_indices(len(truth), 1)
    actual = truth[first] - truth[second]
    predicted = prediction[first] - prediction[second]
    valid = actual != 0
    actual, predicted = actual[valid], predicted[valid]
    score = np.where(
        np.isfinite(predicted) & (np.sign(actual) == np.sign(predicted)),
        1.0,
        np.where(predicted == 0, 0.5, 0.0),
    )
    return {
        "ranking_accuracy_pct": float(100 * score.mean()) if len(score) else None,
        "ranking_comparable_pairs": int(len(score)),
        "ranking_correct_pair_equivalents": float(score.sum()),
    }


def fit_gravity(base, improved):
    config = yaml.safe_load((ROOT / "configs/evaluation/latent_seed_analysis/physics_latent_fit_improved.yaml").read_text())
    base_config = yaml.safe_load((ROOT / config["base_config"]).read_text())
    task = next(task for task in base_config["tasks"] if task["name"] == "gravity")
    capture = {}
    original_load = base.load_samples
    original_json = base.write_json
    original_csv = base.write_csv
    original_figure = base.error_figure

    def available_samples(task):
        frozen, records, _ = original_load(task)
        if not records:
            raise ValueError("No completed Gravity observations")
        return frozen, records, []

    def random_partition(task, records, config):
        order = np.random.default_rng(config["split_seed"]).permutation(len(records))
        cut = int(config["train_fraction"] * len(records))
        train, test = np.sort(order[:cut]), np.sort(order[cut:])
        capture["split"] = {
            "split_seed": config["split_seed"],
            "train_fraction": config["train_fraction"],
            "train_indices": train.tolist(),
            "test_indices": test.tolist(),
            "train_samples": [records[i]["sample_id"] for i in train],
            "test_samples": [records[i]["sample_id"] for i in test],
        }
        return train, test

    def save_json(path, value):
        path = Path(path)
        if path.parent.name == "gravity":
            if path.name == "metrics.json":
                value = {**value, "scope": "Random 80/20 sample split, seed 20261110."}
            elif path.name == "split.json":
                value = capture["split"]
            capture[path.name] = value
        original_json(path, value)

    def save_csv(path, rows):
        if Path(path).name == "test_predictions.csv":
            capture["prediction_rows"] = rows
        original_csv(path, rows)

    def figure(*args, **kwargs):
        args = list(args)
        args[-1] = "Gravity: physical parameter decoder"
        return original_figure(*args, **kwargs)

    base.load_samples = available_samples
    base.write_json = save_json
    base.write_csv = save_csv
    base.error_figure = figure
    improved.partition = random_partition
    improved.regression(task, config, base_config)
    return capture


def function_description(state, prefix="state", variable="z"):
    kind = state["kind"]
    lines = [f"u = ({variable} - {prefix}.xm) / {prefix}.xs"]
    if kind == "projection":
        lines.append(f"v = u @ {prefix}.projection")
        return lines + function_description(state["inner"], prefix + ".inner", "v")
    if kind == "rbf":
        lines += [
            f"k_i = exp(-{state['gamma']!r} * ||u - {prefix}.xn[i]||^2)",
            f"k_centered_i = k_i - mean(k) - {prefix}.kernel_column_mean[i] + {state['kernel_mean']!r}",
            f"s = sum_i(k_centered_i * {prefix}.weights[i, 0])",
        ]
    elif kind == "matern":
        lines += [
            f"r_i = sqrt(3 * {state['params']['gamma_factor']!r} * ||u - {prefix}.xn[i]||^2 / {state['median']!r})",
            "k_i = (1 + r_i) * exp(-r_i)",
            f"k_centered_i = k_i - mean(k) - {prefix}.kernel_mean[i] + {state['grand']!r}",
            f"s = sum_i(k_centered_i * {prefix}.weights[i, 0])",
        ]
    elif kind == "knn":
        lines += [
            f"indices = argsort_i(||u - {prefix}.xn[i]||)[:{state['params']['neighbors']}]",
            "weights = normalized inverse distances; exact matches take precedence",
            f"s = sum_j(weights[j] * {prefix}.yn[indices[j], 0])",
        ]
    else:
        if kind == "pcr":
            lines.append(f"u = u @ {prefix}.components.T")
        elif kind == "quadratic":
            lines.append(f"u = (expand_linear_and_quadratic_cross_terms(u) - {prefix}.feature_mean) / {prefix}.feature_scale")
        lines.append(f"s = u @ {prefix}.weights[:, 0]")
    lines.append(f"h = {state['ym'][0]!r} + {state['ys'][0]!r} * s")
    return lines


def make_report(base, capture):
    specs = [
        ("event80", "Event80 friction", IMPROVED / "event80", [("friction_mu", "dimensionless")]),
        ("gravity", "Gravity", IMPROVED / "gravity", [("gravity_mps2", "m/s2")]),
        ("mass_collision", "Collision mass", IMPROVED / "mass_collision", [("target_mass_kg", "kg")]),
        ("mass_balance", "Balance ratio", IMPROVED / "mass_balance", [("mass_ratio", "dimensionless")]),
        ("mass_friction", "Mass-friction", ANALYSIS / "physics_latent_fit_80_20_20261110/mass_friction/random_samples", [("target_mass_kg", "kg"), ("table_friction_mu", "dimensionless")]),
    ]
    rows = []
    joint = None
    for task, label, path, targets in specs:
        if task == "gravity":
            observations = capture["prediction_rows"]
        else:
            with (path / "test_predictions.csv").open(newline="") as stream:
                observations = list(csv.DictReader(stream))
        truth = np.asarray([[float(row[f"true_{name}"]) for name, _ in targets] for row in observations])
        prediction = np.asarray([[float(row[f"predicted_{name}"]) for name, _ in targets] for row in observations])
        metrics = base.physical_metrics(truth, prediction, [{"name": name, "unit": unit} for name, unit in targets])
        relative = np.abs(prediction - truth) / np.abs(truth)
        for column, (target, unit) in enumerate(targets):
            result = metrics["per_target"][target]
            ranking = ranking_accuracy(truth[:, column], prediction[:, column])
            rows.append({
                "task": task, "label": label + (" mass" if task == "mass_friction" and column == 0 else " friction" if task == "mass_friction" else ""),
                "target": target, "unit": unit, "mae": result["mae"],
                "mape_pct": result["mape_pct"],
                "success10_pct": float(100 * np.mean(relative[:, column] <= .1)),
                "success20_pct": result["success20_pct"],
                "r2": result["r2"], "spearman_rho": result["spearman_rho"], **ranking,
            })
        if task == "mass_friction":
            joint = {"success10_pct": float(100 * np.mean(np.all(relative <= .1, axis=1))), "success20_pct": metrics["joint_success20_pct"], "mean_mape_pct": metrics["mape_pct"]}
    base.write_csv(REPORT / "metrics_with_ranking.csv", rows)
    base.write_json(REPORT / "metrics_with_ranking.json", {"rows": rows, "mass_friction_joint": joint, "ranking_definition": "Pairs with different true values; correct ordering scores 1, a predicted tie 0.5, and an incorrect ordering 0."})
    choice = capture["selected_model.json"]["choice"]
    state = capture["selected_model.json"]["state"]
    base.write_json(REPORT / "gravity_parameters.json", capture["selected_model.json"])
    table = ["| Physical output | MAE | MAPE | <=10% | <=20% | R-squared | Spearman | Ranking accuracy |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        table.append(f"| {row['label']} | {row['mae']:.8g} {row['unit']} | {row['mape_pct']:.2f}% | {row['success10_pct']:.2f}% | {row['success20_pct']:.2f}% | {row['r2']:.4f} | {row['spearman_rho']:.4f} | {row['ranking_accuracy_pct']:.2f}% |")
    formula = function_description(state)
    name = choice["physical_transform"]
    formula.append({"identity": "gravity_mps2 = h", "log10": "gravity_mps2 = 10**h", "sqrt": "gravity_mps2 = h*h if h >= 0 else NaN", "inverse_sqrt": "gravity_mps2 = 1/(h*h) if h > 0 else NaN"}[name])
    text = "\n".join([
        "# Physical parameter fitting: consolidated results", "",
        "Random 80/20 fitting/test split. MAE and relative errors are evaluated in original physical units.", "",
        *table, "",
        "Ranking accuracy compares observation pairs with different true physical values. A correct predicted ordering scores 1, a predicted tie 0.5, and an incorrect ordering 0; the table reports the mean score as a percentage.", "",
        f"Mass-friction joint success: <=10% **{joint['success10_pct']:.2f}%**, <=20% **{joint['success20_pct']:.2f}%**. Both physical outputs must satisfy the threshold.", "",
        "## Gravity fitted function", "",
        f"Model: **{choice['model']}**; physical transform: **{name}**.", "",
        "Exact hyperparameters:", "```json", json.dumps(choice["params"], indent=2), "```", "",
        "Prediction function (`/` is elementwise; input is the full 32-D latent):", "```text", *formula, "```", "",
        "The complete numeric arrays referenced above are in [gravity_parameters.json](gravity_parameters.json), including every input mean/scale, projection or kernel center, and fitted weight.", "",
        "## Other fitted functions", "",
        "[Full five-output function documentation](README.md) and [complete parameter arrays](parameters.json).", "",
        "[Machine-readable metrics](metrics_with_ranking.csv) and [paper-style table](metrics_with_ranking.svg).", "",
    ])
    base.write_text(REPORT / "REPORT.md", text)
    headers = ["Physical output", "MAE", "MAPE", "<=10%", "<=20%", "R2", "Spearman", "Ranking"]
    positions = [28, 305, 470, 610, 740, 870, 1005, 1160]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="440" viewBox="0 0 1320 440">', '<rect width="1320" height="440" fill="white"/>', '<g font-family="Times New Roman,serif" font-size="22" fill="#111">', '<text x="660" y="36" text-anchor="middle" font-size="26">Latent-to-physical parameter fitting</text>', '<path d="M24 58H1296 M24 99H1296 M24 373H1296" stroke="#111" fill="none" stroke-width="1.5"/>']
    for x, header in zip(positions, headers):
        svg.append(f'<text x="{x}" y="86" font-weight="bold">{html.escape(header)}</text>')
    for i, row in enumerate(rows):
        values = [row['label'], f"{row['mae']:.5g}", f"{row['mape_pct']:.2f}%", f"{row['success10_pct']:.2f}%", f"{row['success20_pct']:.2f}%", f"{row['r2']:.4f}", f"{row['spearman_rho']:.4f}", f"{row['ranking_accuracy_pct']:.2f}%"]
        for x, value in zip(positions, values):
            svg.append(f'<text x="{x}" y="{133 + i*44}">{html.escape(value)}</text>')
    svg += ['<text x="28" y="409" font-size="17">Ranking: correct ordering = 1; predicted tie = 0.5; equal ground-truth pairs excluded.</text>', '</g></svg>']
    base.write_text(REPORT / "metrics_with_ranking.svg", "\n".join(svg))
    print("[metrics]", json.dumps(base.safe(rows)), flush=True)
    print("[gravity-function]", json.dumps(base.safe(capture["selected_model.json"]["choice"])), flush=True)
    print("[report]", str(REPORT / "REPORT.md"), flush=True)


def main():
    base = load_module("physics_fit_base", ROOT / "scripts/evaluation/fit_physics_latent_seeds.py")
    improved = load_module("physics_fit_improved", ROOT / "scripts/evaluation/improve_physics_latent_fit.py")
    improved.base = base
    capture = fit_gravity(base, improved)
    make_report(base, capture)


if __name__ == "__main__":
    main()
