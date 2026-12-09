#!/usr/bin/env python3
"""Study gravity-stratified 80/20 fitting sets, with a predeclared anchor run."""

import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

import finish_gravity_physics_fit as report_tools
import refine_gravity_and_report as refine
from finish_gravity_physics_fit import ROOT, IMPROVED, REPORT, load_module


OUTPUT = IMPROVED / "gravity_training_selection"


def candidate_choices(improved):
    for transform in ("identity", "log10", "sqrt", "inverse_sqrt"):
        for kind, params in improved.candidates():
            for bounded in ((False, True) if transform == "inverse_sqrt" else (False,)):
                yield {"model": kind, "physical_transform": transform,
                       "params": params, "bounded": bounded}
    for shrink, dimensions, factor, center, aggregate in itertools.product(
            (.05, .2, .5, .9), (None, 1, 2, 4, 8), (None, 3., 10., 30., 100.),
            ("mean", "median"), ("geometric", "relative_median")):
        yield {"model": "prototype", "physical_transform": "log10", "params": {
            "shrinkage": shrink, "components": dimensions, "gamma_factor": factor,
            "center": center, "aggregate": aggregate}}


def partition(records, groups, seed, anchors):
    rng = np.random.default_rng(seed)
    test = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if anchors:
            indices = np.asarray([i for i in indices if records[i]["seed"] != "original"])
        test.append(int(rng.choice(indices)))
    test = np.asarray(sorted(test))
    train = np.setdiff1d(np.arange(len(records)), test)
    if len(train) != int(.8 * len(records)):
        raise ValueError("Per-environment split does not match the 80/20 budget")
    return train, test


def training_folds(records, groups, train, seed, anchored, improved):
    if not anchored:
        return improved.seed_folds(groups[train], 3, 5, seed)
    folds = []
    for repeat in range(3):
        rng = np.random.default_rng(seed + 997 * repeat)
        buckets = [[] for _ in range(5)]
        for group in np.unique(groups[train]):
            indices = np.asarray([j for j, i in enumerate(train)
                                  if groups[i] == group and records[i]["seed"] != "original"])
            indices = rng.permutation(indices)
            offset = int(rng.integers(5))
            for j, index in enumerate(indices):
                buckets[(offset + j) % 5].append(int(index))
        for bucket in buckets:
            if bucket:
                valid = np.asarray(sorted(bucket))
                folds.append((np.setdiff1d(np.arange(len(train)), valid), valid))
    return folds


def fit_run(records, x, y, groups, seed, anchored, choices, task, base, improved):
    name = ("anchored" if anchored else "stratified") + f"_seed{seed}"
    output = OUTPUT / name
    train, test = partition(records, groups, seed, anchored)
    folds = training_folds(records, groups, train, seed, anchored, improved)
    candidates = []
    for choice in choices:
        errors = []
        for a, b in folds:
            state = refine.fit_choice(choice, x[train[a]], y[train[a]], base, improved)
            h = refine.predict_state(state, x[train[b]], improved)
            physical = improved.inverse(h, choice["physical_transform"], np.median(y[train[a]], axis=0))
            relative = np.abs(physical - y[train[b]]) / y[train[b]]
            errors.extend(np.where(np.isfinite(relative), relative, 1e6).tolist())
        errors = np.asarray(errors)
        candidates.append({**choice, "cv_mape_pct": float(100 * errors.mean()),
                           "cv_success20_pct": float(100 * np.mean(np.all(errors <= .2, axis=1)))})
    selected = min(candidates, key=lambda row: (row["cv_mape_pct"], -row["cv_success20_pct"]))
    state = refine.fit_choice(selected, x[train], y[train], base, improved)
    scale = np.median(y[train], axis=0)
    predicted = improved.inverse(refine.predict_state(state, x[test], improved), selected["physical_transform"], scale)
    metrics = base.physical_metrics(y[test], predicted, task["targets"])
    target = metrics["per_target"]["gravity_mps2"]
    errors = np.abs(predicted[:, 0] - y[test, 0]) / y[test, 0]
    ranking = report_tools.ranking_accuracy(y[test, 0], predicted[:, 0])
    summary = {"run": name, "original_anchor": anchored, "split_seed": seed,
               "mae": target["mae"], "mape_pct": target["mape_pct"],
               "success10_pct": float(100 * np.mean(errors <= .1)),
               "success20_pct": target["success20_pct"], "r2": target["r2"],
               "spearman_rho": target["spearman_rho"], **ranking,
               "model": selected["model"], "transform": selected["physical_transform"]}
    model = {"choice": selected, "state": state, "physical_transform_scale": scale}
    split = {"split_seed": seed, "train_fraction": .8, "original_anchor": anchored,
             "train_indices": train.tolist(), "test_indices": test.tolist(),
             "train_samples": [records[i]["sample_id"] for i in train],
             "test_samples": [records[i]["sample_id"] for i in test]}
    rows = [{"sample_id": records[i]["sample_id"], "environment": int(groups[i]), "seed": records[i]["seed"],
             "true_gravity_mps2": y[i, 0], "predicted_gravity_mps2": value,
             "ape_pct_gravity_mps2": 100 * abs(value-y[i, 0])/y[i, 0]}
            for i, value in zip(test, predicted[:, 0])]
    result = {"task": "gravity", "selected": selected, "test_metrics": metrics,
              "selection": "Minimum training-only CV MAPE, then maximum within-20% success.",
              "sampling": "Original Z anchored in training; new-seed holdout stratified by gravity." if anchored else "Holdout stratified by gravity.",
              "split_seed": seed}
    base.write_json(output / "metrics.json", result)
    base.write_json(output / "summary.json", summary)
    base.write_json(output / "split.json", split)
    base.write_json(output / "selected_model.json", model)
    base.write_csv(output / "test_predictions.csv", rows)
    base.write_csv(output / "cv_candidates.csv", [{**row, "params": json.dumps(row["params"])} for row in candidates])
    print("[selection-run]", json.dumps(base.safe(summary)), flush=True)
    return {"summary": summary, "model": model, "split": split, "metrics": result,
            "prediction_rows": rows, "truth": y[test], "prediction": predicted,
            "test_records": [records[i] for i in test]}


def update_report(base, primary, runs, reference):
    previous_report = (REPORT / "REPORT.md").read_text()
    saved_metrics = json.loads((REPORT / "metrics_with_ranking.json").read_text())
    old_copy = OUTPUT / "reference_random_split"
    if not old_copy.exists():
        shutil.copytree(IMPROVED / "gravity", old_copy)
    for filename, data in (("metrics.json", primary["metrics"]), ("split.json", primary["split"]),
                           ("selected_model.json", primary["model"])):
        base.write_json(IMPROVED / "gravity" / filename, data)
    base.write_csv(IMPROVED / "gravity/test_predictions.csv", primary["prediction_rows"])
    base.error_figure(IMPROVED / "gravity/relative_error.svg", primary["truth"], primary["prediction"],
                      primary["test_records"], [{"name": "gravity_mps2", "unit": "m/s2"}],
                      "Gravity: original-anchor stratified physical decoder")
    base.write_json(REPORT / "gravity_parameters.json", primary["model"])
    result = primary["summary"]
    for row in saved_metrics["rows"]:
        if row["task"] == "gravity":
            for key in ("mae", "mape_pct", "success10_pct", "success20_pct", "r2", "spearman_rho",
                        "ranking_accuracy_pct", "ranking_comparable_pairs", "ranking_correct_pair_equivalents"):
                row[key] = result[key]
    base.write_json(REPORT / "metrics_with_ranking.json", saved_metrics)
    base.write_csv(REPORT / "metrics_with_ranking.csv", saved_metrics["rows"])
    model = primary["model"]
    choice = model["choice"]
    lines = previous_report.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| Gravity |") and line.count("|") == 9:
            lines[index] = (f"| Gravity | {result['mae']:.8g} m/s2 | {result['mape_pct']:.2f}% | "
                            f"{result['success10_pct']:.2f}% | {result['success20_pct']:.2f}% | "
                            f"{result['r2']:.4f} | {result['spearman_rho']:.4f} | {result['ranking_accuracy_pct']:.2f}% |")
        elif line.startswith("| Gravity |") and line.count("|") == 5:
            lines[index] = f"| Gravity | {choice['model']} | {choice['physical_transform']} | {json.dumps(choice['params'])}; bounded={choice.get('bounded', False)} |"
    text = "\n".join(lines) + "\n"
    formula = refine.describe(model["state"])
    formula.append({"identity": "gravity_mps2 = h", "log10": "gravity_mps2 = 10**h",
                    "sqrt": "gravity_mps2 = h*h if h >= 0 else NaN",
                    "inverse_sqrt": "gravity_mps2 = 1/(h*h) if h > 0 else NaN"}[choice["physical_transform"]])
    start, end = text.index("## Gravity fitted function"), text.index("## Other fitted functions")
    function_text = "\n".join(["## Gravity fitted function", "",
        f"Model: **{choice['model']}**; target transform: **{choice['physical_transform']}**.", "",
        "Exact hyperparameters:", "```json", json.dumps(choice['params'], indent=2), "```", "",
        "Prediction function:", "```text", *formula, "```", "",
        "[Complete numeric arrays and exact coefficients](gravity_parameters.json).", "", ""])
    text = text[:start] + function_text + text[end:]
    summaries = [run["summary"] for run in runs]
    anchored = [row for row in summaries if row["original_anchor"]]
    aggregate = {}
    for key in ("mae", "mape_pct", "success10_pct", "success20_pct", "r2", "spearman_rho", "ranking_accuracy_pct"):
        values = np.asarray([row[key] for row in anchored])
        aggregate[key] = {"mean": float(values.mean()), "std": float(values.std()),
                          "min": float(values.min()), "max": float(values.max())}
    section = ["", "## Gravity: training-set selection study", "",
        "Every run uses an 80/20 fitting/test split, with test observations stratified across gravity settings. The anchored protocol keeps the original inference Z in the fitting set and tests new-seed observations. Its cross-validation also keeps original anchors in training, matching that prediction task.", "",
        "The main Gravity row uses the predeclared anchored split seed 20261110, not the highest-scoring test split. Five anchored splits are reported below to show sensitivity to the fitting-set selection. Hyperparameters are selected using training-only CV MAPE.", "",
        "| Split | MAE | MAPE | <=10% | <=20% | R2 | Spearman | Ranking |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        section.append(f"| {row['run']} | {row['mae']:.6g} | {row['mape_pct']:.2f}% | {row['success10_pct']:.2f}% | {row['success20_pct']:.2f}% | {row['r2']:.4f} | {row['spearman_rho']:.4f} | {row['ranking_accuracy_pct']:.2f}% |")
    section += ["", "Across the five anchored splits (mean +/- standard deviation):", "",
                "| Metric | Mean | Standard deviation | Minimum | Maximum |", "|---|---:|---:|---:|---:|"]
    for key, values in aggregate.items():
        section.append(f"| {key} | {values['mean']:.6g} | {values['std']:.6g} | {values['min']:.6g} | {values['max']:.6g} |")
    section += ["", "[All split results](gravity_training_selection.csv). [Original random-split reference](gravity_training_selection_reference.json).", ""]
    base.write_text(REPORT / "REPORT.md", text + "\n".join(section))
    base.write_csv(OUTPUT / "summary.csv", summaries)
    base.write_json(OUTPUT / "summary.json", {"primary": primary["summary"], "runs": summaries,
                                               "anchored_aggregate": aggregate})
    base.write_csv(REPORT / "gravity_training_selection.csv", summaries)
    base.write_json(REPORT / "gravity_training_selection_reference.json", reference)
    # Render the same consolidated table without reloading or refitting decoders.
    import html
    headers = ["Physical output", "MAE", "MAPE", "<=10%", "<=20%", "R2", "Spearman", "Ranking"]
    positions = [28, 305, 470, 610, 740, 870, 1005, 1160]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="440">',
           '<rect width="1320" height="440" fill="white"/>',
           '<g font-family="Times New Roman,serif" font-size="22" fill="#111">',
           '<text x="660" y="36" text-anchor="middle" font-size="26">Latent-to-physical parameter fitting</text>',
           '<path d="M24 58H1296 M24 99H1296 M24 373H1296" stroke="#111" fill="none" stroke-width="1.5"/>']
    for position, header in zip(positions, headers):
        svg.append(f'<text x="{position}" y="86" font-weight="bold">{html.escape(header)}</text>')
    for index, row in enumerate(saved_metrics['rows']):
        values = [row['label'], f"{row['mae']:.5g}", f"{row['mape_pct']:.2f}%", f"{row['success10_pct']:.2f}%",
                  f"{row['success20_pct']:.2f}%", f"{row['r2']:.4f}", f"{row['spearman_rho']:.4f}", f"{row['ranking_accuracy_pct']:.2f}%"]
        for position, value in zip(positions, values):
            svg.append(f'<text x="{position}" y="{133 + index*44}">{html.escape(value)}</text>')
    svg += ['<text x="28" y="409" font-size="17">Ranking: correct ordering = 1; predicted tie = 0.5; equal ground-truth pairs excluded.</text>', '</g></svg>']
    base.write_text(REPORT / "metrics_with_ranking.svg", "\n".join(svg))
    archive = ROOT / "outputs/archives/latent_physics_fitting_report_20261110"
    shutil.copytree(REPORT, archive, dirs_exist_ok=True)
    print("[primary-result]", json.dumps(base.safe(primary["summary"])), flush=True)
    print("[anchored-aggregate]", json.dumps(aggregate), flush=True)
    print("[report]", str(archive / "REPORT.md"), flush=True)


def main():
    base = load_module("gravity_selection_base", ROOT / "scripts/evaluation/fit_physics_latent_seeds.py")
    improved = load_module("gravity_selection_improved", ROOT / "scripts/evaluation/improve_physics_latent_fit.py")
    improved.base = base
    refine.original_description = report_tools.function_description
    config = yaml.safe_load((ROOT / "configs/evaluation/latent_seed_analysis/physics_latent_fit_80_20.yaml").read_text())
    task = next(task for task in config["tasks"] if task["name"] == "gravity")
    _, records, _ = base.load_samples(task)
    x = np.asarray([row["z"] for row in records])
    y = np.asarray([row["physics"] for row in records])
    groups = np.asarray([row["environment"] for row in records])
    reference = json.loads((IMPROVED / "gravity/metrics.json").read_text())
    choices = list(candidate_choices(improved))
    specifications = [(20261110, False)] + [(seed, True) for seed in range(20261110, 20261115)]
    runs = [fit_run(records, x, y, groups, seed, anchored, choices, task, base, improved)
            for seed, anchored in specifications]
    update_report(base, runs[1], runs, reference)


if __name__ == "__main__":
    main()
