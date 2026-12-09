#!/usr/bin/env python3
"""Compare smooth non-nearest-neighbor decoders on the fixed Balance split."""

import itertools
import json
from pathlib import Path

import numpy as np
import yaml

import refine_gravity_and_report as metric_tools
from finish_gravity_physics_fit import ROOT, IMPROVED, load_module, ranking_accuracy


OUTPUT = IMPROVED / "mass_balance_non_nearest"


def fit_inner(x, y, family, params, base, improved):
    if family != "normalized_rbf":
        return improved.fit(x, y, family, params)
    distances = base.squared_distances(x, x)
    positive = distances[np.triu_indices(len(x), 1)]
    positive = positive[positive > 1e-10]
    median = float(np.median(positive)) if len(positive) else 1.0
    return {"kind": "normalized_rbf", "xn": x, "yn": y,
            "gamma": params["gamma_factor"] / median, "distance_median": median}


def predict_inner(state, x, base, improved):
    if state["kind"] != "normalized_rbf":
        return improved.predict(state, x), None
    logits = -state["gamma"] * base.squared_distances(x, state["xn"])
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ state["yn"], weights


def evaluate(truth, prediction, base, targets):
    relative = np.abs(prediction - truth) / truth
    metrics = base.physical_metrics(truth, prediction, targets)
    row = metrics["per_target"]["mass_ratio"]
    return {"mae": row["mae"], "mape_pct": row["mape_pct"],
            "success10_pct": float(100 * np.mean(relative <= .1)),
            "success20_pct": row["success20_pct"], "r2": row["r2"],
            "spearman_rho": row["spearman_rho"],
            **ranking_accuracy(truth[:, 0], prediction[:, 0])}


def main():
    base = load_module("balance_non_nearest_base", ROOT / "scripts/evaluation/fit_physics_latent_seeds.py")
    improved = load_module("balance_non_nearest_improved", ROOT / "scripts/evaluation/improve_physics_latent_fit.py")
    improved.base = base
    config = yaml.safe_load((ROOT / "configs/evaluation/latent_seed_analysis/physics_latent_fit_80_20.yaml").read_text())
    task = next(task for task in config["tasks"] if task["name"] == "mass_balance")
    _, records, missing = base.load_samples(task)
    if missing:
        raise RuntimeError("Balance observations are incomplete")
    split = json.loads((IMPROVED / "mass_balance/split.json").read_text())
    indices = {row["sample_id"]: i for i, row in enumerate(records)}
    train = np.asarray([indices[name] for name in split["train_samples"]])
    test = np.asarray([indices[name] for name in split["test_samples"]])
    x = np.asarray([row["z"] for row in records])
    y = np.asarray([row["physics"] for row in records])
    groups = np.asarray([row["environment"] for row in records])
    folds = improved.seed_folds(groups[train], 3, 5, config["split_seed"])
    metric_grid = [{"shrinkage": None, "components": None, "gamma_factor": None,
                    "center": "mean", "aggregate": "geometric"}]
    metric_grid += [{"shrinkage": shrink, "components": dimensions, "gamma_factor": None,
                     "center": "mean", "aggregate": "geometric"}
                    for shrink, dimensions in itertools.product((.1, .5, .9), (None, 1, 2, 4, 8))]
    choices = []
    for metric_index, transform in itertools.product(range(len(metric_grid)), ("identity", "log10", "sqrt", "imbalance")):
        for factor in (.1, .3, 1., 3., 10., 30.):
            choices.append({"family": "normalized_rbf", "metric_index": metric_index,
                            "physical_transform": transform, "params": {"gamma_factor": factor}})
        for family, alpha, factor in itertools.product(("rbf", "matern"), (.001, .01, .1), (.25, 1., 4., 16.)):
            choices.append({"family": family, "metric_index": metric_index,
                            "physical_transform": transform, "params": {"alpha": alpha, "gamma_factor": factor}})
    cache = {}

    def projection(metric_index, fold):
        key = (metric_index, fold)
        if key not in cache:
            a, b = folds[fold] if fold is not None else (np.arange(len(train)), np.arange(len(test)))
            fit_indices = train[a]
            predict_indices = train[b] if fold is not None else test
            metric = metric_tools.prototype_fit(x[fit_indices], y[fit_indices], metric_grid[metric_index])
            projected_train = (x[fit_indices] - metric["xm"]) / metric["xs"] @ metric["projection"]
            projected_query = (x[predict_indices] - metric["xm"]) / metric["xs"] @ metric["projection"]
            cache[key] = (metric, projected_train, projected_query)
        return cache[key]

    scored = []
    for choice in choices:
        errors = []
        for fold, (a, b) in enumerate(folds):
            _, xx, query = projection(choice["metric_index"], fold)
            target = y[train[a]]
            scale = np.median(target, axis=0)
            transformed = improved.transform(target, choice["physical_transform"], scale)
            state = fit_inner(xx, transformed, choice["family"], choice["params"], base, improved)
            h, _ = predict_inner(state, query, base, improved)
            h = np.clip(h, transformed.min(axis=0), transformed.max(axis=0))
            prediction = improved.inverse(h, choice["physical_transform"], scale)
            relative = np.abs(prediction - y[train[b]]) / y[train[b]]
            errors.extend(np.where(np.isfinite(relative), relative, 1e6).tolist())
        errors = np.asarray(errors)
        scored.append({**choice, "cv_mape_pct": float(100 * errors.mean()),
                       "cv_success20_pct": float(100 * np.mean(np.all(errors <= .2, axis=1)))})
    key = lambda row: (-row["cv_success20_pct"], row["cv_mape_pct"])
    selected = min(scored, key=key)
    best_by_family = {family: min((row for row in scored if row["family"] == family), key=key)
                      for family in ("normalized_rbf", "rbf", "matern")}
    evaluated = []
    selected_predictions = None
    for family, choice in best_by_family.items():
        metric, xx, query = projection(choice["metric_index"], None)
        scale = np.median(y[train], axis=0)
        transformed = improved.transform(y[train], choice["physical_transform"], scale)
        inner = fit_inner(xx, transformed, family, choice["params"], base, improved)
        h, weights = predict_inner(inner, query, base, improved)
        bounds = {"lower": transformed.min(axis=0), "upper": transformed.max(axis=0)}
        h = np.clip(h, bounds["lower"], bounds["upper"])
        prediction = improved.inverse(h, choice["physical_transform"], scale)
        metrics = evaluate(y[test], prediction, base, task["targets"])
        if weights is not None:
            metrics["mean_effective_training_samples"] = float(np.mean(1 / np.sum(weights * weights, axis=1)))
            metrics["mean_largest_training_weight"] = float(weights.max(axis=1).mean())
        result = {"family": family, "physical_transform": choice["physical_transform"],
                  "metric": metric_grid[choice["metric_index"]], "params": choice["params"],
                  "cv_mape_pct": choice["cv_mape_pct"], "cv_success20_pct": choice["cv_success20_pct"],
                  "selected_by_training_cv": choice == selected, **metrics}
        model = {"choice": choice, "input_metric": {k: metric[k] for k in ("xm", "xs", "projection")},
                 "inner": inner, "transformed_bounds": bounds, "physical_transform_scale": scale,
                 "metric_hyperparameters": metric_grid[choice["metric_index"]]}
        base.write_json(OUTPUT / family / "metrics.json", result)
        base.write_json(OUTPUT / family / "selected_model.json", model)
        predictions = [{"sample_id": records[index]["sample_id"], "environment": int(groups[index]),
                        "seed": records[index]["seed"], "true_mass_ratio": y[index, 0],
                        "predicted_mass_ratio": value, "ape_pct_mass_ratio": 100 * abs(value-y[index, 0])/y[index, 0]}
                       for index, value in zip(test, prediction[:, 0])]
        base.write_csv(OUTPUT / family / "test_predictions.csv", predictions)
        if choice == selected:
            selected_model, selected_result, selected_predictions = model, result, predictions
        evaluated.append(result)
        print("[non-nearest-result]", json.dumps(base.safe(result)), flush=True)
    reference = json.loads((IMPROVED / "mass_balance/metrics.json").read_text())
    base.write_json(OUTPUT / "summary.json", {"selected": selected_result, "methods": evaluated,
                                               "nearest_neighbor_reference": reference})
    base.write_json(OUTPUT / "selected_model.json", selected_model)
    base.write_json(OUTPUT / "split.json", split)
    base.write_csv(OUTPUT / "test_predictions.csv", selected_predictions)
    base.write_csv(OUTPUT / "cv_candidates.csv", [{**row, "params": json.dumps(row["params"])} for row in scored])
    table = ["| Method | MAE | MAPE | <=10% | <=20% | R2 | Spearman | Ranking |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in evaluated:
        table.append(f"| {row['family']} | {row['mae']:.8g} | {row['mape_pct']:.2f}% | {row['success10_pct']:.2f}% | {row['success20_pct']:.2f}% | {row['r2']:.4f} | {row['spearman_rho']:.4f} | {row['ranking_accuracy_pct']:.2f}% |")
    model = selected_model
    state = model["inner"]
    formula = ["u = ((Z - input_metric.xm) / input_metric.xs) @ input_metric.projection"]
    if state["kind"] == "normalized_rbf":
        formula += [f"log_weight_i = -{state['gamma']!r} * ||u - inner.xn[i]||^2",
                    "w_i = softmax_i(log_weight_i)", "h = sum_i(w_i * inner.yn[i, 0])"]
    else:
        formula += ["h = predict_saved_kernel_ridge(inner, u)"]
    formula += [f"h = clip(h, {float(model['transformed_bounds']['lower'][0])!r}, {float(model['transformed_bounds']['upper'][0])!r})",
                f"mass_ratio = inverse_{selected['physical_transform']}(h)"]
    document = "\n".join(["# Balance: alternatives to nearest-neighbor regression", "",
        "The existing training/test observation IDs are unchanged. Hyperparameters are selected using training-only three-repeat, five-fold cross-validation, maximizing <=20% accuracy and then minimizing MAPE.", "",
        *table, "", "## Selected model", "", f"Family: **{selected_result['family']}**; physical transform: **{selected_result['physical_transform']}**.", "",
        "```json", json.dumps(base.safe({"kernel": selected_result['params'], "metric": selected_result['metric']}), indent=2), "```", "",
        "```text", *formula, "```", "",
        "Normalized RBF regression weights every training observation continuously; it does not choose a single nearest observation or return a hard nearest-neighbor label. Input means/scales, the full projection, all kernel centers, transformed target values, and exact fitted bandwidth are recorded in [selected_model.json](selected_model.json).", "",
        "[Exact split](split.json). [Test predictions](test_predictions.csv). The existing report and nearest-neighbor result have not been overwritten.", ""])
    base.write_text(OUTPUT / "REPORT.md", document)
    print("[selected-non-nearest]", json.dumps(base.safe(selected_result)), flush=True)
    print("[report]", str(OUTPUT / "REPORT.md"), flush=True)


if __name__ == "__main__":
    main()
