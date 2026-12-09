#!/usr/bin/env python3
"""Refine the Gravity decoder by training-CV MAPE and include Light in the report."""

import csv
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from finish_gravity_physics_fit import ROOT, ANALYSIS, IMPROVED, REPORT, load_module


def prototype_fit(x, y, params):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale < 1e-10, 1.0, scale)
    xx = (x - mean) / scale
    levels, labels = np.unique(y[:, 0], return_inverse=True)
    centers = np.asarray([xx[labels == label].mean(axis=0) for label in range(len(levels))])
    if params["shrinkage"] is None:
        projection = np.eye(x.shape[1])
    else:
        residual = xx - centers[labels]
        covariance = residual.T @ residual / max(len(x) - len(levels), 1)
        ridge = max(float(np.trace(covariance) / x.shape[1]), 1e-8)
        shrinkage = params["shrinkage"]
        covariance = (1 - shrinkage) * covariance + shrinkage * ridge * np.eye(x.shape[1])
        values, vectors = np.linalg.eigh(covariance)
        projection = (vectors / np.sqrt(np.maximum(values, ridge * 1e-6))) @ vectors.T
        if params["components"] is not None:
            between = (centers - centers.mean(axis=0)) @ projection
            _, basis = np.linalg.eigh(between.T @ between)
            count = min(params["components"], len(levels) - 1)
            projection = projection @ basis[:, -count:]
    projected = xx @ projection
    center = np.median if params["center"] == "median" else np.mean
    centers = np.asarray([center(projected[labels == label], axis=0) for label in range(len(levels))])
    distances = np.maximum(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), 0)
    positive = distances[np.triu_indices(len(centers), 1)]
    positive = positive[positive > 1e-10]
    median = float(np.median(positive)) if len(positive) else 1.0
    factor = params["gamma_factor"]
    return {"kind": "gravity_prototype", "xm": mean, "xs": scale, "projection": projection,
            "centers": centers, "levels": levels, "gamma": None if factor is None else factor / median,
            "params": params}


def fit_choice(choice, x, y, base, improved):
    if choice["model"] == "prototype":
        return prototype_fit(x, y, choice["params"])
    scale = np.median(y, axis=0)
    transformed = improved.transform(y, choice["physical_transform"], scale)
    inner = improved.fit(x, transformed, choice["model"], choice["params"])
    if choice.get("bounded"):
        return {"kind": "gravity_bounded", "inner": inner,
                "lower": transformed.min(axis=0), "upper": transformed.max(axis=0)}
    return inner


def predict_state(state, x, improved):
    if state["kind"] == "gravity_bounded":
        return np.clip(improved.predict(state["inner"], x), state["lower"], state["upper"])
    if state["kind"] != "gravity_prototype":
        return improved.predict(state, x)
    projected = (x - state["xm"]) / state["xs"] @ state["projection"]
    distance = ((projected[:, None, :] - state["centers"][None, :, :]) ** 2).sum(axis=2)
    if state["gamma"] is None:
        return np.log10(state["levels"][np.argmin(distance, axis=1)])[:, None]
    scores = -state["gamma"] * distance
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    if state["params"]["aggregate"] == "geometric":
        return (weights @ np.log10(state["levels"]))[:, None]
    weights = weights / state["levels"][None, :]
    weights /= weights.sum(axis=1, keepdims=True)
    indices = np.argmax(np.cumsum(weights, axis=1) >= .5, axis=1)
    return np.log10(state["levels"][indices])[:, None]


def describe(state, prefix="state", variable="z"):
    if state["kind"] == "gravity_bounded":
        return original_description(state["inner"], prefix + ".inner", variable) + [
            f"h = clip(h, {float(state['lower'][0])!r}, {float(state['upper'][0])!r})"]
    if state["kind"] != "gravity_prototype":
        return original_description(state, prefix, variable)
    result = [f"u = (({variable} - {prefix}.xm) / {prefix}.xs) @ {prefix}.projection",
              f"d_i = ||u - {prefix}.centers[i]||^2"]
    if state["gamma"] is None:
        return result + [f"h = log10({prefix}.levels[argmin_i(d_i)])"]
    result += [f"w_i = softmax_i(-{state['gamma']!r} * d_i)"]
    if state["params"]["aggregate"] == "geometric":
        return result + [f"h = sum_i(w_i * log10({prefix}.levels[i]))"]
    return result + [f"v_i = normalize_i(w_i / {prefix}.levels[i])",
                     "j = first i with cumulative_sum(v)[i] >= 0.5 (levels sorted ascending)",
                     f"h = log10({prefix}.levels[j])"]


def main():
    global original_description
    base = load_module("refine_fit_base", ROOT / "scripts/evaluation/fit_physics_latent_seeds.py")
    improved = load_module("refine_fit_improved", ROOT / "scripts/evaluation/improve_physics_latent_fit.py")
    finish = load_module("refine_fit_report", ROOT / "scripts/evaluation/finish_gravity_physics_fit.py")
    improved.base = base
    original_description = finish.function_description
    finish.function_description = describe
    config = yaml.safe_load((ROOT / "configs/evaluation/latent_seed_analysis/physics_latent_fit_80_20.yaml").read_text())
    task = next(t for t in config["tasks"] if t["name"] == "gravity")
    _, records, _ = base.load_samples(task)
    split = json.loads((IMPROVED / "gravity/split.json").read_text())
    by_id = {r["sample_id"]: i for i, r in enumerate(records)}
    train = np.asarray([by_id[name] for name in split["train_samples"]])
    test = np.asarray([by_id[name] for name in split["test_samples"]])
    x = np.asarray([r["z"] for r in records])
    y = np.asarray([r["physics"] for r in records])
    groups = np.asarray([r["environment"] for r in records])
    folds = improved.seed_folds(groups[train], 3, 5, config["split_seed"])
    with (IMPROVED / "gravity/cv_candidates.csv").open(newline="") as stream:
        previous = sorted(csv.DictReader(stream), key=lambda r: (float(r["cv_mape_pct"]), -float(r["cv_success20_pct"])))
    choices = []
    for row in previous[:32]:
        for bounded in (False, True):
            choices.append({"model": row["model"], "physical_transform": row["physical_transform"],
                            "params": json.loads(row["params"]), "bounded": bounded})
    for shrinkage, components, factor, center, aggregate in itertools.product(
            (.05, .2, .5, .9), (None, 1, 2, 4, 8), (None, 3., 10., 30., 100.),
            ("mean", "median"), ("geometric", "relative_median")):
        choices.append({"model": "prototype", "physical_transform": "log10", "params": {
            "shrinkage": shrinkage, "components": components, "gamma_factor": factor,
            "center": center, "aggregate": aggregate}})
    results = []
    for choice in choices:
        relative_errors = []
        for a, b in folds:
            state = fit_choice(choice, x[train[a]], y[train[a]], base, improved)
            h = predict_state(state, x[train[b]], improved)
            prediction = improved.inverse(h, choice["physical_transform"], np.median(y[train[a]], axis=0))
            relative = np.abs(prediction - y[train[b]]) / y[train[b]]
            relative_errors.extend(np.where(np.isfinite(relative), relative, 1e6).tolist())
        relative = np.asarray(relative_errors)
        results.append({**choice, "cv_mape_pct": float(100 * relative.mean()),
                        "cv_success20_pct": float(100 * np.mean(np.all(relative <= .2, axis=1)))})
    selected = min(results, key=lambda r: (r["cv_mape_pct"], -r["cv_success20_pct"]))
    state = fit_choice(selected, x[train], y[train], base, improved)
    scale = np.median(y[train], axis=0)
    prediction = improved.inverse(predict_state(state, x[test], improved), selected["physical_transform"], scale)
    metrics = base.physical_metrics(y[test], prediction, task["targets"])
    result = {"task": "gravity", "selected": selected, "test_metrics": metrics,
              "selection": "Minimum training-only repeated CV MAPE; ties broken by within-20% success.",
              "scope": "Existing fixed random 80/20 observation split."}
    model = {"choice": selected, "state": state, "physical_transform_scale": scale}
    rows = []
    for index, value in zip(test, prediction[:, 0]):
        truth = y[index, 0]
        rows.append({"sample_id": records[index]["sample_id"], "environment": int(groups[index]),
                     "seed": records[index]["seed"], "true_gravity_mps2": truth,
                     "predicted_gravity_mps2": value, "ape_pct_gravity_mps2": 100 * abs(value-truth)/truth})
    refinement = IMPROVED / "gravity_refinement_mape"
    refinement.mkdir(parents=True, exist_ok=True)
    previous_copy = refinement / "previous_gravity"
    if not previous_copy.exists():
        shutil.copytree(IMPROVED / "gravity", previous_copy)
    base.write_csv(refinement / "cv_candidates.csv", [{**r, "params": json.dumps(r["params"])} for r in results])
    for output in (refinement, IMPROVED / "gravity"):
        base.write_json(output / "metrics.json", result)
        base.write_json(output / "selected_model.json", model)
        base.write_csv(output / "test_predictions.csv", rows)
    base.error_figure(IMPROVED / "gravity/relative_error.svg", y[test], prediction,
                      [records[i] for i in test], task["targets"], "Gravity: MAPE-selected physical decoder")
    light_metrics = json.loads((IMPROVED / "light_switch/metrics.json").read_text())
    light_state = json.loads((IMPROVED / "light_switch/selected_model.json").read_text())
    base.write_json(REPORT / "light_parameters.json", {"choice": light_metrics["selected"], "state": light_state})
    original_write = base.write_text

    def write_report(path, text):
        if Path(path) == REPORT / "REPORT.md":
            overview = "\n".join([
                "## Fitting methods", "",
                "| Physical output | Model | Target transform | Hyperparameters |",
                "|---|---|---|---|",
                "| Event80 friction | Noise-aware RBF ridge | sqrt(mu) | shrinkage=0.5, alpha=0.01, gamma_factor=0.25 |",
                f"| Gravity | {selected['model']} | {selected['physical_transform']} | {json.dumps(selected['params'])}; bounded={selected.get('bounded', False)} |",
                "| Collision mass | Matern-3/2 ridge | log10(m) | alpha=0.001, gamma_factor=0.25 |",
                "| Balance ratio | Euclidean 1-nearest neighbor | log10(ratio) | neighbors=1 |",
                "| Mass-friction mass / friction | Joint two-output RBF ridge | log10(m), log10(mu) | alpha=0.001, gamma_factor=0.25 |",
                "", "The full 32-D input is standardized using training statistics. Gravity is selected by minimum training-CV MAPE; the other retained fitted functions are unchanged.", "",
            ])
            text = text.replace("## Gravity fitted function", overview + "\n## Gravity fitted function", 1)
            scores = light_metrics["metrics"]
            light_section = ["", "## Light: binary causal decoding", "",
                "Two binary outputs indicate whether the red and blue buttons control the lamp. All four causal environments are retained.", "",
                "| Classification metric | Test result |", "|---|---:|",
                f"| Both binary outputs correct | {scores['joint_accuracy_pct']:.2f}% |",
                f"| Mean binary accuracy | {scores['mean_bit_accuracy_pct']:.2f}% |",
                f"| Red-only versus blue-only discrimination | {scores['red_only_blue_only_accuracy_pct']:.2f}% |"]
            for label in ("red_controls_lamp", "blue_controls_lamp"):
                item = scores["per_label"][label]
                light_section += [f"| {label} accuracy | {item['accuracy_pct']:.2f}% |",
                                  f"| {label} AUROC | {item['auc']:.4f} |"]
            light_section += ["", "Selected model: RBF kernel ridge with two output columns; alpha=0.01 and gamma_factor=0.25. Threshold each continuous score at 0.5 (no sigmoid).", "", "```text",
                f"k_i = exp(-{light_state['gamma']!r} * ||standardize(Z) - state.xn[i]||^2)",
                f"k_centered_i = k_i - mean(k) - state.kernel_column_mean[i] + {light_state['kernel_mean']!r}",
                f"score_red = {light_state['ym'][0]!r} + {light_state['ys'][0]!r} * sum_i(k_centered_i * state.weights[i, 0])",
                f"score_blue = {light_state['ym'][1]!r} + {light_state['ys'][1]!r} * sum_i(k_centered_i * state.weights[i, 1])",
                "red_controls_lamp = (score_red >= 0.5)", "blue_controls_lamp = (score_blue >= 0.5)", "```", "",
                "[Complete Light function parameters](light_parameters.json). These are classification scores rather than calibrated probabilities.", ""]
            text += "\n".join(light_section)
        original_write(path, text)

    base.write_text = write_report
    finish.make_report(base, {"prediction_rows": rows, "selected_model.json": model})
    archive = ROOT / "outputs/archives/latent_physics_fitting_report_20261110"
    shutil.copytree(REPORT, archive, dirs_exist_ok=True)
    print("[gravity-refined]", json.dumps(base.safe(result)), flush=True)
    print("[light-final]", json.dumps(light_metrics["metrics"]), flush=True)
    print("[archive]", str(archive / "REPORT.md"), flush=True)


if __name__ == "__main__":
    main()
