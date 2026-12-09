#!/usr/bin/env python3
"""Train-only model selection for physical-parameter/latent regression."""
from __future__ import annotations

import argparse
import csv
import html
import itertools
import json
import math
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def safe(value):
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8"); temporary.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(safe(value), indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def load_samples(task):
    source = ROOT / task["source"]
    frozen = json.loads((source / "protocol/frozen_inputs.json").read_text())
    records = []; missing = []
    for env in frozen["environments"]:
        supports = [frozen["support_rows"][i] for i in env["local_support_indices"]]
        physics = [float(supports[0][target["key"]]) for target in task["targets"]]
        if not all(math.isfinite(x) and x > 0 for x in physics):
            raise ValueError(f"Log/relative-error analysis requires positive physical values: {task['name']}")
        for support in supports[1:]:
            if any(not math.isclose(float(support[t["key"]]), p, rel_tol=1e-8, abs_tol=1e-12) for t, p in zip(task["targets"], physics)):
                raise ValueError("Supports disagree on the environment's physical parameters")
        for seed in ["original", *task["new_seeds"]]:
            if seed == "original":
                vector = env["original_final_z"]
            else:
                path = source / f"seed_{seed}" / f"environment_{env['environment_index']:02d}.json"
                if not path.exists():
                    missing.append(str(path)); continue
                row = json.loads(path.read_text())
                if not (row.get("complete") and len(row.get("trajectory", [])) == 41
                        and row.get("initial_z") == env["initial_z"]
                        and row.get("input_digest") == frozen["input_digest"]):
                    missing.append(str(path)); continue
                vector = row["final_z"]
            if len(vector) != 32 or not all(math.isfinite(float(x)) for x in vector):
                raise ValueError("Non-finite or wrong-dimensional latent")
            records.append({"sample_id": f"{task['name']}:env{env['environment_index']}:seed{seed}",
                            "environment": int(env["environment_index"]), "group": env["group_key"],
                            "domain": env.get("domain"), "seed": str(seed), "physics": physics, "z": vector})
    return frozen, records, missing


def standardize(x):
    mean = x.mean(axis=0); scale = x.std(axis=0)
    scale = np.where(scale < 1e-10, 1.0, scale)
    return (x - mean) / scale, mean, scale


def expand(x):
    return np.column_stack([x, *[x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]])


def squared_distances(x, y):
    return np.maximum((x*x).sum(axis=1)[:, None] + (y*y).sum(axis=1)[None, :] - 2*x@y.T, 0.0)


def fit_model(x, y, kind, params):
    xn, xm, xs = standardize(x)
    yn, ym, ys = standardize(y)
    model = {"kind": kind, "params": params, "xm": xm, "xs": xs, "ym": ym, "ys": ys}
    if kind == "constant":
        return model
    if kind == "knn":
        model.update(xn=xn, yn=yn); return model
    if kind == "rbf":
        distances = squared_distances(xn, xn)
        positive = distances[np.triu_indices(len(xn), 1)]
        positive = positive[positive > 1e-10]
        median = float(np.median(positive)) if len(positive) else 1.0
        gamma = float(params["gamma_factor"]) / median
        kernel = np.exp(-gamma * distances)
        column_mean = kernel.mean(axis=0); grand_mean = float(kernel.mean())
        centered = kernel - column_mean[None, :] - column_mean[:, None] + grand_mean
        weights = np.linalg.solve(centered + params["alpha"] * np.eye(len(xn)), yn)
        model.update(xn=xn, gamma=gamma, kernel_column_mean=column_mean, kernel_mean=grand_mean, weights=weights)
        return model
    features = xn
    if kind == "quadratic":
        features, mean, scale = standardize(expand(xn)); model.update(feature_mean=mean, feature_scale=scale)
    if kind == "pcr":
        _, _, basis = np.linalg.svd(features, full_matrices=False)
        components = basis[:int(params["components"])]
        model["components"] = components; features = features @ components.T
    alpha = float(params["alpha"])
    if features.shape[1] > len(features):
        weights = features.T @ np.linalg.solve(features @ features.T + alpha*np.eye(len(features)), yn)
    else:
        weights = np.linalg.solve(features.T @ features + alpha*np.eye(features.shape[1]), features.T @ yn)
    model["weights"] = weights
    return model


def predict(model, x):
    kind = model["kind"]
    if kind == "constant":
        return np.tile(model["ym"], (len(x), 1))
    xn = (x - model["xm"]) / model["xs"]
    if kind == "knn":
        distance = np.sqrt(squared_distances(xn, model["xn"]))
        k = min(int(model["params"]["neighbors"]), model["xn"].shape[0])
        indices = np.argsort(distance, axis=1)[:, :k]
        selected = np.take_along_axis(distance, indices, axis=1)
        weights = 1.0 / np.maximum(selected, 1e-10)
        exact = selected < 1e-10
        weights = np.where(exact.any(axis=1)[:, None], exact.astype(float), weights)
        weights /= weights.sum(axis=1, keepdims=True)
        normalized = (model["yn"][indices] * weights[:, :, None]).sum(axis=1)
    elif kind == "rbf":
        kernel = np.exp(-model["gamma"] * squared_distances(xn, model["xn"]))
        kernel = kernel - kernel.mean(axis=1, keepdims=True) - model["kernel_column_mean"][None, :] + model["kernel_mean"]
        normalized = kernel @ model["weights"]
    else:
        features = xn
        if kind == "quadratic":
            features = (expand(features) - model["feature_mean"]) / model["feature_scale"]
        if kind == "pcr":
            features = features @ model["components"].T
        normalized = features @ model["weights"]
    return normalized * model["ys"] + model["ym"]


def physical_transform(values, name):
    return np.log10(values) if name == "log10" else values


def invert_physics(values, name):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.power(10.0, values) if name == "log10" else values


def physical_metrics(truth, prediction, targets):
    relative = np.abs(prediction - truth) / truth
    metrics = {"mape_pct": float(100*np.mean(relative)),
               "joint_success20_pct": float(100*np.mean(np.all(relative <= 0.2, axis=1))),
               "nonfinite_predictions": int((~np.isfinite(prediction)).sum()), "per_target": {}}
    r2s = []; correlations = []
    for j, target in enumerate(targets):
        error = prediction[:, j] - truth[:, j]
        denominator = float(((truth[:, j] - truth[:, j].mean())**2).sum())
        r2 = 1 - float((error**2).sum()) / denominator if denominator > 1e-20 else None
        if r2 is not None: r2s.append(r2)
        rho = spearman_rho(truth[:, j], prediction[:, j])
        if rho is not None: correlations.append(rho)
        metrics["per_target"][target["name"]] = {
            "unit": target["unit"], "mape_pct": float(100*relative[:, j].mean()),
            "median_ape_pct": float(100*np.median(relative[:, j])),
            "success20_pct": float(100*np.mean(relative[:, j] <= 0.2)),
            "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error**2).mean())),
            "r2": r2, "spearman_rho": rho, "nonpositive_predictions": int((prediction[:, j] <= 0).sum())}
    metrics["mean_target_r2"] = float(np.mean(r2s)) if r2s else None
    metrics["mean_target_spearman"] = float(np.mean(correlations)) if correlations else None
    return metrics


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort"); ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]: end += 1
        ranks[order[start:end]] = (start + end - 1)/2 + 1
        start = end
    return ranks


def spearman_rho(truth, prediction):
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all(): return None
    a, b = average_ranks(truth), average_ranks(prediction)
    a -= a.mean(); b -= b.mean(); denominator = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a@b/denominator) if denominator > 1e-15 else None


def latent_metrics(truth, prediction):
    distances = np.linalg.norm(prediction-truth, axis=1)
    denominator = float(((truth-truth.mean(axis=0))**2).sum())
    return {"mean_l2": float(distances.mean()), "median_l2": float(np.median(distances)),
            "variance_weighted_r2": 1-float(((truth-prediction)**2).sum())/denominator if denominator > 1e-20 else None}


def folds(groups, count, seed):
    unique = np.unique(groups); unique = np.random.default_rng(seed).permutation(unique)
    result = []
    for heldout in np.array_split(unique, min(count, len(unique))):
        validation = np.flatnonzero(np.isin(groups, heldout)); training = np.flatnonzero(~np.isin(groups, heldout))
        if len(training) and len(validation):result.append((training, validation))
    return result


def parameter_grid(kind, config, features, smallest_fold):
    if kind == "constant":return [{}]
    if kind == "knn":return [{"neighbors": k} for k in (1, 3, 5, 9) if k <= smallest_fold]
    if kind == "rbf":return [{"alpha": a, "gamma_factor": g} for a, g in itertools.product(config["alphas"], config["rbf_gamma_factors"])]
    if kind == "pcr":return [{"alpha": a, "components": k} for a, k in itertools.product((0.01, 1.0, 10.0), (1, 2, 4, 8, 16)) if k <= min(features, smallest_fold-1)]
    return [{"alpha": a} for a in config["alphas"]]


def tune(direction, physics, latent, groups, train, test, config, targets):
    inner = folds(groups[train], config["cv_folds"], config["split_seed"])
    smallest_fold = min(len(a) for a, b in inner)
    comparison = []; candidates = []; cv_rows = []
    for transform in config["physical_transforms"]:
        transformed = physical_transform(physics, transform)
        x, y = (latent, transformed) if direction == "z_to_physics" else (transformed, latent)
        for kind in ("constant", "linear", "quadratic", "pcr", "rbf", "knn"):
            best = None
            for parameters in parameter_grid(kind, config, x.shape[1], smallest_fold):
                errors = []
                for a, b in inner:
                    model = fit_model(x[train[a]], y[train[a]], kind, parameters)
                    predicted = predict(model, x[train[b]])
                    if direction == "z_to_physics":
                        predicted = invert_physics(predicted, transform)
                        error = np.mean(np.abs(predicted-physics[train[b]])/physics[train[b]], axis=1)
                    else:
                        error = ((predicted-latent[train[b]])**2).sum(axis=1)
                    errors.extend(error.tolist())
                score = float(np.mean(errors))
                cv_rows.append({"direction": direction, "transform": transform, "model": kind,
                                "params": json.dumps(parameters, sort_keys=True), "training_group_cv_score": score})
                if math.isfinite(score) and (best is None or score < best[0]):best = (score, parameters)
            if best is None:continue
            score, parameters = best
            model = fit_model(x[train], y[train], kind, parameters)
            predicted = predict(model, x[test]); train_prediction = predict(model, x[train])
            if direction == "z_to_physics":
                predicted = invert_physics(predicted, transform); train_prediction = invert_physics(train_prediction, transform)
                metrics = physical_metrics(physics[test], predicted, targets)
                train_metrics = physical_metrics(physics[train], train_prediction, targets)
            else:
                metrics = latent_metrics(latent[test], predicted)
                train_metrics = latent_metrics(latent[train], train_prediction)
            item = {"direction": direction, "transform": transform, "model": kind, "params": parameters,
                    "training_group_cv_score": score, "test": metrics, "train": train_metrics}
            comparison.append(item); candidates.append((item, model, predicted))
            print(f"[fit] direction={direction} transform={transform} model={kind} cv={score:.6g}", flush=True)
    chosen = min((entry for entry in candidates if entry[0]["model"] != "constant"), key=lambda entry: entry[0]["training_group_cv_score"])
    return chosen, comparison, cv_rows


def error_figure(path, truth, prediction, records, targets, title):
    relative = np.abs(prediction-truth)/truth*100
    panel_width = 450; width = 80+panel_width*len(targets)
    seeds = list(dict.fromkeys(row["seed"] for row in records)); palette = ["#333333", "#0072b2", "#d55e00", "#009e73", "#cc79a7"]
    legend_columns=max(1,int((width-95)//140));legend_rows=math.ceil(len(seeds)/legend_columns)
    canvas_height=515+20*(legend_rows-1)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{canvas_height}">', '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="DejaVu Serif,serif" font-size="12" fill="#222">', f'<text x="70" y="28" font-size="16">{html.escape(title)}</text>']
    for j, target in enumerate(targets):
        left = 75+j*panel_width; top = 70; w = 355; h = 320
        xx = np.log10(truth[:, j]); lo = float(xx.min()); hi = float(xx.max())
        pad = max((hi-lo)*0.08, 0.05);lo -= pad;hi += pad
        finite = relative[:, j][np.isfinite(relative[:, j])]
        maximum = max(30.0, float(finite.max()) if len(finite) else 30.0); ymax = math.log1p(maximum)*1.07
        yy = lambda value: top+h-math.log1p(value)/ymax*h
        parts.append(f'<rect x="{left}" y="{yy(20):.2f}" width="{w}" height="{top+h-yy(20):.2f}" fill="#e7f2e8"/>')
        for tick in (0, 5, 10, 20, 50, 100, 300, 1000, 10000, 100000, 1000000):
            if math.log1p(tick)>ymax:continue
            y = yy(tick);parts += [f'<path d="M{left},{y:.2f} H{left+w}" stroke="#dddddd"/>',f'<text x="{left-7}" y="{y+4:.2f}" text-anchor="end">{tick:g}</text>']
        for k in range(5):
            exponent = lo+(hi-lo)*k/4;x = left+w*k/4
            parts.append(f'<text x="{x:.2f}" y="{top+h+22}" text-anchor="middle">{10**exponent:.3g}</text>')
        for i, row in enumerate(records):
            if not np.isfinite(relative[i,j]):continue
            x = left+(xx[i]-lo)/(hi-lo)*w;y = yy(float(relative[i,j]));color = palette[seeds.index(row["seed"])%len(palette)]
            label = html.escape(f"{row['sample_id']} true={truth[i,j]:.6g} pred={prediction[i,j]:.6g} error={relative[i,j]:.3f}%")
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.7" fill="{color}" stroke="white" stroke-width="0.7"><title>{label}</title></circle>')
        parts += [f'<path d="M{left},{top} V{top+h} H{left+w}" fill="none" stroke="#333"/>', f'<text x="{left+w/2}" y="{top+h+48}" text-anchor="middle">True {html.escape(target["name"])} (log scale)</text>']
    parts.append('<text x="17" y="235" transform="rotate(-90 17 235)" text-anchor="middle">Absolute relative error (%)</text>')
    for i, seed in enumerate(seeds):
        x=80+(i%legend_columns)*140;y=475+(i//legend_columns)*20
        parts += [f'<circle cx="{x}" cy="{y}" r="4" fill="{palette[i%len(palette)]}"/>',f'<text x="{x+10}" y="{y+4}">seed {html.escape(seed)}</text>']
    parts += [f'<text x="75" y="{canvas_height-10}" font-size="10">Green band: relative error at most 20%. Model selection uses training data only.</text>', '</g></svg>']
    write_text(path,"\n".join(parts))


def comparison_figure(path, rows, selected, title):
    rows=[r for r in rows if r['direction']=='z_to_physics']
    height=130+29*len(rows)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Serif,serif" font-size="12" fill="#111">',
           f'<text x="22" y="28" font-size="17">{html.escape(title)}</text>',
           '<path d="M20,44 H1130 M20,78 H1130" stroke="black" stroke-width="1.2"/>']
    positions=[25,200,355,520,690,855,995]
    for x,label in zip(positions,['Model','Physical scale','Training CV MAPE (%)','Test MAPE (%)','Test within 20%','Test mean R2','Spearman rho']):
        parts.append(f'<text x="{x}" y="67" font-weight="bold">{label}</text>')
    def number(value):return '--' if value is None or not math.isfinite(float(value)) else f'{value:.2f}'
    for i,row in enumerate(rows):
        chosen=row['model']==selected['model'] and row['transform']==selected['transform']
        values=[row['model']+(' *' if chosen else ''),row['transform'],number(100*row['training_group_cv_score']),number(row['test']['mape_pct']),number(row['test']['joint_success20_pct']),number(row['test']['mean_target_r2']),number(row['test'].get('mean_target_spearman'))]
        for x,value in zip(positions,values):parts.append(f'<text x="{x}" y="{101+29*i}">{html.escape(str(value))}</text>')
    parts += [f'<path d="M20,{height-45} H1130" stroke="black" stroke-width="1.2"/>',
              f'<text x="22" y="{height-18}" font-size="11">* Selected by training-only CV among nonconstant models. Constant is a baseline. Joint success requires every target within 20%.</text>', '</g></svg>']
    write_text(path,'\n'.join(parts))


def fit_task(task, config):
    frozen, records, missing = load_samples(task)
    output = ROOT/config["output_root"]/task["name"]
    if missing:
        write_json(output/'status.json',{"status":"waiting_for_complete_seed_set","missing":missing,"available_cases_including_original":len(records)})
        print(f"[skip] {task['name']} incomplete seed set: {len(missing)} missing",flush=True);return
    print(f"[task] {task['name']} samples={len(records)}",flush=True)
    physics = np.asarray([r["physics"] for r in records],dtype=np.float64)
    latent = np.asarray([r["z"] for r in records],dtype=np.float64)
    groups = np.asarray([r["environment"] for r in records])
    write_csv(output/'dataset.csv',[{"sample_id":r['sample_id'],"environment":r['environment'],"group":json.dumps(r['group']),"seed":r['seed'],"domain":r['domain'],
                  **{t['name']:r['physics'][j] for j,t in enumerate(task['targets'])},**{f'z_{j}':v for j,v in enumerate(r['z'])}} for r in records])
    splits = {}
    permutation = np.random.default_rng(config['split_seed']).permutation(len(records));cut=int(config['train_fraction']*len(records))
    splits['random_samples']=(np.sort(permutation[:cut]),np.sort(permutation[cut:]))
    permutation = np.random.default_rng(config['split_seed']).permutation(np.unique(groups));cut=int(config['train_fraction']*len(permutation))
    splits['heldout_environments']=(np.flatnonzero(np.isin(groups,permutation[:cut])),np.flatnonzero(np.isin(groups,permutation[cut:])))
    task_summary = {}
    for split_name,(train,test) in splits.items():
        directory=output/split_name
        write_json(directory/'split.json',{'seed':config['split_seed'],'train_indices':train,'test_indices':test,
            'train_samples':[records[i]['sample_id'] for i in train],'test_samples':[records[i]['sample_id'] for i in test],
            'train_environments':np.unique(groups[train]),'test_environments':np.unique(groups[test]),
            'shared_environments':np.intersect1d(groups[train],groups[test]),'inner_cv':'environment-disjoint folds within training partition'})
        decode,comparisons,cv=tune('z_to_physics',physics,latent,groups,train,test,config,task['targets'])
        reverse,reverse_comparisons,reverse_cv=tune('physics_to_z',physics,latent,groups,train,test,config,task['targets'])
        chosen,model,predicted=decode;reconstruction,reverse_model,z_predicted=reverse
        write_json(directory/'all_model_metrics.json',comparisons+reverse_comparisons)
        write_csv(directory/'cv_candidates.csv',cv+reverse_cv)
        write_csv(directory/'model_comparison.csv',[{**{k:v for k,v in r.items() if k not in ('test','train','params')},'params':json.dumps(r['params']),
                  **{f'test_{k}':v for k,v in r['test'].items() if k!='per_target'}} for r in comparisons+reverse_comparisons])
        predictions=[]
        for local,index in enumerate(test):
            row=records[index];entry={'sample_id':row['sample_id'],'environment':row['environment'],'seed':row['seed']}
            hits=[]
            for j,target in enumerate(task['targets']):
                value=float(predicted[local,j]);truth=float(physics[index,j]);error=abs(value-truth)/truth;hits.append(error<=0.2)
                entry.update({f"true_{target['name']}":truth,f"predicted_{target['name']}":value,f"ape_pct_{target['name']}":100*error,f"within20_{target['name']}":error<=0.2})
            entry['all_targets_within20']=all(hits);predictions.append(entry)
        write_csv(directory/'test_predictions.csv',predictions)
        write_json(directory/'selected_models.json',{'z_to_physics':{'selection':chosen,'state':model},'physics_to_z':{'selection':reconstruction,'state':reverse_model},
                   'mass_friction_coupling':'All physical variables jointly enter the same model. Quadratic features include cross terms; RBF/kNN use joint distances.'})
        metrics={'n_train':len(train),'n_test':len(test),'train_environment_count':len(np.unique(groups[train])),'test_environment_count':len(np.unique(groups[test])),
                 'shared_environment_count':len(np.intersect1d(groups[train],groups[test])),
                 'decoder':chosen,'physics_to_z':reconstruction,'model_selection':'Lowest training-only environment-group CV error among nonconstant models; constant is a baseline; test set never used for selection',
                 'relative_error':'abs(predicted-true)/true; after inverting physical transforms; no clipping of nonphysical predictions',
                 'joint_success20':'A test case succeeds only if every physical variable has relative error <=20%'}
        write_json(directory/'metrics.json',metrics);task_summary[split_name]=metrics
        comparison_figure(directory/'decoder_model_comparison.svg',comparisons,chosen,f"{task['name']}: {split_name}, all decoder methods")
        error_figure(directory/'relative_error.svg',physics[test],predicted,[records[i] for i in test],task['targets'],f"{task['name']}: {split_name}, {len(train)} train / {len(test)} test")
    write_json(output/'status.json',{'status':'complete','samples':len(records),'source_frozen_input_digest':frozen['input_digest'],'splits':list(task_summary)})


def summary_table(config):
    root=ROOT/config['output_root'];rows=[]
    for task in config['tasks']:
        for split in ('random_samples','heldout_environments'):
            path=root/task['name']/split/'metrics.json'
            if not path.exists():continue
            m=json.loads(path.read_text());d=m['decoder'];metrics=d['test']
            rows.append({'task':task['name'],'split':split,'train':m['n_train'],'test':m['n_test'],'model':d['model'],'physical_transform':d['transform'],
                         'mape_pct':metrics['mape_pct'],'joint_success20_pct':metrics['joint_success20_pct'],'mean_target_r2':metrics['mean_target_r2'],'spearman_rho':metrics.get('mean_target_spearman'),
                         'physics_to_z_mean_l2':m['physics_to_z']['test']['mean_l2'],'physics_to_z_r2':m['physics_to_z']['test']['variance_weighted_r2']})
    write_csv(root/'summary.csv',rows)
    write_json(root/'summary.json',{'rows':rows,'split_seed':config['split_seed'],'physical_transforms':config['physical_transforms'],
        'original_included':True,'selection':'Training-only environment-group CV among nonconstant models; constant is a baseline','random_samples_scope':'Held-out latent observations; environments may overlap train/test',
        'heldout_environments_scope':'Entire physical environments absent from regression training','light_switch':'Categorical task and incomplete seed sweep; not included in this continuous-parameter regression.'})
    height=110+30*len(rows);parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1290" height="{height}">','<rect width="100%" height="100%" fill="white"/>','<g font-family="DejaVu Serif,serif" font-size="12" fill="#111">',
        '<text x="22" y="25" font-size="17">Physical parameter prediction from Z: held-out performance</text>',
        '<path d="M20,42 H1270 M20,75 H1270" stroke="black" stroke-width="1.3"/>']
    columns=[22,160,350,445,610,740,860,1010,1120]
    headers=['Task','Test split','Train/test','Model','Physical scale','MAPE (%)','Within 20%','Mean R2','Spearman rho']
    for x,text in zip(columns,headers):parts.append(f'<text x="{x}" y="64" font-weight="bold">{text}</text>')
    for i,row in enumerate(rows):
        y=98+i*30
        def number(value):return '--' if value is None else f'{value:.2f}'
        values=[row['task'],row['split'],f"{row['train']}/{row['test']}",row['model'],row['physical_transform'],number(row['mape_pct']),number(row['joint_success20_pct']),number(row['mean_target_r2']),number(row.get('spearman_rho'))]
        for x,text in zip(columns,values):parts.append(f'<text x="{x}" y="{y}">{html.escape(str(text))}</text>')
    parts.extend([f'<path d="M20,{height-18} H1270" stroke="black" stroke-width="1.3"/>','</g></svg>'])
    write_text(root/'fit_summary.svg','\n'.join(parts))
    print(json.dumps(safe(rows),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--tasks',nargs='*')
    options=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run regression fitting on a Slurm compute node')
    global np
    import numpy as np
    os.chdir(ROOT);config=yaml.safe_load(options.config.read_text())
    for task in config['tasks']:
        if options.tasks and task['name'] not in options.tasks:continue
        fit_task(task,config)
    summary_table(config)


if __name__=='__main__':main()
