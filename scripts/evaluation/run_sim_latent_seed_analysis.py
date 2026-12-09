#!/usr/bin/env python3
"""Resumable, adaptation-only seed analysis using frozen formal supports/Z0."""

from __future__ import annotations

import argparse
import csv
import faulthandler
import fcntl
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml


REPO = Path(__file__).resolve().parents[2]
SCHEMA = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def freeze_inputs(config, task):
    root = REPO / config["output_root"] / task["name"]
    path = root / "protocol/frozen_inputs.json"
    spec = {"task": task, "settings": {k: v for k, v in config.items() if k != "tasks"}}
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen["spec_digest"] != digest(spec):
            raise RuntimeError(f"Configuration changed for existing experiment: {root}")
        return root, frozen
    checkpoint = REPO / task["checkpoint"]
    stat = checkpoint.stat()
    training_path = REPO / task["training_config"]
    training = yaml.safe_load(training_path.read_text())
    support_path = REPO / task["support_metadata"]
    supports = read_jsonl(support_path)
    trajectory = REPO / task["formal_method_root"] / "context_trajectory.jsonl"
    initial = {}
    final = {}
    for row in read_jsonl(trajectory):
        sample = int(row["sample_index"])
        if row.get("group_key") is None and task.get("support_environment_key"):
            support = supports[int(row["support_indices"][0])]
            row = {**row, "group_key": [support[task["support_environment_key"]]]}
        key = json.dumps(row.get("group_key"), sort_keys=True)
        if int(row["inner_step"]) == 0:
            initial.setdefault(key, row)
        if sample not in final or int(row["inner_step"]) > int(final[sample]["inner_step"]):
            final[sample] = row
    if len(initial) != int(task["environments"]):
        raise RuntimeError(f"Wrong formal environment count for {task['name']}: {len(initial)}")
    environments = []
    support_rows = []
    for number, row in enumerate(initial.values()):
        source_indices = [int(index) for index in row["support_indices"]]
        if len(source_indices) != int(task["support_count"]):
            raise RuntimeError(f"Wrong formal support size for {task['name']}/{number}")
        vector = [float(x) for x in row["context_flat"]]
        endpoint = final[int(row["sample_index"])]
        if len(vector) != 32 or not all(math.isfinite(x) for x in vector):
            raise RuntimeError("Expected a finite saved 32-D initial Z")
        if int(endpoint["inner_step"]) != int(config["inner_steps"]):
            raise RuntimeError(f"Formal inner-step mismatch for {task['name']}/{number}")
        selected = [supports[index] for index in source_indices]
        local = list(range(len(support_rows), len(support_rows) + len(selected)))
        support_rows.extend(selected)
        environments.append({
            "environment_index": number,
            "group_key": row.get("group_key"),
            "sample_index": int(row["sample_index"]),
            "sample_id": row.get("sample_id"),
            "friction_mu": row.get("friction_mu"),
            "domain": row.get("domain"),
            "original_support_indices": source_indices,
            "local_support_indices": local,
            "support_sample_ids": [item.get("sample_id") for item in selected],
            "initial_z": vector,
            "original_final_z": endpoint["context_flat"],
        })
    frozen = {
        "schema": SCHEMA, "spec_digest": digest(spec), "task": task,
        "checkpoint_size": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns,
        "training_config_sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
        "dataset_base_path": task.get("dataset_base_path", training["dataset"]["dataset_base_path"]),
        "source_trajectory": str(trajectory),
        "source_support_metadata": str(support_path),
        "initial_z_policy": "Exact saved inner_step=0 vector from the formal run; never reinitialize Z",
        "seed_policy": "Reset Python/NumPy/Torch RNG to the selected seed independently before each environment adaptation",
        "environments": environments, "support_rows": support_rows,
    }
    frozen["input_digest"] = digest(frozen)
    if task.get("environment_manifest"):
        manifest = json.loads((REPO / task["environment_manifest"]).read_text())
        planned = {tuple(int(i) for i in env["support_indices"]) for env in manifest["environments"]}
        actual = {tuple(env["original_support_indices"]) for env in environments}
        if planned != actual:
            raise RuntimeError("Saved support trajectories do not match the original environment manifest")
    atomic_text(root / "protocol/support_metadata.jsonl", "".join(json.dumps(row) + "\n" for row in support_rows))
    atomic_json(path, frozen)
    print(f"[prepared] task={task['name']} environments={len(environments)} supports={len(support_rows)}", flush=True)
    return root, frozen


def completed(path, frozen, seed, environment, steps):
    try:
        row = json.loads(path.read_text())
        trajectory = row["trajectory"]
        return (
            row.get("complete") is True
            and row.get("input_digest") == frozen["input_digest"]
            and row.get("seed") == seed
            and row.get("environment_index") == environment["environment_index"]
            and row.get("initial_z") == environment["initial_z"]
            and len(trajectory) == steps + 1
            and [int(item["inner_step"]) for item in trajectory] == list(range(steps + 1))
            and len(row["final_z"]) == 32
            and all(math.isfinite(x) for x in row["final_z"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def stage_cache(task, frozen):
    user = os.environ["USER"]
    bases = [Path("/tmp") / user / name for name in ("bwm_shared_cache", "bwm_shared")]
    wan_candidates = [base / "Wan2.2-TI2V-5B" for base in bases]
    wan_candidates.append(Path("/tmp") / user / "TTT-Physics/models/Wan2.2-TI2V-5B")
    required = ["diffusion_pytorch_model.safetensors.index.json", "Wan2.2_VAE.pth"]
    required += [f"diffusion_pytorch_model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    source_wan = REPO / "models/Wan2.2-TI2V-5B"
    expected_wan_sizes = {name: (source_wan / name).stat().st_size for name in required}
    def ready(directory):
        return all((directory / name).is_file() and (directory / name).stat().st_size == expected_wan_sizes[name] for name in required)
    wan = next((path for path in wan_candidates if ready(path)), wan_candidates[0])
    wan.parent.mkdir(parents=True, exist_ok=True)
    with (wan.parent / "latent_seed_wan.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not ready(wan):
            wan.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-aL", "--partial", "--append-verify", "--no-whole-file", str(source_wan) + "/", str(wan) + "/"], check=True)
        if not ready(wan):
            raise RuntimeError(f"Incomplete local Wan cache: {wan}")
    source = REPO / task["checkpoint"]
    stat = source.stat()
    if stat.st_size != frozen["checkpoint_size"] or stat.st_mtime_ns != frozen["checkpoint_mtime_ns"]:
        raise RuntimeError("The frozen source checkpoint changed")
    for base in bases:
        for name in task.get("cache_names", []):
            cached = base / "trained_ckpts" / name
            if cached.is_file() and cached.stat().st_size == stat.st_size:
                return wan, cached
    cached = bases[0] / "trained_ckpts" / f"latent-seed-{task['name']}-{frozen['input_digest'][:12]}.safetensors"
    cached.parent.mkdir(parents=True, exist_ok=True)
    with cached.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not cached.is_file() or cached.stat().st_size != stat.st_size:
            temporary = cached.with_name(cached.name + ".partial")
            if not temporary.exists():
                partials = [p for p in cached.parent.glob(cached.name + ".partial.*") if p.is_file() and p.stat().st_size <= stat.st_size]
                if partials:
                    max(partials, key=lambda p: p.stat().st_size).replace(temporary)
            copied = temporary.stat().st_size if temporary.exists() else 0
            print(f"[cache-copy] checkpoint={task['name']} existing_bytes={copied} expected_bytes={stat.st_size}", flush=True)
            subprocess.run(["rsync", "-a", "--partial", "--append-verify", "--no-whole-file", str(source), str(temporary)], check=True)
            if temporary.stat().st_size != stat.st_size:
                raise RuntimeError(f"Incomplete checkpoint cache: {temporary}")
            temporary.replace(cached)
    return wan, cached


def summarize(root, frozen, seeds, steps):
    import numpy as np

    finals = []
    environment_stats = []
    means = []
    for env in frozen["environments"]:
        vectors = []
        for seed in seeds:
            path = root / f"seed_{seed}" / f"environment_{env['environment_index']:02d}.json"
            if not completed(path, frozen, seed, env, steps):
                continue
            result = json.loads(path.read_text())
            vector = np.asarray(result["final_z"], dtype=np.float64)
            vectors.append(vector)
            finals.append({"environment_index": env["environment_index"], "group": json.dumps(env["group_key"]), "domain": env.get("domain"), "seed": seed,
                           "movement_l2": float(np.linalg.norm(vector - env["initial_z"])),
                           "distance_to_original_final_l2": float(np.linalg.norm(vector - env["original_final_z"])),
                           **{f"z_{i}": float(x) for i, x in enumerate(vector)}})
        if not vectors:
            continue
        values = np.asarray(vectors)
        pairwise = [float(np.linalg.norm(a - b)) for i, a in enumerate(values) for b in values[i + 1:]]
        environment_stats.append({"environment_index": env["environment_index"], "group": json.dumps(env["group_key"]), "domain": env.get("domain"),
                                  "completed_seeds": len(vectors), "pairwise_l2_mean": float(np.mean(pairwise)) if pairwise else None,
                                  "pairwise_l2_max": max(pairwise) if pairwise else None,
                                  "coordinate_std_mean": float(values.std(axis=0).mean())})
        means.append(values.mean(axis=0))
    for name, rows in (("final_latents.csv", finals), ("seed_stability.csv", environment_stats)):
        if not rows:
            continue
        temporary = root / (name + f".partial.{os.getpid()}")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        temporary.replace(root / name)
    between = [float(np.linalg.norm(a - b)) for i, a in enumerate(means) for b in means[i + 1:]]
    within = [row["pairwise_l2_mean"] for row in environment_stats if row["pairwise_l2_mean"] is not None]
    atomic_json(root / "summary.json", {"completed_adaptations": len(finals), "expected_adaptations": len(seeds) * len(frozen["environments"]),
                 "within_environment_seed_pairwise_l2_mean": float(np.mean(within)) if within else None,
                 "between_environment_mean_latent_l2_mean": float(np.mean(between)) if between else None,
                 "pca_scope": "Evaluated-environment final Z vectors only; no inactive training contexts"})
    if len(finals) < 2:
        return
    values = np.asarray([[r[f"z_{i}"] for i in range(32)] for r in finals])
    center = values.mean(axis=0)
    _, singular, basis = np.linalg.svd(values - center, full_matrices=False)
    projection = (values - center) @ basis[:2].T
    variance = singular**2 / max(float((singular**2).sum()), 1e-30)
    # Native SVG keeps postprocessing available in the same minimal torch env.
    # Bounds use evaluated final Zs, so an initial Z outlier cannot squash them.
    environments = frozen["environments"]
    canvas_height = max(650, 115 + 22 * len(environments))
    x0, y0, width, height = 80.0, 65.0, 620.0, 440.0
    lo, hi = projection.min(axis=0), projection.max(axis=0)
    span = np.maximum(hi - lo, 1e-5)
    lo, hi = lo - 0.1 * span, hi + 0.1 * span
    def point(value):
        scaled = (value - lo) / (hi - lo)
        return x0 + float(scaled[0]) * width, y0 + (1 - float(scaled[1])) * height
    palette = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]
    def color(index):
        value = index / max(len(environments) - 1, 1) * (len(palette) - 1)
        left = min(int(value), len(palette) - 2)
        fraction = value - left
        rgb = [round(a * (1 - fraction) + b * fraction) for a, b in zip(palette[left], palette[left + 1])]
        return "#" + "".join(f"{v:02x}" for v in rgb)
    def marker(x, y, kind, fill):
        style = f'fill="{fill}" stroke="#202020" stroke-width="0.7"'
        if kind % 4 == 0:
            return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" {style}/>'
        if kind % 4 == 1:
            return f'<rect x="{x-4.5:.2f}" y="{y-4.5:.2f}" width="9" height="9" {style}/>'
        points = [(x, y-6), (x+5.5, y+4), (x-5.5, y+4)] if kind % 4 == 2 else [(x, y-6), (x+5, y), (x, y+6), (x-5, y)]
        coordinates = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        return f'<polygon points="{coordinates}" {style}/>'
    title = html.escape(f"{frozen['task']['name']}: fixed supports/Z0, {len(seeds)} seeds")
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{canvas_height}" viewBox="0 0 1040 {canvas_height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<g font-family="DejaVu Serif,serif" font-size="13" fill="#222"><text x="80" y="29" font-size="18">{title}</text>']
    for tick in range(6):
        fraction = tick / 5
        x, y = x0 + fraction * width, y0 + (1 - fraction) * height
        svg += [f'<path d="M{x:.2f},{y0} V{y0+height}" stroke="#ededed"/>',
                f'<path d="M{x0},{y:.2f} H{x0+width}" stroke="#ededed"/>',
                f'<text x="{x:.2f}" y="{y0+height+23}" text-anchor="middle">{lo[0]+fraction*(hi[0]-lo[0]):.3g}</text>',
                f'<text x="{x0-12}" y="{y+4:.2f}" text-anchor="end">{lo[1]+fraction*(hi[1]-lo[1]):.3g}</text>']
    svg.append(f'<path d="M{x0},{y0} V{y0+height} H{x0+width}" fill="none" stroke="#333"/>')
    for value, record in zip(projection, finals):
        x, y = point(value)
        svg.append(marker(x, y, seeds.index(record["seed"]), color(record["environment_index"])))
    svg += [f'<text x="{x0+width/2}" y="558" text-anchor="middle">PC1 ({100*variance[0]:.1f}%)</text>',
            f'<text transform="translate(20,{y0+height/2}) rotate(-90)" text-anchor="middle">PC2 ({100*variance[1]:.1f}%)</text>',
            '<text x="760" y="55" font-weight="bold">Formal environments</text>']
    for i, env in enumerate(environments):
        group = env.get("group_key")
        label = html.escape(f"env {i}: {group[-1] if group else group}")
        svg += [marker(770, 80 + i*22, 0, color(i)), f'<text x="785" y="{84+i*22}">{label}</text>']
    for i, seed in enumerate(seeds):
        x = 115 + i*130
        svg += [marker(x, 595, i, "#666666"), f'<text x="{x+13}" y="599">seed {seed}</text>']
    svg += ['<text x="80" y="630" font-size="11">PCA fitted to evaluated final Zs only. Initial Z is fixed and saved in the per-environment records.</text>', '</g></svg>']
    atomic_text(root / "latent_seed_pca.svg", "\n".join(svg))
    atomic_json(root / "pca_basis.json", {"center": center.tolist(), "components": basis[:2].tolist(), "explained_variance_ratio": variance[:2].tolist(), "fit_scope": "evaluated final latents only"})


def run_task(config, task, root, frozen):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Adaptation must run on a Slurm compute node; use --prepare-only on login nodes")
    seeds = [int(seed) for seed in config["seeds"]]
    steps = int(config["inner_steps"])
    if all(completed(root / f"seed_{s}" / f"environment_{e['environment_index']:02d}.json", frozen, s, e, steps) for e in frozen["environments"] for s in seeds):
        summarize(root, frozen, seeds, steps)
        return
    print(f"[startup] task={task['name']} importing compute dependencies", flush=True)
    faulthandler.dump_traceback_later(180, repeat=True)
    import torch
    code_root = Path(os.environ.get("LATENT_SEED_CODE_ROOT", str(REPO)))
    sys.path.insert(0, str(code_root))
    sys.path.insert(0, str(code_root / "scripts"))
    import infer_stage2_ttt as legacy
    print(f"[startup] dependencies ready torch={torch.__version__}; staging model cache", flush=True)
    wan, checkpoint = stage_cache(task, frozen)
    print(f"[startup] model cache ready Wan={wan} checkpoint={checkpoint}", flush=True)
    cli = ["--config", task["training_config"], "--model_paths", str(wan), "--ckpt_path", str(checkpoint),
           "--stage2_ckpt_path", str(checkpoint), "--dataset_base_path", frozen["dataset_base_path"],
           "--dataset_metadata_path", str(root / "protocol/support_metadata.jsonl"),
           "--support_metadata_path", str(root / "protocol/support_metadata.jsonl"),
           "--ttt_adapt_scope", "context", "--ttt_context_fp32", "--ttt_support_gradient_accumulation",
           "--ttt_support_loss_reduction", config["support_loss_reduction"], "--stage2_inner_steps", str(steps),
           "--stage2_inner_lr", "3.0", "--stage2_inner_lr_schedule", config["inner_lr_schedule"],
           "--stage2_inner_grad_clip", str(config["inner_grad_clip"]), "--stage2_context_reg_weight", str(config["context_reg_weight"]),
           "--stage2_context_clamp_min", str(config["context_clamp_min"]), "--stage2_context_clamp_max", str(config["context_clamp_max"]),
           "--frame_stride", str(task.get("frame_stride", 1)), "--spatial_loss_mode", task.get("spatial_loss_mode", "none"),
           "--output_path", str(root / "unused_video_output"), "--adapt_only"]
    if "fixed_timestep_index" in task:
        cli += ["--stage2_fixed_timestep_index", str(task["fixed_timestep_index"])]
    for key in ("spatial_loss_roi_weight", "spatial_loss_roi_view_indices", "spatial_loss_roi_source_width", "spatial_loss_roi_source_height", "spatial_loss_roi_polygon"):
        if key in task:
            cli += ["--" + key, str(task[key])]
    original_argv = sys.argv
    try:
        sys.argv = ["infer_stage2_ttt.py", *cli]
        args = legacy.parse_args()
    finally:
        sys.argv = original_argv
    legacy.set_global_seed(seeds[0])
    print(f"[startup] loading pipeline once for {task['name']}", flush=True)
    pipe = legacy.build_pipeline(args)
    faulthandler.cancel_dump_traceback_later()
    print(f"[startup] pipeline ready for {task['name']}", flush=True)
    legacy._freeze_pipe(pipe)
    dataset = legacy._build_support_dataset(args, legacy.prepare_runtime_config(args))
    atomic_json(root / "runtime.json", {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
                 "gpu": torch.cuda.get_device_name(), "model_loads_this_process": 1, "checkpoint_cache": str(checkpoint), "cli": cli})
    for env in frozen["environments"]:
        pending = [seed for seed in seeds if not completed(root / f"seed_{seed}" / f"environment_{env['environment_index']:02d}.json", frozen, seed, env, steps)]
        if not pending:
            print(f"[resume-skip] task={task['name']} environment={env['environment_index']} all seeds complete", flush=True)
            continue
        support_items = [dataset[index] for index in env["local_support_indices"]]
        for seed in pending:
            legacy.set_global_seed(seed)
            args.seed = seed
            initial = torch.tensor(env["initial_z"], device=pipe.device, dtype=torch.float32).reshape_as(pipe.physical_context_encoder.default_context)
            reference = torch.tensor(env["original_final_z"], device=pipe.device, dtype=torch.float32).reshape_as(initial)
            started = time.monotonic()
            vector, losses, _, metrics, trajectory = legacy._adapt_ttt_state(
                pipe, support_items, args, adapter_named_params=[], base_adapter_state={},
                initial_context=initial, target_context=reference,
                trajectory_meta={"sample_index": env["sample_index"], "group_key": env["group_key"], "seed": seed,
                                 "support_indices": env["original_support_indices"], "initial_context_source": frozen["source_trajectory"]},
            )
            values = vector.float().cpu().reshape(-1).tolist()
            if len(trajectory) != steps + 1 or not all(math.isfinite(x) for x in values):
                raise RuntimeError("Incomplete or non-finite latent adaptation")
            result = {"schema": SCHEMA, "complete": True, "input_digest": frozen["input_digest"],
                      "seed": seed, **{key: env[key] for key in ("environment_index", "group_key", "sample_index", "original_support_indices")},
                      "initial_z": env["initial_z"], "final_z": values, "trajectory": trajectory, "losses": losses,
                      "metrics": metrics, "seconds": time.monotonic() - started, "gpu": torch.cuda.get_device_name(),
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            atomic_json(root / f"seed_{seed}" / f"environment_{env['environment_index']:02d}.json", result)
            print(f"[saved] task={task['name']} environment={env['environment_index']} seed={seed} steps={steps} seconds={result['seconds']:.2f}", flush=True)
            torch.cuda.empty_cache()
        summarize(root, frozen, seeds, steps)
    summarize(root, frozen, seeds, steps)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    os.chdir(REPO)
    config = yaml.safe_load(options.config.read_text())
    print(f"[start] pid={os.getpid()} task_index={options.task_index} prepare_only={options.prepare_only}", flush=True)
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Seeds must be nonempty and distinct")
    tasks = config["tasks"] if options.prepare_only else [config["tasks"][options.task_index]]
    for task in tasks:
        root, frozen = freeze_inputs(config, task)
        if not options.prepare_only:
            run_task(config, task, root, frozen)


if __name__ == "__main__":
    main()
