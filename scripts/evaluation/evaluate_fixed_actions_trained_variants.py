#!/usr/bin/env python3
"""Frozen main120 ID5/OOD5 evaluation of standard WM, DINO, and random-window Z."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv/bin/python"
REFERENCE = ROOT / "outputs/infer_fixed_actions_main120_step12000_standard_id5_ood5"
SEED = 20260708
SLUGS = {"wm": "standard_wm", "dino": "dinov2_k1", "random": "random_window_z"}


def resolve(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def publish(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial-{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


def write_json(path, value):
    publish(path, json.dumps(value, indent=2) + "\n")


def command(*args):
    values = [str(value) for value in args]
    print("[run] " + shlex.join(values), flush=True)
    subprocess.run(values, cwd=ROOT, check=True)


def protected_pair(source, table, out):
    step = int(re.fullmatch(r"step-(\d+)\.safetensors", source.name)[1])
    if table.name != f"step-{step}.context_table.json":
        raise ValueError("Checkpoint and context-table steps do not match.")
    pair = out / "pinned/protected_checkpoints" / f"step-{step}"
    pair.mkdir(parents=True, exist_ok=True)
    for original in (source, table):
        target = pair / original.name
        if not target.exists():
            temporary = target.with_name(target.name + f".partial-{os.getpid()}")
            try:
                os.link(original, temporary)
            except OSError:
                shutil.copy2(original, temporary)
            os.replace(temporary, target)
    write_json(pair / ".complete", {"source_checkpoint": str(source), "source_table": str(table), "step": step})
    return pair / source.name, pair / table.name


def prepare(args):
    out = resolve(args.output_dir)
    source = resolve(args.checkpoint)
    train_path = resolve(args.train_config)
    if not source.is_file() or source.stat().st_size < 1024 * 1024:
        raise FileNotFoundError(source)
    if out == REFERENCE.resolve():
        raise ValueError("Evaluation must not overwrite the reference.")
    reference_manifest = REFERENCE / "protocol/primary_manifest.json"
    identity = {
        "method": args.method, "source_checkpoint": str(source),
        "source_size": source.stat().st_size, "train_config": str(train_path),
        "reference": str(REFERENCE.resolve()),
        "reference_manifest_sha256": hashlib.sha256(reference_manifest.read_bytes()).hexdigest(),
        "seed": SEED,
    }
    marker = out / "evaluation_identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise RuntimeError("Refusing to mix different evaluations in an existing output.")
        if not (out / "launch_plan.json").is_file():
            raise RuntimeError("Preparation was interrupted; retain this directory and use a fresh output.")
        print(f"[prepared_reuse] {out}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / "protocol"
    protocol.mkdir(exist_ok=True)
    manifest = json.loads(reference_manifest.read_text())
    environments = manifest["environments"]
    if Counter(row["domain"] for row in environments) != {"id": 5, "ood": 5}:
        raise ValueError("Reference must contain five ID and five OOD environments.")
    if any(len(row["support_indices"]) != 1 or len(row["query_indices"]) != 9
           or set(row["support_indices"]) & set(row["query_indices"]) for row in environments):
        raise ValueError("Expected disjoint K=1 support plus nine queries per environment.")
    train = yaml.safe_load(train_path.read_text())
    plan = {
        **identity, "checkpoint": str(source), "output": str(out),
        "queries": [index for row in environments for index in row["query_indices"]],
        "supports": [row["support_indices"][0] for row in environments],
        "window": [65, 105], "single_main_view": True,
        "support_selection": "frozen original informative support25_60 protocol",
    }
    if args.method == "random":
        if args.table is None:
            raise ValueError("Random-window Z requires its paired context table.")
        checkpoint, table = protected_pair(source, resolve(args.table), out)
        command(PYTHON, ROOT / "scripts/evaluation/replay_fixed_actions_evaluation.py", "prepare",
                "--output-dir", out, "--reference-dir", REFERENCE,
                "--checkpoint", checkpoint, "--table", table, "--seed", SEED, "--workers", 4)
        plan.update(checkpoint=str(checkpoint), table=str(table))
    else:
        shutil.copy2(REFERENCE / "protocol/evaluation_metadata.jsonl", protocol / "evaluation_metadata.jsonl")
        shutil.copy2(reference_manifest, protocol / "primary_manifest.json")
        grouped = [{
            **row, "source_index": row["support_indices"][0],
            "target_indices": row["query_indices"],
        } for row in environments]
        write_json(protocol / "support_query_manifest.json", grouped)
        evaluation = yaml.safe_load((REFERENCE / "protocol/evaluation_config.yaml").read_text())
        evaluation.update(
            benchmark_root=str(out), protocol_path=str(protocol / "primary_manifest.json"),
            metadata_path=str(protocol / "evaluation_metadata.jsonl"), output_root=str(out / "assessment"),
            methods={SLUGS[args.method]: f"methods/{SLUGS[args.method]}"},
        )
        train["dataset"].update(
            dataset_base_path=evaluation["dataset_root"],
            dataset_metadata_path=str(protocol / "evaluation_metadata.jsonl"),
            dataset_repeat=1, dataset_num_workers=0,
        )
        train["video"].update(num_frames=41, video_light_augmentation_enabled=False, pad_short_chunks=False)
        train["output"].update(ckpt_path=str(source), output_path=str(out / "raw" / SLUGS[args.method]))
        publish(protocol / "inference_config.yaml", yaml.safe_dump(train, sort_keys=False))
        publish(protocol / "evaluation_config.yaml", yaml.safe_dump(evaluation, sort_keys=False))
        if args.method == "dino":
            plan["dino_model_source"] = str(resolve(train["dinov2_amortized_context"]["dinov2_model_path"]))
    write_json(out / "launch_plan.json", plan)
    write_json(marker, identity)
    print(json.dumps(plan, indent=2), flush=True)


def stage_files(source, destination, names, lock):
    destination.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for name in names:
            src, dst = source / name, destination / name
            if dst.is_file() and dst.stat().st_size == src.stat().st_size:
                continue
            needed = src.stat().st_size + 8 * 1024 ** 3
            if shutil.disk_usage(destination).free < needed:
                raise RuntimeError(f"Insufficient node scratch space staging {src}; no existing caches were deleted.")
            temporary = dst.with_name(dst.name + ".partial")
            command("rsync", "-aL", "--partial", src, temporary)
            os.replace(temporary, dst)
    return destination


def stage_models(plan):
    cache = Path("/tmp") / os.environ.get("USER", "cyzhou05") / "bwm_shared"
    cache.mkdir(parents=True, exist_ok=True)
    source = resolve("models/Wan2.2-TI2V-5B")
    names = ["diffusion_pytorch_model.safetensors.index.json", "Wan2.2_VAE.pth"] + [
        f"diffusion_pytorch_model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    candidates = [cache / "Wan2.2-TI2V-5B",
                  cache.parent / "bwm_shared_cache/Wan2.2-TI2V-5B"]
    wan = next((path for path in candidates if all(
        (path / name).is_file() and (path / name).stat().st_size == (source / name).stat().st_size
        for name in names)), None)
    if wan is None:
        wan = stage_files(source, candidates[0], names, cache / "staging.lock")
    checkpoint_source = Path(plan["checkpoint"])
    identity = hashlib.sha256(
        (str(checkpoint_source) + ":" + str(checkpoint_source.stat().st_size)).encode()
    ).hexdigest()[:20]
    folder = cache / "trained_ckpts" / f"main120-{plan['method']}-{identity}"
    checkpoint = stage_files(checkpoint_source.parent, folder, [checkpoint_source.name],
                             cache / f"trained-{identity}.lock") / checkpoint_source.name
    dino = None
    if plan["method"] == "dino":
        dino_source = Path(plan["dino_model_source"])
        dino = cache / "dinov2-base"
        with (cache / "staging.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            dino.mkdir(exist_ok=True)
            command("rsync", "-aL", "--partial", str(dino_source) + "/", str(dino) + "/")
    return wan, checkpoint, dino, folder / "extracted-wan.safetensors"


def quarantine_raw(roots, output):
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.mp4"):
            if ".resume_quarantine" in path.parts or not re.search(r"sample\d+_", path.name):
                continue
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                 "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(path)],
                text=True, capture_output=True,
            )
            try:
                stream = json.loads(result.stdout)["streams"][0]
                valid = (int(stream["nb_read_frames"]) == 41
                         and int(stream["width"]) == 224 and int(stream["height"]) == 224)
            except (ValueError, KeyError, IndexError):
                valid = False
            if result.returncode or not valid:
                destination = output / ".resume_quarantine" / root.relative_to(output)
                destination.mkdir(parents=True, exist_ok=True)
                os.replace(path, destination / f"{path.stem}-{time.time_ns()}.mp4")


def indices(value):
    return ",".join(str(item) for item in value)


def run_baseline(plan, wan, checkpoint, dino, extracted):
    out = Path(plan["output"])
    protocol = out / "protocol"
    slug = SLUGS[plan["method"]]
    flat = out / "raw" / slug
    flat.mkdir(parents=True, exist_ok=True)
    if not (out / ".raw_complete").exists():
        quarantine_raw([flat], out)
        argv = [
            PYTHON, ROOT / "scripts/evaluation/infer_fixed_actions_baseline_opencv.py",
            "--entry", plan["method"], "--config", protocol / "inference_config.yaml",
            "--model_paths", wan, "--ckpt_path", checkpoint,
            "--sample_indices", indices(plan["queries"]), "--output_path", flat,
            "--skip_existing", "--num_inference_steps", 25, "--cfg_scale", 1,
            "--fps", 20, "--quality", 6, "--seed", SEED,
        ]
        if plan["method"] == "dino":
            argv += [
                "--dinov2_model_path", dino, "--dinov2_checkpoint_path", checkpoint,
                "--wan_checkpoint_output", extracted,
                "--support_indices", indices(plan["supports"]),
                "--expected_supports_per_environment", 1,
            ]
        command(*argv)
        quarantine_raw([flat], out)
        found = {
            int(match[1]): path for path in flat.glob("*.mp4")
            if (match := re.search(r"sample(\d+)_", path.name))
        }
        missing = sorted(set(plan["queries"]) - set(found))
        if missing:
            raise RuntimeError(f"Missing or incomplete query predictions: {missing}")
        (out / ".raw_complete").touch()
    predictions = out / "methods" / slug / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    for path in flat.glob("*.mp4"):
        target = predictions / path.name
        if not target.exists():
            target.symlink_to(path.resolve())
    command(PYTHON, ROOT / "scripts/evaluation/organize_grouped_transfer_outputs.py",
            "--manifest", protocol / "support_query_manifest.json", "--flat-root", flat,
            "--output-root", out, "--method-slug", slug)
    if not (out / ".grids_complete").exists():
        command(PYTHON, ROOT / "scripts/evaluation/compose_context_transfer_support_grids.py",
                "--metadata-path", protocol / "evaluation_metadata.jsonl",
                "--dataset-root", yaml.safe_load((protocol / "evaluation_config.yaml").read_text())["dataset_root"],
                "--transfer-plan", out / "transfer/transfer_plan.json",
                "--prediction-root", out / "transfer/raw", "--output-dir", out / "grids",
                "--width", 224, "--height", 224, "--fps", 20, "--quality", 6,
                "--columns", 5, "--support-size", 1,
                "--prediction-label", "WM query" if plan["method"] == "wm" else "DINO K1 query")
        (out / ".grids_complete").touch()
    if not (out / ".metrics_complete").exists():
        command(PYTHON, ROOT / "scripts/evaluation/evaluate_event80_benchmark.py",
                "--config", protocol / "evaluation_config.yaml")
        (out / ".metrics_complete").touch()


def run_random(plan, wan, checkpoint):
    out = Path(plan["output"])
    protocol = out / "protocol"
    values = {}
    for line in (protocol / "indices.env").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = shlex.split(value)[0]
    entry = ROOT / "scripts/evaluation/infer_fixed_actions_entry.py"
    common = ["--config", protocol / "inference_config.yaml", "--model_paths", wan,
              "--ckpt_path", checkpoint, "--num_inference_steps", 25, "--cfg_scale", 1,
              "--fps", 20, "--quality", 6, "--seed", SEED, "--skip_existing"]
    if not (out / ".raw_complete").exists():
        quarantine_raw([out / "raw/initial_z", out / "arms/normal/raw/support",
                        out / "arms/normal/transfer/raw"], out)
        command(PYTHON, entry, "stage1", *common, "--sample_indices", values["ALL_INDICES"],
                "--physical_context_override", values["INITIAL_Z"], "--output_path", out / "raw/initial_z")
        for arm in values["ARMS"].split():
            arm_out = out / "arms" / arm
            command(
                PYTHON, entry, "stage2", *common,
                "--stage2_ckpt_path", checkpoint,
                "--dataset_metadata_path", protocol / "evaluation_metadata.jsonl",
                "--support_metadata_path", protocol / "evaluation_metadata.jsonl",
                "--stage2_group_keys", "mu_index", "--ttt_support_same_as_query",
                "--ttt_adapt_scope", "context", "--ttt_context_fp32",
                "--ttt_support_gradient_accumulation",
                "--ttt_initial_context_table_path", protocol / "active35.context_table.json",
                "--ttt_context_table_path", protocol / "active35.context_table.json",
                "--ttt_context_active_values", values["ACTIVE_FRICTIONS"],
                "--sample_indices", values[arm.upper() + "_SUPPORTS"],
                "--output_path", arm_out / "raw/support",
                "--comparison_output_path", arm_out / "support_comparisons",
                "--ttt_context_trajectory_path", arm_out / "context_trajectory.jsonl",
                "--ttt_transfer_targets_by_source", values[arm.upper() + "_TRANSFER_MAP"],
                "--ttt_transfer_output_path", arm_out / "transfer/raw",
                "--ttt_transfer_plan_output_path", arm_out / "transfer/transfer_plan.json",
                "--ttt_transfer_skip_existing", "--resume_context_trajectory",
                "--stage2_inner_steps", 40, "--stage2_inner_lr", 3.0,
                "--stage2_inner_lr_schedule", "3.0:10,1.5:10,0.5:10,0.15:10",
                "--stage2_inner_grad_clip", 1.0, "--stage2_context_reg_weight", 0.001,
                "--stage2_context_clamp_min", 0, "--stage2_context_clamp_max", 1,
            )
        (out / ".raw_complete").touch()
    replay = ROOT / "scripts/evaluation/replay_fixed_actions_evaluation.py"
    args = ["--output-dir", out, "--reference-dir", REFERENCE,
            "--checkpoint", plan["checkpoint"], "--table", plan["table"], "--seed", SEED]
    command(PYTHON, replay, "index", *args)
    if not (out / ".metrics_complete").exists():
        command(PYTHON, ROOT / "scripts/evaluation/evaluate_event80_benchmark.py",
                "--config", protocol / "evaluation_config.yaml")
        (out / ".metrics_complete").touch()
    command(PYTHON, replay, "finish", *args)


def run(args):
    partition = os.environ.get("SLURM_JOB_PARTITION")
    if partition != "yejin-lo" and not (partition == "yejin" and args.allow_high_priority):
        raise RuntimeError("Inference and LPIPS require yejin-lo, or yejin with --allow-high-priority.")
    out = resolve(args.output_dir)
    if (out / ".evaluation_complete").exists():
        print(f"[complete_reuse] {out}", flush=True)
        return
    plan = json.loads((out / "launch_plan.json").read_text())
    command("nvidia-smi", "-L")
    command("df", "-h", "/tmp")
    publish(out / "slurm_job_id.txt", os.environ["SLURM_JOB_ID"] + "\n")
    if (out / ".raw_complete").exists():
        wan = checkpoint = dino = extracted = None
    else:
        wan, checkpoint, dino, extracted = stage_models(plan)
    if plan["method"] == "random":
        run_random(plan, wan, checkpoint)
    else:
        run_baseline(plan, wan, checkpoint, dino, extracted)
    write_json(out / ".evaluation_complete", {"method": plan["method"], "time": time.time(),
                                             "checkpoint": plan["checkpoint"], "environments": 10, "queries": 90})
    print(f"[evaluation_complete] {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=tuple(SLUGS))
    parser.add_argument("--checkpoint")
    parser.add_argument("--table")
    parser.add_argument("--train-config")
    parser.add_argument("--allow-high-priority", action="store_true",
                        help="Explicitly allow a run on the yejin partition.")
    args = parser.parse_args()
    if args.phase == "prepare":
        if not all((args.method, args.checkpoint, args.train_config)):
            parser.error("prepare requires --method, --checkpoint and --train-config")
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
