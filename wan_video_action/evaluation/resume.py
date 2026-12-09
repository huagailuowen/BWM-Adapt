"""Scoped restart guards for fixed-actions video evaluation artifacts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np


def video_complete(path, *, frames=41, height=224, width=224):
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        count = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image is None or image.shape != (height, width, 3):
                return False
            count += 1
            if count > frames:
                return False
        return count == frames
    finally:
        capture.release()


def atomic_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial-{os.getpid()}")
    try:
        with temporary.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def completed_context_trajectories(rows, expected_steps, *, context_dim=None):
    grouped = {}
    for row in rows:
        if row.get("sample_index") is None:
            raise ValueError("A context checkpoint row is missing sample_index")
        grouped.setdefault(int(row["sample_index"]), []).append(row)
    completed = {}
    for sample, history in grouped.items():
        history = sorted(history, key=lambda row: int(row["inner_step"]))
        if not history or int(history[-1]["inner_step"]) != expected_steps:
            continue
        for row in history:
            vector = np.asarray(row["context_flat"], dtype=float).reshape(-1)
            if not np.isfinite(vector).all() or (context_dim is not None and vector.size != context_dim):
                raise ValueError(f"Invalid saved context for sample={sample}")
        completed[sample] = history
    return completed


def recover_jsonl(path, scope):
    path = Path(path)
    rows, backups = [], []
    if not path.is_file():
        return rows, backups
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if any(later.strip() for later in lines[index+1:]):
                raise ValueError(f"Corrupt middle row in {path}; not silently discarding data")
            backup = Path(scope) / ".resume_quarantine" / f"{time.time_ns()}_torn_{path.name}"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            backups.append(str(backup))
            atomic_jsonl(path, rows)
            break
    return rows, backups


def guard_evaluation_root(root):
    """Invalidate downstream flags if this evaluation has missing/bad raw data."""
    root = Path(root)
    manifest_path = root / "protocol/experiment.json"
    if not manifest_path.is_file():
        return {"ready": False, "quarantined": []}
    manifest = json.loads(manifest_path.read_text())
    moved = []
    scopes = [root / "raw/initial_z"]
    for arm in manifest["arms"]:
        scopes += [root / "arms" / arm / "raw/support", root / "arms" / arm / "transfer/raw"]
    for scope in scopes:
        candidates = list(scope.glob("sample*.mp4")) + list(scope.glob("source*/sample*.mp4"))
        candidates += list(scope.glob(".sample*.mp4")) + list(scope.glob("source*/.sample*.mp4"))
        for path in candidates:
            if ".partial" in path.name or not video_complete(path):
                moved.append(quarantine(path, scope, "incomplete_video"))
    for arm in manifest["arms"]:
        folder = root / "arms" / arm
        trajectory = folder / "context_trajectory.jsonl"
        rows, backups = recover_jsonl(trajectory, folder)
        moved.extend(backups)
        completed = completed_context_trajectories(rows, int(manifest.get("inner_steps",40)), context_dim=32)
        for path in list((folder / "raw/support").glob("sample*.mp4")):
            match = re.match(r"sample(\d+)", path.name)
            if match and int(match.group(1)) not in completed:
                moved.append(quarantine(path, folder, "missing_completed_z"))
        for directory in list((folder / "transfer/raw").glob("source*")):
            match = re.match(r"source(\d+)_", directory.name)
            if directory.is_dir() and match and int(match.group(1)) not in completed:
                moved.append(quarantine(directory, folder, "missing_completed_z"))
    metadata_path = root / "protocol/evaluation_metadata.jsonl"
    rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
    missing = []
    for environment in manifest["environments"]:
        for index in environment["all_indices"]:
            row = rows[index]
            name = (f"sample{index:04d}_episode{int(row['episode_index']):06d}_"
                    f"frames{int(row['start_frame']):04d}-{int(row['end_frame']):04d}.mp4")
            paths = [root / "raw/initial_z" / name]
            for arm in manifest["arms"]:
                source = environment["supports"][arm]
                folder = root / "arms" / arm
                paths.append(folder / "raw/support" / name if index == source else
                    folder / "transfer/raw" / f"source{source:04d}_mu{float(row['friction_mu']):.6f}" / name)
            missing.extend(str(path) for path in paths if not path.is_file())
    if moved or missing:
        for name in (".raw_complete", ".metrics_complete", ".evaluation_complete"):
            marker = root / name
            if marker.exists():
                moved.append(quarantine(marker, root, "invalidated_flag"))
    result = {"ready": not missing, "missing_raw_count": len(missing), "quarantined": moved}
    print("[resume_inventory] " + json.dumps(result), flush=True)
    return result


def quarantine(path, scope, reason):
    path, scope = Path(path), Path(scope)
    destination = scope / ".resume_quarantine" / f"{time.time_ns()}_{reason}_{path.name}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path, destination)
    return str(destination)


def _fingerprint(path):
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def guard_inference(args):
    """Keep complete videos; quarantine unproven state and regenerate only it.

    Called before model loading. Scope is exactly this invocation's output and
    transfer directories, never datasets, model caches or training checkpoints.
    """
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    keys = ("seed", "sample_indices", "num_frames", "num_history_frames", "height", "width",
            "fps", "num_inference_steps", "cfg_scale", "mixed_precision", "physical_context_override",
            "ttt_adapt_scope", "ttt_context_fp32", "stage2_inner_steps", "stage2_inner_lr",
            "stage2_inner_lr_schedule", "stage2_inner_grad_clip", "stage2_context_reg_weight",
            "stage2_context_clamp_min", "stage2_context_clamp_max", "ttt_context_active_values",
            "ttt_transfer_targets_by_source")
    identity = {key: getattr(args, key, None) for key in keys}
    for key in ("config", "dataset_metadata_path", "action_stat_path",
                "ttt_initial_context_table_path", "ttt_context_table_path"):
        identity[key] = _fingerprint(getattr(args, key, None))
    checkpoint = getattr(args, "ckpt_path", None)
    if checkpoint:
        checkpoint = Path(checkpoint)
        identity["checkpoint"] = {"name": checkpoint.name, "bytes": checkpoint.stat().st_size}
    receipt = output / ".resume_identity.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError(f"Refusing to mix different evaluation settings in {output}; use a new directory")
    preserved, moved = 0, []
    scopes = [output]
    transfer_raw = getattr(args, "ttt_transfer_output_path", None)
    if transfer_raw:
        scopes.append(Path(transfer_raw))
    for scope in scopes:
        if not scope.exists():
            continue
        candidates = list(scope.glob("sample*.mp4"))
        candidates += list(scope.glob("source*/sample*.mp4"))
        candidates += list(scope.glob(".sample*.mp4"))
        candidates += list(scope.glob("source*/.sample*.mp4"))
        for path in candidates:
            if ".partial" in path.name or not video_complete(path):
                moved.append(quarantine(path, scope, "incomplete_video"))
            else:
                preserved += 1
    trajectory_raw = getattr(args, "ttt_context_trajectory_path", None)
    completed = {}
    if getattr(args, "resume_context_trajectory", False):
        trajectory = Path(trajectory_raw) if trajectory_raw else output.parent / "context_trajectory.jsonl"
        rows = []
        if trajectory.exists():
            rows, backups = recover_jsonl(trajectory, output)
            moved.extend(backups)
            expected = int(args.stage2_inner_steps)
            if getattr(args, "stage2_inner_lr_schedule", None):
                expected = sum(int(part.split(":")[1]) for part in args.stage2_inner_lr_schedule.split(","))
            completed = completed_context_trajectories(rows, expected,
                context_dim=int(getattr(args, "physical_context_dim", 32)))
        # A valid video without its completed Z is not reusable for paired
        # transfer: otherwise old-Z and newly optimized-Z predictions can mix.
        for path in list(output.glob("sample*.mp4")):
            match = re.match(r"sample(\d+)", path.name)
            if match and int(match.group(1)) not in completed:
                moved.append(quarantine(path, output, "missing_completed_z"))
        if transfer_raw:
            scope = Path(transfer_raw)
            for directory in list(scope.glob("source*")):
                match = re.match(r"source(\d+)_", directory.name)
                if directory.is_dir() and match and int(match.group(1)) not in completed:
                    moved.append(quarantine(directory, scope, "missing_completed_z"))
        _, backups = recover_jsonl(output.parent / "results.jsonl", output)
        moved.extend(backups)
        transfer_plan = getattr(args, "ttt_transfer_plan_output_path", None)
        if transfer_plan and Path(transfer_plan).is_file():
            try:
                json.loads(Path(transfer_plan).read_text())
            except json.JSONDecodeError:
                moved.append(quarantine(transfer_plan, output, "incomplete_transfer_plan"))
    temporary = receipt.with_name(f".{receipt.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(identity, indent=2, sort_keys=True))
    os.replace(temporary, receipt)
    result = {"preserved_complete_videos": preserved, "completed_contexts": sorted(completed),
              "quarantined": moved, "output": str(output)}
    with (output / ".resume_history.jsonl").open("a") as handle:
        handle.write(json.dumps(dict(timestamp=time.time(), **result)) + "\n")
    print("[resume_guard] " + json.dumps(result), flush=True)
    return result
