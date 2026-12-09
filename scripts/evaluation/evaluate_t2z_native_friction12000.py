#!/usr/bin/env python3
"""Run the real T2-z simulator/model entrypoint, then the frozen BWM scorer."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import yaml

BWM = Path(__file__).resolve().parents[2]
T2Z = BWM.parent / "T2-z"
REFERENCE = BWM / "outputs/infer_fixed_actions_main120_step12000_standard_id5_ood5"
TABLE = BWM / "outputs/uploads/friction_step12000_release_20261117/step-12000.context_table.json"
OUTPUT = BWM / "outputs/infer_t2z_native_friction_step12000_mean35_id5_ood5_20261117"
SIM_ROOT = BWM.parents[1] / "envs/t2z_friction_repro_20261117/repos/TTT4dynamics"
DECODED_FIRST_SHA = "56a1475a0ae521be7bab168a55405349a0c267f962f10d555a81dac24ed72c8d"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol"
    protocol.mkdir(exist_ok=True)
    manifest = json.loads((REFERENCE / "protocol/primary_manifest.json").read_text())
    table = json.loads(TABLE.read_text())
    records = table["records"]
    if len(records) != 35 or any(set(row) != {"friction_mu", "context"} for row in records):
        raise ValueError("Use exactly the public 35 trained Z/mu pairs and no other fields")
    vectors = np.asarray([row["context"] for row in records], dtype=np.float64).reshape(len(records), -1)
    if vectors.shape != (35, 32) or not np.isfinite(vectors).all():
        raise ValueError("Invalid released 35x32 latent table")
    expected_ids = [0, 20, 40, 59, 79, 1, 19, 37, 60, 78]
    if [row["mu_index"] for row in manifest["environments"]] != expected_ids:
        raise ValueError("The reference is not the original frozen ID5/OOD5 protocol")
    identity = {
        "version": 1, "checkpoint_step": 12000, "seed": 20260708,
        "table_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((REFERENCE / "protocol/primary_manifest.json").read_bytes()).hexdigest(),
        "initialization": "mean_of_all_35_public_trained_latents",
        "query_ground_truth_source": "new_native_simulator_execution",
        "reference_videos_used_as_simulation_inputs": False,
    }
    identity_path = protocol / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Refusing to reuse an output directory with another experiment identity")
    save(identity_path, identity)
    save(protocol / "context_table.json", table)
    save(protocol / "initial_context_mean35.json", {
        "trained_count": 35, "context_dim": 32, "context": vectors.mean(axis=0).tolist(),
        "initialization": identity["initialization"],
    })
    save(protocol / "primary_manifest.json", manifest)
    cases = []
    for environment in manifest["environments"]:
        support = environment["support_indices"]
        if len(support) != 1 or len(environment["query_indices"]) != 9:
            raise ValueError("Expected one frozen support and nine disjoint queries")
        cases.append({
            "case_id": f"{environment['domain']}_{environment['environment_id']}",
            "friction_mu": environment["friction_mu"], "reference_action_index": 0,
            "seed": 20260708, "prediction_seed": 20260708,
            "support_actions": [int(support[0]) % 10],
        })
    (protocol / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cases))
    inference = yaml.safe_load((T2Z / "configs/inference/sim_pushbox_friction.yaml").read_text())
    ours = inference["ours"]
    if (ours["stage2_inner_steps"] != 40 or
            ours["stage2_inner_lr_schedule"] != "3.0:10,1.5:10,0.5:10,0.15:10" or
            not ours["ttt_context_fp32"] or ours["num_inference_steps"] != 25):
        raise ValueError("Native TTT defaults differ from the frozen 12000-step protocol")
    save(protocol / "native_inference_settings.json", ours)
    return manifest, cases


def video_frames(path, require_canonical_first=False):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        if not cap.isOpened():
            return None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (224, 224, 3):
                return None
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(frames) > 41:
                return None
    finally:
        cap.release()
    if len(frames) != 41:
        return None
    frames = np.stack(frames)
    if require_canonical_first:
        first = hashlib.sha256(frames[0].tobytes()).hexdigest()
        if first != DECODED_FIRST_SHA:
            return None
    return frames


def predictions(run_root, required):
    candidates = {}

    def add(index, value, relative):
        try:
            index = int(index)
        except (TypeError, ValueError):
            return
        if not 0 <= index < 10 or not isinstance(value, str) or not value.endswith(".mp4"):
            return
        for path in [Path(value), relative / value, run_root / value]:
            if path.is_file():
                candidates.setdefault(index, set()).add(path.resolve())
                break

    def visit(value, relative):
        if isinstance(value, dict):
            index = value.get("action_index", value.get("action_id", value.get("candidate_index")))
            if index is None and isinstance(value.get("candidate"), dict):
                index = value["candidate"].get("index")
            for key, child in value.items():
                if "pred" in key.lower():
                    add(index, child, relative)
                if isinstance(child, (dict, list)):
                    visit(child, relative)
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, (dict, list)):
                    visit(child, relative)

    for path in run_root.rglob("*.json"):
        try:
            visit(json.loads(path.read_text()), path.parent)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    for path in run_root.rglob("*.mp4"):
        relative = str(path.relative_to(run_root)).lower()
        if "pred" not in relative or any(s in relative for s in ["support", "actual", "comparison", "ground_truth"]):
            continue
        matches = re.findall(r"(?:action|candidate)[_-]?0*(\d+)", relative)
        if matches:
            add(int(matches[-1]), str(path), run_root)
    result = {}
    for index, paths in candidates.items():
        arrays = []
        for path in sorted(paths):
            array = video_frames(path)
            if array is not None:
                arrays.append((path, array))
        if not arrays:
            continue
        first_path, first = arrays[0]
        if any(not np.array_equal(first, array) for _, array in arrays[1:]):
            raise ValueError(f"Target-specific prediction differences for action {index}: {paths}")
        result[index] = first_path
    missing = sorted(set(required) - result.keys())
    if missing:
        raise RuntimeError(f"Missing valid native query predictions {missing} under {run_root}")
    return result


def infer_case(args, case, environment):
    directory = args.output / "native_runs" / case["case_id"]
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "cli_completed.json"
    if marker.exists():
        run_root = Path(json.loads(marker.read_text())["run_root"])
    else:
        attempt = 1
        while ((directory / f"attempt{attempt:03d}").exists() or
               (directory / f"attempt{attempt:03d}.out").exists() or
               (directory / f"attempt{attempt:03d}.err").exists()):
            attempt += 1
        run_root = directory / f"attempt{attempt:03d}"
        case_path = directory / "case.json"
        save(case_path, case)
        command = [
            sys.executable, "-m", "wan_video_action.evaluation.sim_action_selection",
            "--task", "friction", "--method", "ours", "--checkpoint", str(args.checkpoint),
            "--context-table", str(args.output / "protocol/context_table.json"),
            "--case", str(case_path), "--target", "all", "--seed", "20260708",
            "--source-root", str(args.source_root), "--simulator-python", str(args.simulator_python),
            "--model-python", sys.executable, "--model-paths", str(args.model_paths),
            "--base-checkpoint", str(args.checkpoint),
            "--action-stats", str(T2Z / "assets/fair_friction_2026-11-17_hai-machine/action_stats.json"),
            "--save-predictions", "--require-exact-conditioning", "--worker-timeout", "3600",
            "--output", str(run_root),
        ]
        print(f"[native inference] {case['case_id']} starting at mean of 35 Z", flush=True)
        with (directory / f"attempt{attempt:03d}.out").open("w") as out, \
             (directory / f"attempt{attempt:03d}.err").open("w") as err:
            subprocess.run(command, cwd=T2Z, stdout=out, stderr=err, check=True)
        save(marker, {"run_root": str(run_root), "finished_at": utc(), "case": case})
    needed = [int(index) % 10 for index in environment["query_indices"]]
    return predictions(run_root, needed)


def rpc_client():
    path = T2Z / "wan_video_action/evaluation/sim_action_selection/core/rpc.py"
    spec = importlib.util.spec_from_file_location("t2z_native_eval_rpc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WorkerClient


def save_mjpeg(path, views):
    import imageio_ffmpeg
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    temporary = path.with_suffix(".partial.mkv")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "image2pipe", "-vcodec", "mjpeg", "-r", "20", "-i", "pipe:0",
               "-an", "-c:v", "copy", "-f", "matroska", str(temporary)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for rgb in views:
            packet = io.BytesIO()
            Image.fromarray(rgb, "RGB").save(packet, format="JPEG", quality=90,
                                             subsampling=2, optimize=False, progressive=False)
            process.stdin.write(packet.getvalue())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Native MJPEG muxing failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if video_frames(temporary, require_canonical_first=True) is None:
        raise RuntimeError(f"Native GT is not the exact 41-frame independent-JPEG window: {temporary}")
    temporary.replace(path)


def native_ground_truth(args, case, action_id):
    directory = args.output / "native_ground_truth" / case["case_id"]
    directory.mkdir(parents=True, exist_ok=True)
    video = directory / f"action{action_id:02d}.mkv"
    actions = directory / f"action{action_id:02d}.npy"
    receipt = directory / f"action{action_id:02d}.json"
    if video.exists() and actions.exists() and receipt.exists():
        if video_frames(video, require_canonical_first=True) is not None:
            return video, actions
    config = json.loads((T2Z / "wan_video_action/evaluation/sim_action_selection/tasks/friction/config.json").read_text())
    client = rpc_client()(args.simulator_python, "simulator",
                          {"task": "friction", "config": config, "case": case,
                           "source_root": str(args.source_root)},
                          directory / f"action{action_id:02d}.worker.log", timeout=1200)
    try:
        paused = client.call("prepare")
        if int(paused["frame_index"]) != 65:
            raise ValueError("Native query did not begin at frame 65")
        executed = client.call("execute", action_id)
        if executed["conditioning_max_abs_error"] != 0:
            raise ValueError("Executed actions differ from the actual candidate conditioning")
        if not np.array_equal(executed["native_frame_indices"], np.arange(65, 106)):
            raise ValueError("Native simulator changed the frame window")
        frames = np.asarray(executed["views"])
        if frames.shape != (41, 1, 224, 224, 3) or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected native query shape: {frames.shape}")
        save_mjpeg(video, frames[:, 0])
        np.save(actions, np.asarray(executed["actions"], dtype=np.float32))
        save(receipt, {"finished_at": utc(), "case": case, "action_id": action_id,
                       "native_frame_indices": executed["native_frame_indices"].tolist(),
                       "conditioning_max_abs_error": 0.0, "reference_video_used": False,
                       "paused_fingerprint": paused["fingerprint"]})
    finally:
        client.close()
    print(f"[native GT] {case['case_id']} action={action_id}", flush=True)
    return video, actions


def score(args, manifest, gt_paths, prediction_paths):
    protocol = args.output / "protocol"
    rows = [json.loads(line) for line in
            (REFERENCE / "protocol/evaluation_metadata.jsonl").read_text().splitlines() if line.strip()]
    method = args.output / "methods/native_t2z"
    destination = method / "predictions"
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (video, actions) in gt_paths.items():
        rows[index].update(video=[str(video)], action=str(actions), start_frame=0,
                           end_frame=40, total_frames=41, valid_frames=41, length=41)
    for index, source in prediction_paths.items():
        link = destination / f"sample{index:04d}_prediction.mp4"
        if link.is_symlink() and link.resolve() != source.resolve():
            raise ValueError(f"Refusing to overwrite another prediction link: {link}")
        if not link.exists():
            link.symlink_to(source)
        results.append({"sample_index": index, "sample_idx": index, "query_index": index,
                        "prediction_path": str(link), "output_video": str(link)})
    (method / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    metadata_path = protocol / "native_evaluation_metadata.jsonl"
    metadata_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = yaml.safe_load((REFERENCE / "protocol/evaluation_config.yaml").read_text())
    config.update(benchmark_root=str(args.output),
                  protocol_path=str(protocol / "primary_manifest.json"),
                  metadata_path=str(metadata_path), dataset_root=str(args.output),
                  output_root=str(args.output / "assessment"),
                  methods={"native_t2z": "methods/native_t2z"})
    evaluation = protocol / "native_evaluation_config.yaml"
    evaluation.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([sys.executable, "scripts/evaluation/evaluate_event80_benchmark.py",
                    "--config", str(evaluation)], cwd=BWM, check=True)
    save(args.output / "completed.json", {"finished_at": utc(), "case_count": 10,
         "query_count": len(prediction_paths), "native_gt_count": len(gt_paths),
         "initial_context": "mean_of_all_35_trained_latents", "checkpoint_step": 12000})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-paths", type=Path)
    parser.add_argument("--source-root", type=Path, default=SIM_ROOT)
    parser.add_argument("--simulator-python", type=Path, default=SIM_ROOT / ".venv/bin/python")
    args = parser.parse_args()
    args.output = args.output.resolve()
    manifest, cases = prepare(args.output)
    if args.prepare_only:
        print(json.dumps({"output": str(args.output), "id": 5, "ood": 5,
                          "trained_latents": 35, "initialization": "mean", "query_count": 90}))
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Real rendering/model evaluation requires a GPU allocation")
    if args.checkpoint is None or args.model_paths is None:
        raise ValueError("Supply the staged full checkpoint and official WAN bundle")
    gt_paths, prediction_paths = {}, {}
    for environment, case in zip(manifest["environments"], cases):
        predicted = infer_case(args, case, environment)
        for index in environment["query_indices"]:
            prediction_paths[int(index)] = predicted[int(index) % 10]
        for index in environment["support_indices"] + environment["query_indices"]:
            gt_paths[int(index)] = native_ground_truth(args, case, int(index) % 10)
        save(args.output / "progress.json", {"updated_at": utc(), "last_case": case["case_id"],
             "completed_native_gt": len(gt_paths), "completed_query_predictions": len(prediction_paths)})
    score(args, manifest, gt_paths, prediction_paths)


if __name__ == "__main__":
    main()
