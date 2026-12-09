#!/usr/bin/env python3
"""Read-only evaluation of the completed tilt transfer videos."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate_event80_benchmark import evaluate_prediction
from wan_video_action.evaluation.event80_pushbox import Event80TrackerConfig, track_event80_block
from wan_video_action.evaluation.io import read_video_frames, write_json_atomic, write_jsonl_atomic
from wan_video_action.metrics.global_video import frame_psnr

FIELDS = (
    "centroid_ade_px", "centroid_fde_px", "centroid_prediction_missing_rate",
    "psnr_main", "psnr_wrist", "psnr_multiview", "ssim_multiview",
    "object_roi_psnr", "object_mask_iou", "gt_visible_fraction", "pred_visible_fraction",
)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prediction_paths(root, row, environment):
    index = int(row["episode_index"])
    name = f"sample{index:04d}_episode{index:06d}_frames0065-0105.mp4"
    source = int(environment["support_indices"][0])
    after = root / "raw/stage2_support" if index == source else root / "transfer/raw" / f"source{source:04d}_mu{row['friction_mu']:.6f}"
    return root / "raw/initial_z" / name, after / name


def evaluate_one(task):
    root_raw, dataset_raw, metadata, environment = task
    root, dataset = Path(root_raw), Path(dataset_raw)
    index = int(metadata["episode_index"])
    gt_main = read_video_frames(dataset / metadata["video"][0], 65, 41)
    gt_wrist = read_video_frames(dataset / metadata["video"][1], 65, 41)
    if len(gt_main) != 41 or len(gt_wrist) != 41:
        raise ValueError(f"Incomplete GT sample={index}.")
    tracker_config = Event80TrackerConfig()
    gt_track = track_event80_block(gt_main, tracker_config)
    truth = {"main": gt_main, "wrist": gt_wrist, "centers": gt_track.centers, "paths": metadata["video"], "start_frame": 65}
    benchmark_environment = {**environment, "mu_index": environment["group_id"], "friction_mu": environment["equivalent_friction_mu"]}
    region = np.any(gt_track.masks[gt_track.visible], axis=0) if np.any(gt_track.visible) else np.ones(gt_main.shape[1:3], dtype=bool)
    ys, xs = np.where(region)
    y0, y1 = max(0, int(ys.min()) - 12), min(224, int(ys.max()) + 13)
    x0, x1 = max(0, int(xs.min()) - 12), min(224, int(xs.max()) + 13)
    rows, frames = [], []
    for method, path in zip(("initial_z", "ttt"), prediction_paths(root, metadata, environment)):
        captured = {}
        def tracker(video, config):
            captured["track"] = track_event80_block(video, config)
            return captured["track"]
        result, _ = evaluate_prediction(
            method=method, environment=benchmark_environment, sample_index=index,
            metadata=metadata, ground_truth=truth, prediction_path=path,
            tracker=tracker, tracker_config=tracker_config, terminal_window=5,
            future_start=1, lpips_evaluator=None, lpips_batch_size=8,
        )
        predicted = read_video_frames(path, 0, 41)[:, :, :224]
        if len(predicted) != 41:
            raise ValueError(f"Incomplete prediction sample={index} method={method}.")
        pred_track = captured["track"]
        visible_frames = np.flatnonzero(gt_track.visible & (np.arange(41) > 0))
        ious = []
        for frame in visible_frames:
            union = np.count_nonzero(gt_track.masks[frame] | pred_track.masks[frame])
            ious.append(np.count_nonzero(gt_track.masks[frame] & pred_track.masks[frame]) / max(union, 1))
        result.update({
            "group_id": int(environment["group_id"]), "domain": environment["domain"],
            "split": "support" if index == environment["support_indices"][0] else "query",
            "support_index": int(environment["support_indices"][0]),
            "support_displacement_px": environment["support_displacement_px"],
            "support_in_band": environment["selection_reason"] == "within_target_band_closest_to_midpoint",
            "tilt_angle_deg": environment["tilt_angle_deg"],
            "object_roi_psnr": float(np.mean(frame_psnr(
                gt_main[1:, y0:y1, x0:x1].astype(np.float32) / 255,
                predicted[1:, y0:y1, x0:x1].astype(np.float32) / 255,
            ))),
            "object_mask_iou": float(np.mean(ious)) if ious else None,
            "gt_visible_fraction": float(np.mean(gt_track.visible[1:])),
            "pred_visible_fraction": float(np.mean(pred_track.visible[1:])),
        })
        rows.append(result)
        for frame in range(1, 41):
            gt_center, pred_center = gt_track.centers[frame], pred_track.centers[frame]
            frames.append({
                "sample_index": index, "method": method, "window_frame": frame,
                "gt_x": float(gt_center[0]) if np.isfinite(gt_center[0]) else None,
                "gt_y": float(gt_center[1]) if np.isfinite(gt_center[1]) else None,
                "pred_x": float(pred_center[0]) if np.isfinite(pred_center[0]) else None,
                "pred_y": float(pred_center[1]) if np.isfinite(pred_center[1]) else None,
                "gt_visible": bool(gt_track.visible[frame]), "pred_visible": bool(pred_track.visible[frame]),
            })
    return rows, frames


def means(rows):
    return {field: float(np.mean([row[field] for row in rows if row.get(field) is not None])) for field in FIELDS}


def summarize(rows):
    grouped = {method: [row for row in rows if row["method"] == method] for method in ("initial_z", "ttt")}
    initial = {row["sample_index"]: row for row in grouped["initial_z"]}
    adapted = {row["sample_index"]: row for row in grouped["ttt"]}
    if set(initial) != set(adapted):
        raise ValueError("Initial/TTT paired query sets differ.")
    before, after = means(grouped["initial_z"]), means(grouped["ttt"])
    return {
        "case_count": len(initial), "initial_z": before, "ttt": after,
        "centroid_ade_improvement_percent": 100 * (before["centroid_ade_px"] - after["centroid_ade_px"]) / max(before["centroid_ade_px"], 1e-12),
        "cases_with_better_ade": sum(adapted[index]["centroid_ade_px"] < row["centroid_ade_px"] for index, row in initial.items()),
    }


def contact_sheets(root, dataset, rows, environments, output):
    for gid in (0, 7, 14):
        environment = next(item for item in environments if item["group_id"] == gid)
        candidates = environment["support_indices"] + environment["query_indices"]
        index = next(index for index in candidates if int(rows[index]["action_id"]) == 6)
        row = rows[index]
        before, after = prediction_paths(root, row, environment)
        videos = [read_video_frames(dataset / row["video"][0], 65, 41), read_video_frames(before, 0, 41)[:, :, :224], read_video_frames(after, 0, 41)[:, :, :224]]
        sheet = Image.new("RGB", (5 * 224, 3 * 250 + 50), "#fbfaf6")
        draw = ImageDraw.Draw(sheet)
        split = "support" if index in environment["support_indices"] else "query"
        draw.text((12, 12), f"env {gid:02d} | mu_eq={environment['equivalent_friction_mu']:.3f} | {split} action=6 (A=0.32)", fill="black")
        for method_id, (label, video) in enumerate(zip(("GT", "Initial Z", "TTT"), videos)):
            for column, frame in enumerate((0, 10, 20, 30, 40)):
                x, y = column * 224, 50 + method_id * 250
                sheet.paste(Image.fromarray(video[frame]), (x, y + 23))
                draw.text((x + 4, y + 4), f"{label} | frame {65+frame}", fill="black")
        path = output / f"contact_env{gid:02d}_action6.png"
        sheet.save(path)
        print(f"[contact_sheet] {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.inference_root
    manifest = json.loads((root / "protocol/support_query_manifest.json").read_text())
    dataset = Path(manifest["dataset_root"])
    rows = read_jsonl(root / "protocol/evaluation_metadata.jsonl")
    output = root / "assessment"
    output.mkdir(exist_ok=True)
    contact_sheets(root, dataset, rows, manifest["environments"], output)
    tasks = [(str(root), str(dataset), rows[index], environment) for environment in manifest["environments"] for index in environment["support_indices"] + environment["query_indices"]]
    results, frames = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_one, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), start=1):
            case_rows, case_frames = future.result()
            results.extend(case_rows)
            frames.extend(case_frames)
            if number % 15 == 0:
                print(f"[evaluate] completed={number}/{len(tasks)}", flush=True)
    results.sort(key=lambda row: (row["sample_index"], row["method"]))
    write_jsonl_atomic(output / "per_case.jsonl", results)
    write_jsonl_atomic(output / "per_frame_centers.jsonl", frames)
    queries = [row for row in results if row["split"] == "query"]
    summary = {
        "primary_metric": "Event80 per-frame centroid ADE, excluding known first frame; missing prediction receives image-diagonal penalty",
        "protocol": "K=1 support, nine disjoint query actions; no support in query metrics",
        "all_queries": summarize(queries),
        "tilted_queries": summarize([row for row in queries if row["domain"] == "ood_tilt"]),
        "flat_controls": summarize([row for row in queries if row["domain"] == "flat_control"]),
        "in_band_support_queries": summarize([row for row in queries if row["support_in_band"]]),
        "support_only_diagnostic": summarize([row for row in results if row["split"] == "support"]),
        "excluded_gt_frames_per_method": {method: sum(row["object_excluded_gt_frames"] for row in queries if row["method"] == method) for method in ("initial_z", "ttt")},
        "per_environment": {str(gid): summarize([row for row in queries if row["group_id"] == gid]) for gid in range(15)},
    }
    write_json_atomic(output / "summary.json", summary)
    with (output / "per_environment.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group_id", "mu_equivalent", "domain", "initial_ade_px", "ttt_ade_px", "ade_improvement_percent", "better_queries"])
        writer.writeheader()
        for environment in manifest["environments"]:
            gid = environment["group_id"]
            result = summary["per_environment"][str(gid)]
            writer.writerow({"group_id": gid, "mu_equivalent": environment["equivalent_friction_mu"], "domain": environment["domain"], "initial_ade_px": result["initial_z"]["centroid_ade_px"], "ttt_ade_px": result["ttt"]["centroid_ade_px"], "ade_improvement_percent": result["centroid_ade_improvement_percent"], "better_queries": result["cases_with_better_ade"]})
    print(json.dumps({key: value for key, value in summary.items() if key != "per_environment"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
