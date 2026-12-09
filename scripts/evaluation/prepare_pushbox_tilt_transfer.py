#!/usr/bin/env python3
"""Prepare/finish zero-shot Event80 friction-model transfer to tilted gravity."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from select_event80_informative_support import _choose_candidate, _measure_candidate
from wan_video_action.evaluation.io import write_json_atomic, write_jsonl_atomic

REFERENCE_META = ROOT / "data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl"
REFERENCE_TABLE = ROOT / "outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json"
REFERENCE_CONFIG = ROOT / "tmp/run_configs/curc32r65ib2-nc015_88823.yaml"
ACTIVE_MANIFEST = ROOT / "configs/methods/event80/manifests/ours_88823_step7272_active35.yaml"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prepare(args):
    destination = args.output_dir
    if (destination / "protocol/support_query_manifest.json").is_file():
        print(f"[reuse_protocol] {destination}", flush=True)
        return
    source = sorted(read_jsonl(args.dataset_root / "meta/push_box_episode_metadata.jsonl"), key=lambda row: int(row["episode_index"]))
    if len(source) != 150 or [int(row["episode_index"]) for row in source] != list(range(150)):
        raise ValueError("Expected 150 tilt episodes in original contiguous episode order.")
    reference = read_jsonl(REFERENCE_META)
    prompt = reference[0]["prompt"]
    rows = []
    grouped = {}
    for index, row in enumerate(source):
        gid = int(row["group_id"] if "group_id" in row else row["environment_id"])
        mu_eq = float(row["equivalent_friction_mu"])
        theta = float(row["tilt_angle_deg"])
        item = {
            "sample_id": f"tilt:ep{index:06d}:frames0065-0105", "episode_index": index,
            "video": [f"videos/chunk-{index // 1000:03d}/{view}/episode_{index:06d}.mp4"
                      for view in ("observation.images.image", "observation.images.wrist_image")],
            "action": f"data/chunk-000/episode_{index:06d}.parquet",
            "start_frame": 65, "end_frame": 105, "length": 41, "total_frames": int(row["length"]),
            "valid_frames": 41, "pad_short": False, "chunk_type": "push_65_105",
            "source_split": "pushbox_tilt_transfer", "prompt": prompt,
            "environment_id": f"tilt_env{gid:02d}", "context_group_id": gid, "mu_index": gid,
            "friction_mu": mu_eq, "equivalent_friction_mu": mu_eq,
            "base_friction_mu": float(row["base_friction_mu"]), "tilt_angle_deg": theta,
            "gravity_vector_mps2": row["gravity_vector_mps2"],
            "action_id": int(row["action_id"]), "action_amplitude": float(row["A"]),
            "push_action_peak_x": float(row["A"]),
            "release_frame": int(row["release_frame"] if "release_frame" in row else row["stop_frame"]),
            "evaluation_domain": "flat_control" if abs(theta) < 1e-6 else "ood_tilt",
        }
        for relative in item["video"] + [item["action"]]:
            if not (args.dataset_root / relative).is_file():
                raise FileNotFoundError(relative)
        if int(item["total_frames"]) <= 105:
            raise ValueError(f"Episode too short: {index}.")
        rows.append(item)
        grouped.setdefault(gid, []).append(index)
    if set(grouped) != set(range(15)) or any(len(indices) != 10 for indices in grouped.values()):
        raise ValueError("Expected 15 environment groups with ten actions each.")
    if any(len({rows[index]["action_id"] for index in indices}) != 10 for indices in grouped.values()):
        raise ValueError("Each environment must contain ten distinct action IDs.")

    tasks = [(row, str(args.dataset_root), 5, 3) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        measured = list(executor.map(_measure_candidate, tasks))
    environments = []
    supports = []
    all_queries = []
    for gid, indices in sorted(grouped.items()):
        candidates = [measured[index] for index in indices]
        chosen, reason = _choose_candidate(candidates, 25.0, 60.0)
        support = int(chosen["sample_index"])
        support_row = rows[support]
        queries = sorted((index for index in indices if index != support), key=lambda index: rows[index]["action_id"])
        if len(queries) != 9 or any(rows[index]["action_id"] == support_row["action_id"] for index in queries):
            raise ValueError("Support action must be excluded from all nine queries.")
        supports.append(support)
        all_queries.extend(queries)
        environments.append({
            "environment_id": support_row["environment_id"], "group_id": gid,
            "domain": support_row["evaluation_domain"],
            "base_friction_mu": support_row["base_friction_mu"],
            "equivalent_friction_mu": support_row["equivalent_friction_mu"],
            "tilt_angle_deg": support_row["tilt_angle_deg"],
            "support_indices": [support], "query_indices": queries,
            "support_action_id": support_row["action_id"],
            "support_displacement_px": float(chosen["final_displacement_px"]),
            "selection_reason": reason,
        })

    protocol = destination / "protocol"
    protocol.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(protocol / "evaluation_metadata.jsonl", rows)
    write_jsonl_atomic(protocol / "support_candidates.jsonl", measured)
    write_jsonl_atomic(protocol / "support_metadata.jsonl", [rows[index] for index in supports])
    active_ids = yaml.safe_load(ACTIVE_MANIFEST.read_text())["selection"]["active_environment_ids"]
    mu_by_id = {int(row["mu_index"]): float(row["friction_mu"]) for row in reference}
    active_mus = [mu_by_id[int(index)] for index in active_ids]
    table = json.loads(REFERENCE_TABLE.read_text())
    records = [record for record in table["records"] if any(abs(float(record["friction_mu"]) - mu) < 1e-8 for mu in active_mus)]
    if len(records) != 35:
        raise ValueError(f"Expected 35 trained contexts, found {len(records)}.")
    active_table = {"num_groups": 35, "context_shape": [35, 1, 32], "records": records}
    write_json_atomic(protocol / "active35.context_table.json", active_table)
    initial = np.stack([np.asarray(record["context"], dtype=np.float64) for record in records]).mean(axis=0).reshape(-1)
    manifest = {
        "evaluation_id": "pushbox_tilt_event80_88823_step7272_k1_informative_support25_60",
        "source_checkpoint": "outputs/curc32r65ib2-nc015_88823/step-7272.safetensors",
        "dataset_root": str(args.dataset_root), "support_size": 1,
        "selection_uses_ground_truth": True, "query_state": "read_only", "support_query_disjoint": True,
        "selection_target": {"min_px": 25, "max_px": 60, "target_px": 42.5, "endpoint_frames": 5, "min_visible": 3},
        "parameter_input_policy": "No friction/tilt/gravity labels enter the world model or support loss. Equivalent mu is for diagnostics only.",
        "equivalent_friction_formula": "mu_eq = base_mu*cos(theta) - sin(theta), for +x sliding",
        "initial_context": "mean of exactly 35 active Event80 training-time Z entries",
        "active_training_environment_ids": active_ids, "active_training_frictions": active_mus,
        "inner_lr_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
        "environments": environments,
    }
    config = yaml.safe_load(REFERENCE_CONFIG.read_text())
    config["dataset"]["dataset_base_path"] = str(args.dataset_root)
    config["dataset"]["dataset_metadata_path"] = str(protocol / "evaluation_metadata.jsonl")
    config["model"]["model_paths"] = "models/Wan2.2-TI2V-5B"
    config["physical_context"]["physical_context_oracle_friction"] = False
    config["output"]["ckpt_path"] = str(ROOT / manifest["source_checkpoint"])
    config["output"]["output_path"] = str(destination / "raw/initial_z")
    (protocol / "inference_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (protocol / "indices.env").write_text(
        f"SUPPORTS={','.join(map(str, supports))}\n"
        f"QUERIES={','.join(map(str, all_queries))}\n"
        f"ALL_INDICES={','.join(map(str, range(150)))}\n"
        f"ACTIVE_FRICTIONS={','.join(map(str, active_mus))}\n"
        f"INITIAL_Z={','.join(format(value, '.12g') for value in initial)}\n"
        "TRANSFER_MAP='" + ";".join(f"{record['support_indices'][0]}:" + ",".join(map(str, record["query_indices"])) for record in environments) + "'\n"
    )
    write_json_atomic(protocol / "support_query_manifest.json", manifest)
    print(json.dumps({"environments": environments, "candidate_count": len(measured), "output": str(destination)}, indent=2), flush=True)


def finish(args):
    import imageio.v2 as imageio
    from make_gt_pred_comparison import _default_pred_name, _read_gt_video, _read_pred_video, _resize_rgb
    from analyze_context_endpoints_active_pca import PALETTE
    destination = args.output_dir
    protocol = destination / "protocol"
    manifest = json.loads((protocol / "support_query_manifest.json").read_text())
    rows = read_jsonl(protocol / "evaluation_metadata.jsonl")
    table = json.loads((protocol / "active35.context_table.json").read_text())["records"]
    mus = np.asarray([record["friction_mu"] for record in table])
    contexts = np.stack([np.asarray(record["context"]).reshape(-1) for record in table])
    center = contexts.mean(axis=0)
    _, singular, components = np.linalg.svd(contexts - center, full_matrices=False)
    scores = (contexts - center) @ components[:2].T
    if np.corrcoef(mus, scores[:, 0])[0, 1] < 0:
        components[0] *= -1
        scores[:, 0] *= -1
    explained = singular**2 / np.sum(singular**2)
    trajectory = read_jsonl(destination / "context_trajectory.jsonl")
    latest = {}
    initial = {}
    for row in trajectory:
        index = int(row["sample_index"])
        if index not in latest or row["inner_step"] > latest[index]["inner_step"]:
            latest[index] = row
        if index not in initial or row["inner_step"] < initial[index]["inner_step"]:
            initial[index] = row

    def decorate(frame, label, support=False):
        result = Image.fromarray(frame).convert("RGB")
        draw = ImageDraw.Draw(result)
        draw.rectangle((0, 0, result.width, 23), fill="black")
        draw.text((6, 6), label, fill="white")
        if support:
            draw.rectangle((1, 1, result.width - 2, result.height - 2), outline="#ffd600", width=4)
        return np.asarray(result)

    grids = destination / "grids"
    comparisons = destination / "comparisons"
    grids.mkdir(exist_ok=True)
    comparisons.mkdir(exist_ok=True)
    metrics = []
    endpoints = []
    for environment in manifest["environments"]:
        source = environment["support_indices"][0]
        if source not in latest or latest[source]["inner_step"] != 40:
            raise ValueError(f"Missing complete 40-step adaptation for source={source}.")
        context = np.asarray(latest[source]["context_flat"]).reshape(-1)
        start_context = np.asarray(initial[source]["context_flat"]).reshape(-1)
        endpoint = (context - center) @ components[:2].T
        nearest = int(np.argmin(np.linalg.norm(contexts - context, axis=1)))
        record = {
            "group_id": environment["group_id"], "domain": environment["domain"],
            "equivalent_friction_mu": environment["equivalent_friction_mu"],
            "base_friction_mu": environment["base_friction_mu"], "tilt_angle_deg": environment["tilt_angle_deg"],
            "support_index": source, "support_displacement_px": environment["support_displacement_px"],
            "selection_reason": environment["selection_reason"],
            "z_displacement_l2": float(np.linalg.norm(context - start_context)),
            "nearest_training_friction_mu": float(mus[nearest]),
            "nearest_training_context_l2": float(np.linalg.norm(contexts[nearest] - context)),
            "pc1": float(endpoint[0]), "pc2": float(endpoint[1]),
        }
        metrics.append(record)
        endpoints.append((record, endpoint))
        indices = [source] + environment["query_indices"]
        videos = []
        for index in indices:
            row = rows[index]
            name = _default_pred_name(index, row)
            pred_dir = destination / "raw/stage2_support" if index == source else destination / "transfer/raw" / f"source{source:04d}_mu{float(row['friction_mu']):.6f}"
            width = 224 * len(row["video"])
            gt = _read_gt_video(row, args.dataset_root, 224, 224, 41)
            before = _read_pred_video(destination / "raw/initial_z" / name, width, 224)
            after = _read_pred_video(pred_dir / name, width, 224)
            if min(len(gt), len(before), len(after)) < 41:
                raise ValueError(f"Incomplete rollout for sample {index}.")
            action = row["action_id"]
            panels = [np.concatenate([
                decorate(_resize_rgb(gt[frame], width, 224), f"{'SUPPORT' if index == source else 'GT'} action={action}", index == source),
                decorate(_resize_rgb(before[frame], width, 224), "Initial Z (no TTT)"),
                decorate(_resize_rgb(after[frame], width, 224), "TTT Z from support"),
            ], axis=0) for frame in range(41)]
            videos.append(panels)
            comparison = comparisons / name.replace(".mp4", "_gt_initialz_ttt.mp4")
            temporary = comparison.with_name(comparison.stem + ".partial.mp4")
            with imageio.get_writer(str(temporary), fps=20, codec="libx264", quality=6, macro_block_size=1) as writer:
                for panel in panels:
                    writer.append_data(panel)
            os.replace(temporary, comparison)
        output = grids / f"grid_{environment['domain']}_env{environment['group_id']:02d}_mueq{environment['equivalent_friction_mu']:.4f}_support{source:04d}_plus9queries_gt_initialz_ttt.mp4"
        temporary = output.with_name(output.stem + ".partial.mp4")
        with imageio.get_writer(str(temporary), fps=20, codec="libx264", quality=6, macro_block_size=1) as writer:
            for frame in range(41):
                writer.append_data(np.concatenate([np.concatenate([videos[column][frame] for column in range(5)], axis=1), np.concatenate([videos[column][frame] for column in range(5, 10)], axis=1)], axis=0))
        os.replace(temporary, output)
        print(f"[grid] {output}", flush=True)

    with (destination / "latent_equivalent_friction.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    points = np.concatenate([scores, np.stack([score for _, score in endpoints])])
    low = points.min(axis=0); high = points.max(axis=0)
    padding = np.maximum(high - low, 1e-6) * .1
    low -= padding; high += padding
    sx = lambda x: 95 + (float(x) - low[0]) / (high[0] - low[0]) * 980
    sy = lambda y: 650 - (float(y) - low[1]) / (high[1] - low[1]) * 530
    color = lambda mu: PALETTE[round(np.clip((float(mu) - mus.min()) / (mus.max() - mus.min()), 0, 1) * (len(PALETTE) - 1))]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" viewBox="0 0 1200 800">', '<rect width="1200" height="800" fill="#fbfaf6"/>', '<style>text{font-family:DejaVu Sans,sans-serif;fill:#25313a}</style>', '<text x="600" y="38" text-anchor="middle" font-size="23">Event80 friction Z transferred to tilted gravity</text>', '<text x="600" y="73" text-anchor="middle" font-size="14">PCA fitted on 35 training Z values; inference uses one support, no physical labels</text>']
    ordered = np.argsort(mus)
    polyline = " ".join(f"{sx(scores[i,0]):.2f},{sy(scores[i,1]):.2f}" for i in ordered)
    svg.append(f'<polyline points="{polyline}" fill="none" stroke="#8b857b" stroke-dasharray="6 5"/>')
    for mu, score in zip(mus, scores):
        svg.append(f'<circle cx="{sx(score[0]):.2f}" cy="{sy(score[1]):.2f}" r="5.5" fill="{color(mu)}" stroke="white"><title>training time mu={mu:g}</title></circle>')
    for record, score in endpoints:
        x, y = sx(score[0]), sy(score[1])
        svg.append(f'<polygon points="{x:.2f},{y-9:.2f} {x-8:.2f},{y+7:.2f} {x+8:.2f},{y+7:.2f}" fill="{color(record["equivalent_friction_mu"])}" stroke="#111827" stroke-width="1.7"><title>inference time env={record["group_id"]} mu_eq={record["equivalent_friction_mu"]:g} tilt={record["tilt_angle_deg"]:g}</title></polygon>')
    svg += [f'<text x="600" y="707" text-anchor="middle">PC1 ({explained[0]*100:.1f}%)</text>', f'<text x="25" y="390" transform="rotate(-90 25 390)" text-anchor="middle">PC2 ({explained[1]*100:.1f}%)</text>', '<circle cx="100" cy="750" r="6" fill="#2463eb"/><text x="115" y="755">training time Z</text>', '<polygon points="340,740 332,756 348,756" fill="#dc2626" stroke="black"/><text x="365" y="755">inference time Z</text>', '<text x="700" y="755" font-size="12">color: friction low (blue) to high (red)</text>', '</svg>']
    (destination / "active_training_inference_z_pca.svg").write_text("\n".join(svg) + "\n")
    write_json_atomic(destination / "evaluation_summary.json", {"environment_count": 15, "support_adaptations": 15, "disjoint_query_count": 135, "comparison_count": 150, "grid_count": 15, "source_checkpoint": manifest["source_checkpoint"], "metrics": metrics})
    (destination / ".complete").write_text("15 environments, 15 adaptations, 135 disjoint queries, 15 grids\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "finish"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args) if args.mode == "prepare" else finish(args)


if __name__ == "__main__":
    main()
