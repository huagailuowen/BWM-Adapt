#!/usr/bin/env python3
"""Run the legacy main-table/support-quality protocols on fixed-actions main120.

Only dataset/checkpoint/camera scope change. The old support selector, target
rectangles, action-choice rules, 40-step FP32 adaptation and metrics are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation import event80_support_experiments as base

TRAIN = ROOT / "outputs/friction80_fixed_actions_mainview_c32_2gpu_6e8a_active35_20261108"
DATASET = Path("/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_fixed_actions_segmented80_10action_hidden_main120_mjpeg_lerobot_2026-11-08_hai-machine")
ID_GROUPS = [0, 20, 40, 59, 79]
OOD_GROUPS = [1, 19, 37, 60, 78]


def plot_contexts(out, manifest):
    from scripts.analyze_context_endpoints_active_pca import write_svg
    table = json.loads((out / "protocol/active35.context_table.json").read_text())["records"]
    mus = np.array([row["friction_mu"] for row in table])
    z = np.stack([np.asarray(row["context"]).reshape(-1) for row in table])
    center = z.mean(0)
    _, singular, components = np.linalg.svd(z-center, full_matrices=False)
    scores = (z-center) @ components[:2].T
    if np.corrcoef(mus, scores[:,0])[0,1] < 0:
        components[0] *= -1
        scores[:,0] *= -1
    explained = singular**2 / np.sum(singular**2)
    records = []
    for arm in manifest["arms"]:
        trajectories = base.read_rows(out / "arms" / arm / "context_trajectory.jsonl")
        endpoints = []
        for environment in manifest["environments"]:
            support = environment["supports"][arm]
            history = sorted([row for row in trajectories if int(row["sample_index"]) == support],
                             key=lambda row:int(row["inner_step"]))
            if not history or int(history[-1]["inner_step"]) != 40:
                raise RuntimeError(f"Incomplete inner loop: arm={arm}, support={support}")
            initial = np.asarray(history[0]["context_flat"]).reshape(-1)
            final = np.asarray(history[-1]["context_flat"]).reshape(-1)
            score = (final-center) @ components[:2].T
            distances = np.linalg.norm(z-final, axis=1)
            nearest = int(np.argmin(distances))
            records.append(dict(arm=arm, mu_index=environment["mu_index"],
                friction_mu=environment["friction_mu"], domain=environment["domain"],
                support_index=support, context_delta_l2=float(np.linalg.norm(final-initial)),
                nearest_training_mu=float(mus[nearest]), nearest_training_l2=float(distances[nearest]),
                pc1=float(score[0]), pc2=float(score[1])))
            endpoints.append(dict(score=score, mu=environment["friction_mu"],
                split=environment["domain"].upper(), sample_index=support, inner_step=40))
        write_svg(out / f"active_training_inference_z_{arm}_pca.svg",
            title=f"Fixed-actions step {manifest.get('checkpoint_step', 7300)} | {arm} support | training / inference Z",
            active_mus=mus, active_scores=scores, endpoints=endpoints, explained=explained)
    base.write_csv(out / "context_endpoints.csv", records)
    shutil.copyfile(out / "active_training_inference_z_normal_pca.svg",
                    out / "active_training_inference_z_pca.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "index", "finish"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("standard", "support_quality"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    checkpoint, table = args.checkpoint.resolve(), args.table.resolve()
    if "protected" not in str(checkpoint.parent) or "7300" not in checkpoint.name:
        raise ValueError("Evaluation must use the permanent protected step-7300 checkpoint")
    if not checkpoint.is_file() or not table.is_file():
        raise FileNotFoundError("Permanent model/Z pair is not ready")
    base.DATASET = DATASET
    base.CHECKPOINT = checkpoint
    base.SOURCE_TABLE = table
    base.SOURCE_CONFIG = TRAIN / "config.yaml"
    base.REFERENCE = out / "protocol/source_metadata.jsonl"
    original_select = base.select_groups
    def select(mode, groups, active, seed, extra_excluded=()):
        if mode == "support_quality":
            return original_select(mode, groups, active, seed, extra_excluded)
        assert all(group in active for group in ID_GROUPS)
        assert all(group not in active for group in OOD_GROUPS)
        chosen = [dict(mu_index=group, regime="standard", requested_mu=None)
                  for group in ID_GROUPS+OOD_GROUPS]
        return chosen, dict(strategy="Exact original main-table five ID and five OOD environments; support reselected on NEW GT videos",
                            id_environment_ids=ID_GROUPS, ood_environment_ids=OOD_GROUPS, seed=seed)
    base.select_groups = select
    base.plot_contexts = plot_contexts
    if args.phase == "prepare":
        from wan_video_action.evaluation.resume import guard_evaluation_root
        guard_evaluation_root(out)
        previous = out / "protocol/experiment.json"
        if previous.exists():
            existing = json.loads(previous.read_text())
            if existing["checkpoint"] != str(checkpoint) or existing["dataset_root"] != str(DATASET):
                raise ValueError("Existing experiment uses a different dataset/checkpoint")
        else:
            rows = base.read_rows(TRAIN / "data/train.jsonl")
            episodes = {int(row["episode_index"]):row for row in json.loads((DATASET / "episodes.json").read_text())}
            assert len(rows) == len(episodes) == 800
            for index,row in enumerate(rows):
                episode = episodes[index]
                assert int(row["episode_index"]) == index
                assert int(row["action_id"]) == int(episode["action_id"])
                assert abs(float(row["friction_mu"])-float(episode["mu"])) < 1e-7
                assert len(row["video"]) == 1 and (row["start_frame"],row["end_frame"]) == (65,105)
                row.update(push_amplitude=float(episode["A"]),
                           push_action_peak_x=float(episode["A"]),
                           push_steps=int(episode["fixed_stop_offset"]), push_start=70,
                           push_end=70+int(episode["fixed_stop_offset"]))
                row.pop("physical_context", None)
            base.write_jsonl_atomic(base.REFERENCE, rows)
        options = SimpleNamespace(output_dir=out,
            mode="standard_seed" if args.mode == "standard" else "support_quality",
            seed=args.seed, workers=args.workers, exclude_environments="")
        base.prepare(options)
        base.write_json_atomic(out / "protocol/new_dataset_scope.json", dict(
            dataset=str(DATASET), camera_views=["observation.images.image"],
            frame_window=[65,105], checkpoint=str(checkpoint), matching_z_table=str(table),
            main_table_environment_set="original fixed 5 ID + 5 OOD" if args.mode == "standard" else None,
            wrist_metrics=None, multiview_metric_scope="available views only: main",
            support_only_adaptation=True, read_only_queries=True,
            support_uses_gt_for_selection_only=True,
            paired_query_policy="same eight queries; exclude BOTH support actions" if args.mode == "support_quality" else "nine non-support queries"))
    elif args.phase == "index":
        base.index_predictions(out)
    else:
        base.finish(out)


if __name__ == "__main__":
    main()
