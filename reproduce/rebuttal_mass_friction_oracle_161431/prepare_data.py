#!/usr/bin/env python3
"""Stage the canonical main camera and decode it once, before training."""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import time

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(os.environ["MF_TRAIN_LOCAL_ROOT"])
OUTPUT = Path(os.environ["MF_TRAIN_OUTPUT"])
SOURCE = Path(os.environ["MF_TRAIN_SOURCE"])
CAMERA = "observation.images.image"


def main():
    started = time.monotonic()
    with (SOURCE / "push_box_generation_metadata.json").open() as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda ep: int(ep["episode_index"]))
    if [int(ep["episode_index"]) for ep in episodes] != list(range(900)):
        raise ValueError("Expected episode indices 0..899 exactly once.")
    groups = {}
    for ep in episodes:
        env = ep["environment"]
        groups.setdefault(int(env["pair_index"]), []).append(int(ep["action"]["action_id"]))
    if sorted(groups) != list(range(100)) or any(sorted(ids) != list(range(9)) for ids in groups.values()):
        raise ValueError("Expected 100 joint mass/friction groups with 9 actions each.")
    dataset = ROOT / "dataset"
    cache = ROOT / "input_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "dataset").mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(
        cache / "frames.npy", mode="w+", dtype=np.uint8,
        shape=(900, 61, 224, 224, 3),
    )

    def stage(ep):
        index = int(ep["episode_index"])
        action_path = f"data/chunk-000/episode_{index:06d}.parquet"
        video_path = f"videos/chunk-000/{CAMERA}/episode_{index:06d}.mp4"
        for relative in (action_path, video_path):
            target = dataset / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / relative, target)
        reader = imageio.get_reader(
            str(dataset / video_path), format="ffmpeg", input_params=["-threads", "1"]
        )
        try:
            clip = np.stack(list(reader.iter_data()), axis=0)
        finally:
            reader.close()
        if clip.shape != (60, 224, 224, 3) or clip.dtype != np.uint8:
            raise ValueError(f"Unexpected episode {index} geometry: {clip.shape}, {clip.dtype}")
        frames[index, :60] = clip
        frames[index, 60] = clip[-1]
        action = np.asarray(
            pq.read_table(dataset / action_path, columns=["action"]).to_pydict()["action"],
            dtype=np.float32,
        )
        if action.shape != (60, 7) or not np.isfinite(action).all():
            raise ValueError(f"Unexpected action shape/values in episode {index}: {action.shape}")
        return action

    arrays = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for completed, action in enumerate(pool.map(stage, episodes), 1):
            arrays.append(action)
            if completed % 100 == 0:
                print(f"[stage_data] episodes={completed}/900 seconds={time.monotonic()-started:.1f}", flush=True)
    frames.flush()
    actions = np.concatenate(arrays)
    stats = {
        "shape": [7], "min": actions.min(0).tolist(), "max": actions.max(0).tolist(),
        "p01": np.quantile(actions, .01, axis=0).tolist(),
        "p99": np.quantile(actions, .99, axis=0).tolist(),
        "mean": actions.mean(0).tolist(), "std": actions.std(0).tolist(),
    }
    (OUTPUT / "dataset/action_stats.json").write_text(
        json.dumps({"eef_delta": stats, "action_pose": stats}, indent=2)
    )
    rows = []
    for ep in episodes:
        index = int(ep["episode_index"])
        env, action = ep["environment"], ep["action"]
        group = int(env["pair_index"])
        rows.append({
            "sample_id": f"canonical:ep{index:06d}:frames0000-0060",
            "episode_index": index, "source_episode_index": index,
            "environment_group_id": group, "friction_mu": float(group),
            "action_id": int(action["action_id"]), "action_amplitude": float(action["A"]),
            "start_frame": 0, "end_frame": 60, "length": 61,
            "target_mass_kg": float(env["target_mass_kg"]),
            "target_table_friction_mu": float(env["target_table_friction_mu"]),
            "physical_context": [float(env["target_mass_kg"]), float(env["target_table_friction_mu"])],
            "prompt": "", "action": f"data/chunk-000/episode_{index:06d}.parquet",
            "video": [f"videos/chunk-000/{CAMERA}/episode_{index:06d}.mp4"],
        })
    (OUTPUT / "dataset/train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    shutil.copy2(SOURCE / "meta/info.json", OUTPUT / "dataset/source_info.json")
    shutil.copy2(SOURCE / "push_box_generation_metadata.json", OUTPUT / "dataset/generation_metadata.json")
    configuration = Path(os.environ["MF_TRAIN_TEMPLATE"]).read_text()
    for key, value in {
        "__LOCAL_ROOT__": str(ROOT), "__OUTPUT__": str(OUTPUT),
        "__CACHE__": os.environ["MF_TRAIN_MODEL_CACHE"],
    }.items():
        configuration = configuration.replace(key, value)
    (OUTPUT / "config.yaml").write_text(configuration)
    provenance = {
        "source": str(SOURCE), "camera": CAMERA, "episodes": 900,
        "environment_groups": 100, "actions_per_environment": 9,
        "real_frames": 60, "training_frames": 61, "tail_padding": "repeat_last",
        "decoded_cache_bytes": int(frames.nbytes),
        "seconds": time.monotonic() - started,
        "noise_and_timesteps_cached": False,
        "action_or_context_embeddings_cached": False,
    }
    (OUTPUT / "dataset/cache_provenance.json").write_text(json.dumps(provenance, indent=2))
    print("[stage_data_complete] " + json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()

