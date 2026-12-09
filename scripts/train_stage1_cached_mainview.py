#!/usr/bin/env python3
"""Single-camera grouped Stage1 with immutable pixel/frozen-VAE caches.

Only immutable VAE outputs are cached. Actions and Z are encoded again and each
clip gets independent fresh diffusion noise and timestep on every forward pass.
The native grouped trainer owns phase freezing, optimizer steps and retention.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_config(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    return config, Path(config["output"]["output_path"])


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(config_path):
    import numpy as np
    import pyarrow.parquet as pq
    import yaml
    config, output = load_config(config_path)
    # Never initialize over a training run, including an interrupted run.
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    cache = config.pop("cache")
    grouped = config["grouped_context_stage1"]
    friction_groups = int(grouped["grouped_context_friction_groups_per_update"])
    actions_per_update = int(grouped["grouped_context_actions_per_update"])
    chunks_per_episode = int(cache.get("chunks_per_episode", 1))
    logical_batch = friction_groups * actions_per_update * chunks_per_episode
    if min(friction_groups, actions_per_update, chunks_per_episode) < 1:
        raise ValueError("Environment, action, and chunk counts must be positive")
    if int(grouped["grouped_context_microbatches_per_update"]) != logical_batch:
        raise ValueError(f"Configured microbatches must equal the logical batch {logical_batch}")
    source = Path(config["dataset"]["dataset_base_path"])
    original_order = json.loads((ROOT / cache["source_order"]).read_text())["group_order"]
    order = cache["group_order"]
    assert order == original_order and len(set(order)) == 35
    manifest = yaml.safe_load((ROOT / cache["active35_manifest"]).read_text())
    # The manifest schema may wrap the indices; require the exact numeric list.
    def lists(value):
        if isinstance(value, dict):
            return [item for child in value.values() for item in lists(child)]
        if isinstance(value, list):
            return [value] + [item for child in value for item in lists(child)]
        return []
    assert sorted(order) in lists(manifest), "Original active35 manifest mismatch"
    episodes = sorted(json.loads((source / "episodes.json").read_text()),
                      key=lambda row: int(row["episode_index"]))
    assert [int(row["episode_index"]) for row in episodes] == list(range(800))
    mus = sorted({float(row["mu"]) for row in episodes})
    assert len(mus) == cache["expected_environments"] == 80
    expected_mus = ([0.002 + i * 0.0016 for i in range(31)]
                    + [0.05 + i * 0.0025 for i in range(1, 41)]
                    + [0.15 + i * (0.05 / 9) for i in range(1, 10)])
    assert np.allclose(mus, expected_mus, atol=1e-9, rtol=0)
    info = json.loads((source / "main_camera_lerobot/meta/info.json").read_text())
    assert info["total_episodes"] == 800
    rows, arrays, seen, templates = [], [], set(), {}
    for episode in episodes:
        index, action_id = int(episode["episode_index"]), int(episode["action_id"])
        mu = float(episode["mu"])
        mu_index = mus.index(mu)
        assert (mu_index, action_id) not in seen and 0 <= action_id < 10
        seen.add((mu_index, action_id))
        video = f"main_camera_lerobot/videos/chunk-000/observation.images.image/episode_{index:06d}.mkv"
        action = f"main_camera_lerobot/data/chunk-000/episode_{index:06d}.parquet"
        assert (source / video).stat().st_size > 0
        table = pq.read_table(source / action, columns=["action"])
        values = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        assert values.shape == (120, 7) and np.isfinite(values).all()
        if action_id in templates:
            assert np.array_equal(values, templates[action_id]), (index, action_id)
        else:
            templates[action_id] = values
        arrays.append(values)
        rows.append(dict(video=[video], action=action, episode_index=index,
                         action_id=action_id, friction_mu=mu, mu_index=mu_index,
                         start_frame=65, end_frame=105, length=41, total_frames=120,
                         valid_frames=41, pad_short=False, chunk_type="push_65_105",
                         sample_id=f"fixed_actions:ep{index:06d}:frames0065-0105",
                         prompt="observe how the box slides after a short robot push"))
    assert len(seen) == 800 and len(templates) == 10
    values = np.concatenate(arrays, axis=0)
    stats = {"shape": [7]}
    for name, result in (("min", values.min(0)), ("max", values.max(0)),
                         ("mean", values.mean(0)), ("std", values.std(0)),
                         ("p01", np.quantile(values, .01, axis=0)),
                         ("p99", np.quantile(values, .99, axis=0))):
        stats[name] = result.tolist()
    episode_rows = rows
    random_start_max = cache.get("random_start_max")
    if random_start_max is not None:
        minimum = int(cache.get("random_start_min", 0))
        maximum = int(random_start_max)
        assert (minimum, maximum, int(cache.get("chunks_per_episode", 1))) == (0, 70, 2)
        assert maximum + int(config["video"]["num_frames"]) <= 120
        rows = []
        for episode_row in episode_rows:
            for start in range(minimum, maximum + 1):
                rows.append(dict(episode_row, start_frame=start, end_frame=start+40,
                    chunk_type="random_start0_70_41frames",
                    sample_id=f"fixed_actions:ep{episode_row['episode_index']:06d}:frames{start:04d}-{start+40:04d}"))
    output.mkdir(parents=True, exist_ok=False)
    data = output / "data"
    data.mkdir()
    with (data / "episode_metadata.jsonl").open("w") as stream:
        for row in episode_rows:
            stream.write(json.dumps(row) + "\n")
    with (data / "train.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    atomic_json(data / "action_stats.json", {"eef_delta": stats})
    indices = [i for i, row in enumerate(rows) if row["mu_index"] in order]
    windows_per_episode = 71 if random_start_max is not None else 1
    chunks_per_episode = int(cache.get("chunks_per_episode", 1))
    assert len(indices) == 350 * windows_per_episode
    config["dataset"]["dataset_metadata_path"] = str(data / "train.jsonl")
    config["action"]["action_stat_path"] = str(data / "action_stats.json")
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(config_path, output / "requested_config.yaml")
    atomic_json(output / "run_plan.json", dict(
        cache=cache, selected_indices=indices, friction_values=mus,
        logical_batch_per_rank=logical_batch,
        effective_batch=int(cache["expected_world_size"])*logical_batch,
        friction_groups_per_update=friction_groups, actions_per_update=actions_per_update,
        chunks_per_episode=chunks_per_episode, windows_per_episode=windows_per_episode,
        episode_metadata_path=str(data / "episode_metadata.jsonl"), protected_step=7300,
        source_checkpoint=config["output"]["ckpt_path"],
        source_dataset=str(source), static_data_checks="800 parquet/video paths and 80x10 fixed action equality passed"))
    print(f"[prepare] checked 800 episodes; active=350 episodes/{len(indices)} eligible windows; "
          f"chunks/episode/update={chunks_per_episode}; per_rank={logical_batch}; output={output}", flush=True)


def sample_indices(*, grouped_indices, rows, accelerator, args, update_idx,
                   friction_groups, actions_per_update, microbatches_per_update,
                   allowed_friction_values=None, chunks_per_episode=1):
    metadata_values = sorted(grouped_indices)
    if allowed_friction_values is None:
        pool = metadata_values
    else:
        # The model's table is float32, JSON metadata is Python float64. Resolve
        # to the metadata key, never index a dictionary with a rounded model mu.
        pool = []
        for value in allowed_friction_values:
            canonical = min(metadata_values, key=lambda candidate: abs(candidate - value))
            if abs(canonical - value) > 1e-7:
                raise ValueError(f"Unknown eligible friction {value}")
            if canonical not in pool:
                pool.append(canonical)
        pool.sort()
    if not pool:
        raise ValueError("The eligible environment pool is empty")
    expected = friction_groups * actions_per_update * chunks_per_episode
    if min(friction_groups, actions_per_update, chunks_per_episode) < 1 or microbatches_per_update != expected:
        raise ValueError(f"Logical batch must be {friction_groups}x{actions_per_update}x{chunks_per_episode}={expected}")
    rng = random.Random(int(args.seed) + update_idx * accelerator.num_processes + accelerator.process_index)
    groups = rng.sample(pool, min(friction_groups, len(pool)))
    groups.extend(rng.choices(pool, k=friction_groups - len(groups)))
    common = sorted(set.intersection(*(set(grouped_indices[group]) for group in groups)))
    if len(common) < actions_per_update:
        raise ValueError(f"Need {actions_per_update} distinct actions, only have {common}")
    actions = rng.sample(common, actions_per_update)
    result = []
    episode_windows = {}
    for group in groups:
        for action in actions:
            candidates = grouped_indices[group][action]
            if chunks_per_episode == 1:
                result.append(rng.choice(candidates))
                continue
            by_episode = {}
            for index in candidates:
                by_episode.setdefault(int(rows[index]["episode_index"]), []).append(index)
            episode = rng.choice(sorted(by_episode))
            if episode not in episode_windows:
                episode_windows[episode] = rng.sample(by_episode[episode], chunks_per_episode)
            result.extend(episode_windows[episode])
    rng.shuffle(result)
    assert len(result) == expected
    if update_idx % 100 == 0:
        print(f"[sampler] rank={accelerator.process_index} step={update_idx + 1} "
              f"logical={expected} chunks_per_episode={chunks_per_episode} slots={friction_groups} unique_groups={len(set(groups))} "
              f"repeated_slots={friction_groups-len(set(groups))} actions={actions}", flush=True)
    return result


def preflight(output):
    import types
    import yaml
    import train_stage1_grouped_context as trainer
    config_path = output / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    parser = trainer.add_grouped_context_config(trainer.wan_parser())
    args = parser.parse_args([])
    for section in config.values():
        for key, value in section.items():
            if not hasattr(args, key):
                raise ValueError(f"Unknown native training setting: {key}")
            setattr(args, key, value)
    runtime = trainer.prepare_runtime_config(args)
    def check_paths(item):
        if isinstance(item, list):
            for value in item:
                check_paths(value)
        else:
            assert Path(item).is_file(), item
    check_paths(runtime["model_paths_list"])
    assert Path(args.ckpt_path).stat().st_size > 10_000_000_000
    plan = json.loads((output / "run_plan.json").read_text())
    order = plan["cache"]["group_order"]
    expected = {1:("model",5), 300:("model",5), 301:("new_context",5),
                501:("all_context",5), 701:("model",5), 901:("all_context",5),
                1101:("model",5), 1301:("new_context",10), 7300:("model",35),
                7301:("all_context",35), 7501:("model",35), 7701:("all_context",35),
                10001:("model",35)}
    for step, (phase, count) in expected.items():
        actual = trainer._curriculum_phase_for_step(args, order, step)
        assert (actual["phase"], actual["active_count"]) == (phase, count), (step, actual)
        if step == 7300:
            assert actual["phase_end"] == 7300 and actual["round"] == 7
    grouped, rows = trainer._metadata_index(args.dataset_metadata_path)
    mus = sorted(grouped)
    selected = set(plan["selected_indices"])
    chunks_per_episode = int(plan.get("chunks_per_episode", 1))
    friction_groups = int(args.grouped_context_friction_groups_per_update)
    actions_per_update = int(args.grouped_context_actions_per_update)
    logical_batch = friction_groups * actions_per_update * chunks_per_episode
    for rank in range(2):
        acc = types.SimpleNamespace(num_processes=2, process_index=rank)
        for step in (1, 301, 1301, 1501, 7301):
            phase = trainer._curriculum_phase_for_step(args, order, step)
            eligible = [mus[index] for index in phase["sample_group_indices"]]
            indices = sample_indices(grouped_indices=grouped, rows=rows, accelerator=acc,
                                     args=args, update_idx=step-1, friction_groups=friction_groups,
                                     actions_per_update=actions_per_update, microbatches_per_update=logical_batch,
                                     allowed_friction_values=trainer.torch.tensor(
                                         eligible, dtype=trainer.torch.float32).tolist(),
                                     chunks_per_episode=chunks_per_episode)
            assert len(indices) == logical_batch and set(indices) <= selected
            counts = {}
            for index in indices:
                row = rows[index]
                assert row["friction_mu"] in eligible
                counts.setdefault(row["friction_mu"], []).append(row["action_id"])
            assert len(counts) == min(friction_groups, len(eligible))
            assert all(len(set(action_ids)) == actions_per_update for action_ids in counts.values())
            if chunks_per_episode == 2:
                windows = {}
                for index in indices:
                    row = rows[index]
                    assert 0 <= row["start_frame"] <= 70 and row["end_frame"] == row["start_frame"] + 40
                    windows.setdefault(row["episode_index"], set()).add(row["start_frame"])
                assert all(len(starts) == 2 for starts in windows.values())
    # Exercise native metadata/action operators without instantiating the 5B model.
    dataset = trainer.build_dataset(args, runtime)
    dataset.main_data_operator = lambda payload: None
    sample = dataset[plan["selected_indices"][0]]
    assert tuple(sample["action"].shape)[-1] == 14
    atomic_json(output / "static_checks.json", dict(
        passed=True, timestamp=time.time(), phases_checked=list(expected),
        native_action_shape=list(sample["action"].shape),
        logical_batch_per_rank=logical_batch, effective_batch=logical_batch*2,
        chunks_per_episode=chunks_per_episode,
        original35_and_insertion_order=True, frozen_vae_cache_only=True))
    print("[preflight] PASSED: parser, model paths, native action loading, sampler, all phase boundaries and protected step", flush=True)


def copy_cached(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(destination.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.is_file() and destination.stat().st_size == source.stat().st_size:
            return
        temporary = destination.with_name(destination.name + f".partial-{os.getpid()}")
        shutil.copyfile(source, temporary)
        assert temporary.stat().st_size == source.stat().st_size
        os.replace(temporary, destination)


def stage(output, local):
    import cv2
    import numpy as np
    import yaml
    cv2.setNumThreads(1)
    config = yaml.safe_load((output / "config.yaml").read_text())
    plan = json.loads((output / "run_plan.json").read_text())
    source = Path(plan["source_dataset"])
    local.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(local).free < 90 * 1024**3:
        raise OSError("Need at least 90 GiB free node-local disk before staging")
    print(f"[stage] start node-local dataset/models: {local}", flush=True)
    shared_cache = Path("/tmp/cyzhou05/bwm_shared_cache")
    wan_source = Path(config["model"]["model_paths"])
    wan_local = shared_cache / "Wan2.2-TI2V-5B"
    names = ["config.json", "diffusion_pytorch_model.safetensors.index.json", "Wan2.2_VAE.pth"]
    names += [f"diffusion_pytorch_model-{i:05d}-of-00003.safetensors" for i in range(1,4)]
    for name in names:
        print(f"[stage] reuse/copy Wan {name}", flush=True)
        copy_cached(wan_source / name, wan_local / name)
    blm_local = shared_cache / "ckpt/BLM/step-12000.safetensors"
    copy_cached(Path(config["output"]["ckpt_path"]), blm_local)
    config["model"]["model_paths"] = str(wan_local)
    config["output"]["ckpt_path"] = str(blm_local)
    config["dataset"]["dataset_base_path"] = str(local / "dataset")
    config["grouped_context_stage1"]["grouped_context_local_checkpoint_root"] = str(local / "checkpoints")
    rows = read_rows(config["dataset"]["dataset_metadata_path"])
    indices = plan["selected_indices"]
    random_windows = plan.get("windows_per_episode", 1) > 1
    raw_start, raw_count = (0, 120) if random_windows else (65, 41)
    representative_by_episode = {}
    for index in indices:
        representative_by_episode.setdefault(int(rows[index]["episode_index"]), index)
    episodes = sorted(representative_by_episode)
    frame_hashes = {}
    frames_path = local / "frames.npy"
    frames = np.lib.format.open_memmap(frames_path, mode="w+", dtype=np.uint8,
                                       shape=(len(episodes),raw_count,224,224,3))
    def decode(item):
        slot, episode = item
        index = representative_by_episode[episode]
        row = rows[index]
        for path in (row["action"], row["video"][0]):
            destination = local / "dataset" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / path, destination)
        capture = cv2.VideoCapture(str(local / "dataset" / row["video"][0]))
        try:
            assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 120
            count = 0
            for frame_index in range(raw_start + raw_count):
                ok, image = capture.read()
                assert ok, (index, frame_index)
                if frame_index >= raw_start:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    assert rgb.shape == (224,224,3)
                    frames[slot, count] = rgb
                    count += 1
            assert count == raw_count
        finally:
            capture.release()
        hashes = [hashlib.blake2b(memoryview(frame).cast("B"), digest_size=16).hexdigest()
                  for frame in frames[slot]]
        return episode, hashes
    with ThreadPoolExecutor(max_workers=8) as executor:
        for n, (episode, hashes) in enumerate(executor.map(decode, enumerate(episodes)), start=1):
            frame_hashes[str(episode)] = hashes
            if n % 50 == 0:
                print(f"[stage] decoded {n}/{len(episodes)} episodes ({raw_count} frames each)", flush=True)
    frames.flush()
    (local / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(local / "cache_manifest.json", dict(indices=indices, shape=list(frames.shape),
                episode_indices=episodes, raw_start_frame=raw_start, frame_hashes=frame_hashes,
                dtype="uint8", range_frames=[raw_start,raw_start+raw_count-1], source=str(source)))
    print(f"[stage] ready: pixels={frames.nbytes} bytes; no online video decoding", flush=True)


def train(output, local):
    import numpy as np
    import torch
    import train_stage1_grouped_context as trainer
    plan = json.loads((output / "run_plan.json").read_text())
    logical_batch = int(plan["logical_batch_per_rank"])
    chunks_per_episode = int(plan.get("chunks_per_episode", 1))
    lazy_vae = plan["cache"].get("vae_cache_mode") == "lazy_content"
    if torch.cuda.device_count() != 2:
        raise RuntimeError(f"Expected two visible GPUs, got {torch.cuda.device_count()}")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if len(set(names)) != 1 or not any(name in names[0].upper() for name in ("H200","B200")):
        raise RuntimeError(f"Unexpected GPU topology: {names}")
    os.environ["BWM_REQUIRE_CUDA"] = "1"
    os.environ["BWM_EXPECTED_WORLD_SIZE"] = "2"
    context = {"hits": 0, "misses": 0, "cache_entries": 0, "sample": None, "call": 0, "warming": False,
               "dataset": None, "first_optimizer_at": None, "last_end": time.time()}
    original_build = trainer.build_dataset

    class CachedDataset:
        def __init__(self, source):
            self.source = source
            self.frames = np.load(local / "frames.npy", mmap_mode="r")
            self.manifest = json.loads((local / "cache_manifest.json").read_text())
            self.episode_slots = {episode:slot for slot,episode in enumerate(self.manifest["episode_indices"])}
            self.selected_indices = set(plan["selected_indices"])
            self.templates = {}
            self.data = source.data
            self.load_from_cache = False
            source.main_data_operator = lambda payload: None

        def __len__(self):
            return len(self.source)

        def __getitem__(self, index):
            if index not in self.selected_indices:
                raise IndexError(f"Sampling held-out/non-cached episode {index} is forbidden")
            if index not in self.templates:
                self.templates[index] = self.source[index]
            sample = self.templates[index].copy()
            # A private float copy prevents any unit from mutating the mmap cache.
            row = self.source.data[index]
            slot = self.episode_slots[int(row["episode_index"])]
            start = int(row["start_frame"]) - int(self.manifest["raw_start_frame"])
            video = torch.from_numpy(np.array(self.frames[slot,start:start+41], copy=True))
            if tuple(video.shape) != (41,224,224,3):
                raise ValueError(f"Invalid cached random window: {index}, start={start}, shape={video.shape}")
            sample["video"] = video.permute(3,0,1,2).unsqueeze(0).float().mul_(2/255).sub_(1).contiguous().pin_memory()
            sample["_cache_index"] = index
            return sample

        def latent_key(self, index, temporal_frames):
            row = self.source.data[index]
            start = int(row["start_frame"]) - int(self.manifest["raw_start_frame"])
            hashes = self.manifest["frame_hashes"][str(row["episode_index"])]
            if temporal_frames == 1:
                return (1, hashes[start])
            if temporal_frames == 41:
                return (41, hashlib.blake2b("".join(hashes[start:start+41]).encode("ascii"),digest_size=16).hexdigest())
            raise ValueError(f"Unexpected VAE input length: {temporal_frames}")

    def build(*args, **kwargs):
        context["dataset"] = CachedDataset(original_build(*args, **kwargs))
        return context["dataset"]
    trainer.build_dataset = build
    trainer._sample_update_indices = lambda **kwargs: sample_indices(
        chunks_per_episode=chunks_per_episode, **kwargs)

    def order_loader(*, accelerator, output_path, num_groups, initial_groups, add_groups,
                     total_groups, **kwargs):
        assert (num_groups,initial_groups,add_groups,total_groups) == (80,5,5,35)
        order = plan["cache"]["group_order"]
        destination = Path(output_path) / "curriculum_group_order.json"
        if accelerator.is_main_process:
            if destination.exists():
                assert json.loads(destination.read_text())["group_order"] == order
            else:
                atomic_json(destination, dict(group_order=order, source="88823 legacy active35"))
        accelerator.wait_for_everyone()
        return order
    trainer._load_or_create_curriculum_group_order = order_loader
    original_module = trainer.GroupedContextStage1Module

    class CachedModule(original_module):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._permanently_frozen_ids = {id(p) for p in self.parameters() if not p.requires_grad}
            assert not any(p.requires_grad for p in self.pipe.vae.parameters())
            self.pipe.vae.eval()
            original_inputs = self.get_pipeline_inputs
            def inputs(data):
                context["sample"], context["call"] = data["_cache_index"], 0
                return original_inputs(data)
            self.get_pipeline_inputs = inputs
            original_encode = self.pipe.vae.encode
            latent_cache = {}
            def encode(*encode_args, **encode_kwargs):
                key = (context["sample"], context["call"])
                context["call"] += 1
                if lazy_vae:
                    if any(p.requires_grad for p in self.pipe.vae.parameters()):
                        raise RuntimeError("Cannot cache a trainable VAE")
                    videos = encode_args[0] if encode_args else encode_kwargs.get("videos")
                    video = videos[0] if isinstance(videos,(tuple,list)) else videos
                    if not torch.is_tensor(video):
                        raise TypeError("Expected tensor video at VAE cache boundary")
                    key = context["dataset"].latent_key(context["sample"], int(video.shape[-3]))
                    if key not in latent_cache:
                        with torch.no_grad():
                            value = original_encode(*encode_args, **encode_kwargs)
                        latent_cache[key] = value.detach().cpu().contiguous().pin_memory()
                        context["misses"] += 1
                        context["cache_entries"] = len(latent_cache)
                        return value.detach()
                    context["hits"] += 1
                    return latent_cache[key].to(device=self.pipe.device, non_blocking=True)
                if context["warming"]:
                    value = original_encode(*encode_args, **encode_kwargs)
                    assert torch.is_tensor(value)
                    latent_cache[key] = value.detach().cpu().contiguous()
                    return value
                if any(p.requires_grad for p in self.pipe.vae.parameters()):
                    raise RuntimeError("Cannot reuse frozen-VAE cache with a trainable VAE")
                context["hits"] += 1
                return latent_cache[key].to(device=self.pipe.device, non_blocking=True)
            self.pipe.vae.encode = encode
            if lazy_vae:
                print("[vae-cache] LAZY content-addressed frozen-VAE cache; "
                      "exact 41-frame windows, no latent slicing or temporal rounding; "
                      "identical pixels may share encodings, never action/Z embeddings", flush=True)
                context["last_end"] = time.time()
                return
            rank = int(os.environ.get("RANK", "0"))
            world = int(os.environ.get("WORLD_SIZE", "1"))
            assert world == 2
            states = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())
            was_training = self.training
            self.eval()
            context["warming"] = True
            indices = plan["selected_indices"][rank::world]
            with torch.no_grad():
                for n, index in enumerate(indices, start=1):
                    self._prepare_pipeline_inputs(context["dataset"][index])
                    assert context["call"] == 2, f"Unexpected VAE encoding count: {context['call']}"
                    if n % 25 == 0:
                        print(f"[vae-cache] rank={rank} prepared={n}/{len(indices)}", flush=True)
            context["warming"] = False
            temporary = local / f"vae_rank{rank}.partial"
            torch.save(latent_cache, temporary)
            os.replace(temporary, local / f"vae_rank{rank}.pt")
            torch.distributed.barrier()
            latent_cache.clear()
            for other in range(world):
                latent_cache.update(torch.load(local / f"vae_rank{other}.pt", map_location="cpu", weights_only=True))
            assert len(latent_cache) == 2 * len(plan["selected_indices"])
            for key, value in latent_cache.items():
                latent_cache[key] = value.pin_memory()
            self.train(was_training)
            self.pipe.vae.eval()
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            torch.cuda.set_rng_state(states[3])
            context["hits"] = 0
            context["cache_entries"] = len(latent_cache)
            context["last_end"] = time.time()
            print(f"[vae-cache] rank={rank} READY entries={len(latent_cache)} immutable=True", flush=True)
    trainer.GroupedContextStage1Module = CachedModule
    original_freeze = trainer._set_curriculum_requires_grad
    def freeze(model, *args, **kwargs):
        result = original_freeze(model, *args, **kwargs)
        module = model.module if hasattr(model, "module") else model
        for parameter in module.parameters():
            if id(parameter) in module._permanently_frozen_ids:
                parameter.requires_grad_(False)
        return result
    trainer._set_curriculum_requires_grad = freeze
    original_logger = trainer.StagedGroupedContextModelLogger

    class SafeTimedLogger(original_logger):
        def save_model(self, accelerator, model, file_name):
            module = accelerator.unwrap_model(model)
            model_trainable = any(p.requires_grad for name,p in module.named_parameters()
                                  if not name.startswith(("friction_context_table.", "background_context_table.")))
            if model_trainable:
                return super().save_model(accelerator, model, file_name)
            # The staged parent assumes a model file exists; a C-only phase does not.
            return trainer.GroupedContextModelLogger.save_model(self, accelerator, model, file_name)

        def on_step_end(self, accelerator, model, save_steps, loss=None, **kwargs):
            now = time.time()
            compute_seconds = now - context["last_end"]
            if context["first_optimizer_at"] is None:
                context["first_optimizer_at"] = now
            step = self.num_steps + 1
            hits = context["hits"]
            misses = context["misses"]
            if hits + misses != logical_batch * 2:
                raise RuntimeError(f"Expected {logical_batch} clips x two VAE requests; got hits={hits}, misses={misses}")
            result = super().on_step_end(accelerator, model, save_steps, loss=loss, **kwargs)
            if accelerator.is_main_process:
                payload = dict(step=step, timestamp=time.time(),
                    first_optimizer_at=context["first_optimizer_at"],
                    loss=float(loss.detach().float().cpu()), seconds_per_update=compute_seconds,
                    logical_batch_per_rank=logical_batch, global_effective_batch=logical_batch*2,
                    chunks_per_episode=chunks_per_episode,
                    vae_cache_hits_per_rank=hits, vae_cache_misses_per_rank=misses,
                    vae_cache_entries_per_rank=context["cache_entries"],
                    phase=trainer._curriculum_phase_for_step(
                        model_args, plan["cache"]["group_order"], step))
                atomic_json(output / "training_status.json", payload)
                with (output / "step_metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(payload) + "\n")
                if step % 2 == 0:
                    print(f"[timing] step={step} loss={payload['loss']:.7f} "
                          f"seconds/update={compute_seconds:.3f} cache_hits={hits} cache_misses={misses} "
                          f"per_rank={logical_batch} global={logical_batch*2}", flush=True)
            context["hits"] = 0
            context["misses"] = 0
            context["last_end"] = time.time()
            return result
    trainer.StagedGroupedContextModelLogger = SafeTimedLogger
    parser = trainer.add_grouped_context_config(trainer.wan_parser())
    model_args = parser.parse_args([])
    # merge_yaml_and_args observes sys.argv, so only expose native CLI arguments.
    sys.argv = [sys.argv[0], "--config", str(local / "config.yaml")]
    model_args = trainer.merge_yaml_and_args(str(local / "config.yaml"), parser, model_args)
    print(f"[train] GPUs={names} output={output} fresh BLM; fresh 80x1x32 Z; train active35 only", flush=True)
    trainer.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "stage", "train"))
    parser.add_argument("--config")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.config)
    elif args.mode == "preflight":
        preflight(args.output)
    elif args.mode == "stage":
        stage(args.output, args.local)
    else:
        train(args.output, args.local)


if __name__ == "__main__":
    main()
