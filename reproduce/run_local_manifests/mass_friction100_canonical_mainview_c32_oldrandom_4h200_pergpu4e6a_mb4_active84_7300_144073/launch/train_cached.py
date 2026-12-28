#!/usr/bin/env python3
"""Use the existing Stage1 curriculum with immutable frame/VAE caches."""
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(os.environ["MF_TRAIN_LOCAL_ROOT"])
REPO = Path(os.environ["MF_TRAIN_LOCAL_REPO"])
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
os.chdir(REPO)

import numpy as np
import torch
import train_stage1_grouped_context as trainer


def emit(kind, **values):
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


class CachedDataset:
    def __init__(self, source):
        self.source = source
        self.frames = np.load(ROOT / "input_cache/frames.npy", mmap_mode="r")
        self.templates = {}
        self.fetch_seconds = 0.0
        self.fetch_count = 0
        source.main_data_operator = self.decode_video

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return len(self.source)

    def video(self, index):
        # Only the uint8 immutable array is shared between processes. The float
        # tensor is private because pipeline operations may modify their inputs.
        value = torch.tensor(self.frames[index], dtype=torch.float32)
        return value.permute(3, 0, 1, 2).contiguous().unsqueeze(0).mul_(2.0 / 255.0).sub_(1.0).pin_memory()

    def decode_video(self, payload):
        values = payload if isinstance(payload, (list, tuple)) else [payload]
        if len(values) != 1:
            raise ValueError("The cached training path supports exactly the main camera.")
        item = values[0]
        if int(item.get("start_frame", 0)) != 0 or int(item.get("end_frame", 60)) != 60:
            raise ValueError("A changed frame window requires rebuilding the cache.")
        index = int(Path(item["data"]).stem.split("_")[-1])
        return self.video(index)

    def __getitem__(self, index):
        started = time.perf_counter()
        index = int(index) % len(self.source.data)
        if index not in self.templates:
            sample = self.source[index]
            video = sample.pop("video")
            if torch.is_tensor(sample.get("action")):
                sample["action"] = sample["action"].pin_memory()
            self.templates[index] = sample
        else:
            video = self.video(index)
        result = {**self.templates[index], "video": video, "_cache_index": index}
        self.fetch_seconds += time.perf_counter() - started
        self.fetch_count += 1
        return result


original_build_dataset = trainer.build_dataset
original_launch = trainer.launch_curriculum_grouped_stage1
original_set_grad = trainer._set_curriculum_requires_grad
original_staged_logger = trainer.StagedGroupedContextModelLogger
original_grouped_logger = trainer.GroupedContextModelLogger


def build_cached_dataset(args, runtime):
    if args.video_light_augmentation_enabled:
        raise ValueError("An immutable VAE cache is incompatible with online pixel augmentation.")
    return CachedDataset(original_build_dataset(args, runtime))


class SafeStagedLogger(original_staged_logger):
    def save_model(self, accelerator, model, file_name):
        unwrapped = accelerator.unwrap_model(model)
        model_trainable = any(
            p.requires_grad for name, p in unwrapped.named_parameters()
            if not name.startswith(("friction_context_table.", "background_context_table."))
        )
        if model_trainable:
            return super().save_model(accelerator, model, file_name)
        # Context-only saves do not have a .safetensors file to publish. Keep
        # their C tables without trying to stage a nonexistent model checkpoint.
        return original_grouped_logger.save_model(self, accelerator, model, file_name)

    def on_step_end(self, accelerator, model, save_steps=None, **kwargs):
        now = time.perf_counter()
        self.pending_seconds += now - self.last_update_at
        self.pending_updates += 1
        result = super().on_step_end(accelerator, model, save_steps, **kwargs)
        if self.num_steps % max(1, self.log_steps) == 0:
            if accelerator.is_main_process:
                fetch = self.cached_dataset.fetch_seconds - self.last_fetch_seconds
                hits = self.cache_state["hits"] - self.last_hits
                record = {
                    "step": self.num_steps, "updates": self.pending_updates,
                    "seconds_per_update_excluding_save": self.pending_seconds / self.pending_updates,
                    "cpu_sample_fetch_seconds_per_update": fetch / self.pending_updates,
                    "vae_hits_per_update": hits / self.pending_updates,
                    "microbatch": 4, "per_gpu_samples": 24,
                    "world_size": accelerator.num_processes,
                    "loss": float(kwargs["loss"].detach().float().cpu()),
                }
                emit("training_timing", **record)
                with (Path(self.output_path) / "timings.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
            self.pending_seconds = 0.0
            self.pending_updates = 0
            self.last_fetch_seconds = self.cached_dataset.fetch_seconds
            self.last_hits = self.cache_state["hits"]
        self.last_update_at = time.perf_counter()
        return result


def launch_cached(accelerator, dataset, model, logger, args):
    if int(args.grouped_context_tensor_batch_size) != 4:
        raise ValueError("This experiment requires tensor microbatch size four.")
    if (args.grouped_context_friction_groups_per_update, args.grouped_context_actions_per_update,
            args.grouped_context_microbatches_per_update) != (4, 6, 24):
        raise ValueError("The local logical batch must be four groups x six actions = 24 samples.")
    allowed = {id(p) for p in model.parameters() if p.requires_grad}
    if any(p.requires_grad for p in model.pipe.vae.parameters()):
        raise ValueError("Only a frozen VAE may use the immutable latent cache.")

    def set_grad(phase_model, phase, freeze_background=False):
        original_set_grad(phase_model, phase, freeze_background=freeze_background)
        for parameter in phase_model.parameters():
            if id(parameter) not in allowed:
                parameter.requires_grad_(False)
        accelerator.unwrap_model(phase_model).pipe.vae.eval()

    trainer._set_curriculum_requires_grad = set_grad
    state = {"index": None, "call": 0, "preparing": True, "hits": 0}
    latents = {}
    original_inputs = model.get_pipeline_inputs
    original_encode = model.pipe.vae.encode

    def inputs(data):
        state["index"] = int(data["_cache_index"])
        state["call"] = 0
        return original_inputs(data)

    def encode(*values, **kwargs):
        key = (state["index"], state["call"])
        state["call"] += 1
        if state["preparing"]:
            result = original_encode(*values, **kwargs)
            latents[key] = result.detach().cpu()
            return result
        if key not in latents:
            raise RuntimeError(f"Missing immutable VAE cache entry: {key}; refusing an I/O fallback.")
        state["hits"] += 1
        # Always give the pipeline its own GPU tensor; never modify CPU cache.
        return latents[key].to(device=model.pipe.device, non_blocking=True)

    model.get_pipeline_inputs = inputs
    model.pipe.vae.encode = encode
    model.to(accelerator.device)
    order = trainer._nested_uniform_group_order(
        len(model.friction_context_table.friction_values),
        args.grouped_context_curriculum_initial_groups,
        args.grouped_context_curriculum_total_groups,
    )
    smoke = os.environ.get("MF_SMOKE", "0") == "1"
    wanted = set(order) if smoke else set(range(100))
    indices = [i for i, row in enumerate(dataset.data) if int(row["environment_group_id"]) in wanted]
    if not indices:
        raise ValueError("No episodes selected for VAE cache preparation.")
    latent_root = ROOT / "input_cache/vae"
    latent_root.mkdir(parents=True, exist_ok=True)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(accelerator.device)
    was_training = model.training
    started = time.monotonic()
    model.eval()
    try:
        with torch.no_grad():
            for count, index in enumerate(indices[accelerator.process_index::accelerator.num_processes], 1):
                model._prepare_pipeline_inputs(dataset[index])
                sample_latents = [latents.pop((index, call)) for call in range(state["call"])]
                if len(sample_latents) != 2:
                    raise RuntimeError(f"Expected clip and first-frame VAE outputs, got {len(sample_latents)}.")
                target = latent_root / f"episode_{index:06d}.pt"
                temporary = target.with_suffix(f".partial-{accelerator.process_index}")
                torch.save(sample_latents, temporary)
                os.replace(temporary, target)
                if count % 25 == 0:
                    emit("vae_precompute", rank=accelerator.process_index, clips=count,
                         seconds=time.monotonic() - started)
        accelerator.wait_for_everyone()
        for index in indices:
            outputs = torch.load(latent_root / f"episode_{index:06d}.pt", map_location="cpu", weights_only=True)
            for call, value in enumerate(outputs):
                latents[index, call] = value.pin_memory()
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, accelerator.device)
        model.train(was_training)
        model.pipe.vae.eval()
    state["preparing"] = False
    if len(latents) != len(indices) * 2:
        raise RuntimeError("The VAE cache is incomplete.")
    emit("vae_cache_ready", rank=accelerator.process_index, episodes=len(indices),
         entries=len(latents), pinned_bytes=sum(v.numel() * v.element_size() for v in latents.values()),
         seconds=time.monotonic() - started)
    if accelerator.is_main_process:
        plan = {
            "group_order": order, "active_limit": int(args.grouped_context_curriculum_total_groups),
            "main_camera": "observation.images.image", "microbatch": 4,
            "local_logical_batch": 24, "global_logical_batch": 24 * accelerator.num_processes,
            "milestone_step": 6 if smoke else 7300,
            "post_curriculum": "200 all_context, 200 model, repeat",
            "vae_cache_entries": len(latents), "noise_and_timestep_cache": False,
        }
        (Path(logger.output_path) / "curriculum_schedule.json").write_text(json.dumps(plan, indent=2))
    logger.cached_dataset = dataset
    logger.cache_state = state
    logger.last_fetch_seconds = dataset.fetch_seconds
    logger.last_hits = state["hits"]
    logger.pending_seconds = 0.0
    logger.pending_updates = 0
    logger.last_update_at = time.perf_counter()
    original_launch(accelerator, dataset, model, logger, args)
    accelerator.wait_for_everyone()
    if smoke and accelerator.is_main_process:
        protected = Path(logger.output_path) / "protected_checkpoints/step-6"
        artifacts = [protected / "step-6.safetensors", protected / "step-6.context_table.json", protected / ".complete"]
        if not all(p.is_file() and p.stat().st_size > 0 for p in artifacts):
            raise RuntimeError("The smoke run did not produce its permanently protected model/C pair.")
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise RuntimeError("The smoke run produced non-finite model parameters.")
        result = {"status": "passed", "updates": 6, "microbatch": 4,
                  "vae_cache_hits": state["hits"], "protected_checkpoint": str(protected)}
        (Path(logger.output_path) / "SMOKE_PASSED.json").write_text(json.dumps(result, indent=2))
        emit("smoke_passed", **result)


trainer.build_dataset = build_cached_dataset
trainer.launch_curriculum_grouped_stage1 = launch_cached
trainer.StagedGroupedContextModelLogger = SafeStagedLogger

if os.environ.get("MF_SMOKE", "0") == "1":
    sys.argv += [
        "--grouped_context_curriculum_total_groups", "12",
        "--grouped_context_curriculum_initial_model_steps", "1",
        "--grouped_context_curriculum_new_context_steps", "1",
        "--grouped_context_curriculum_all_context_steps", "1",
        "--grouped_context_curriculum_model_steps", "1",
        "--grouped_context_structured_updates", "6",
        "--grouped_context_protected_checkpoint_steps", "6",
        "--grouped_context_model_phase_checkpoint_policy", "cycle_end",
        "--save_steps", "3", "--log_steps", "1",
    ]

trainer.main()

