#!/usr/bin/env python3
"""Isolated Event80 benchmark: cache support-written TTT states per denoising level.

This does not change the formal TTT inference implementation or its checkpoint.
For K>1, supports are scanned in the supplied order at each timestep; every
query starts from the same cached post-support state and runs its own causal scan.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.infer import _parse_sample_indices, _run_autoregressive, build_infer_dataset, prepare_sample_for_rollout
from scripts.methods.infer_ttt_kvb_event80 import build_training_faithful_model
from scripts.methods.infer_ttt_kvb_oneminute_event80 import (
    SameTimestepSupportQueryModelFn,
    _prepare_support_model_inputs,
    parse_args,
)
from wan_video_action.utils import set_global_seed


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


class CachedSupportModelFn:
    def __init__(self, controller, original_model_fn, cache):
        self.controller = controller
        self.original_model_fn = original_model_fn
        self.cache = cache
        self.calls = 0

    def __call__(self, *args, **query_inputs):
        timestep = query_inputs.get("timestep")
        if not isinstance(timestep, torch.Tensor):
            raise RuntimeError("Query model call has no tensor timestep")
        key = float(timestep.detach().float().reshape(-1)[0].item())
        if key not in self.cache:
            raise RuntimeError(f"No precomputed support fast state for timestep {key}")
        self.controller.reset(batch_size=1)
        try:
            # The fast-weight update returns new tensors. The cached values are
            # detached leaves, never modified by this query's causal scan.
            self.controller._states = {
                layer: state.detached(requires_grad=True)
                for layer, state in self.cache[key].items()
            }
            with self.controller.causal_scan(differentiable=False):
                output = self.original_model_fn(*args, **query_inputs)
            self.calls += 1
            return output
        finally:
            self.controller.clear()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    result_dir = Path(os.environ["EFF_RESULT_DIR"])
    result_dir.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.output_path)
    video_dir.mkdir(parents=True, exist_ok=True)

    support_indices = list(_parse_sample_indices(args.support_indices))
    query_indices = list(_parse_sample_indices(args.sample_indices))
    if len(support_indices) != 4 or len(query_indices) != 5:
        raise ValueError("Benchmark requires four candidate supports and five fixed queries")
    if set(support_indices) & set(query_indices):
        raise ValueError("Support and query indices must be disjoint")
    if int(args.num_inference_steps) != 25:
        raise ValueError("Benchmark expects the formal 25 denoising steps")

    dataset = build_infer_dataset(args)
    samples = {index: dataset[index] for index in set(support_indices + query_indices)}
    environment_ids = {int(sample[args.ttt_environment_key]) for sample in samples.values()}
    if len(environment_ids) != 1:
        raise ValueError(f"All clips must share one environment, got {environment_ids}")
    environment_id = next(iter(environment_ids))

    model, installation = build_training_faithful_model(args)
    pipe = model.pipe
    pipe.load_models_to_device(pipe.in_iteration_models)
    pipe.scheduler.set_timesteps(25, denoising_strength=1.0, shift=5.0)
    timesteps = [
        timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        for timestep in pipe.scheduler.timesteps
    ]
    if len(timesteps) != 25:
        raise RuntimeError(f"Expected 25 scheduler timesteps, got {len(timesteps)}")
    controller = installation.controller
    original_model_fn = pipe.model_fn
    rows = []

    # Exclude model loading and first-kernel startup from all measured K values.
    warmup_inputs, warmup_latents, warmup_noise = _prepare_support_model_inputs(
        model,
        samples[support_indices[0]],
        noise_seed=int(args.seed) + int(args.ttt_support_noise_seed_offset) + environment_id,
    )
    warmup = SameTimestepSupportQueryModelFn(
        pipe=pipe, controller=controller, original_model_fn=original_model_fn,
        support_model_inputs=warmup_inputs, support_input_latents=warmup_latents,
        support_noise=warmup_noise,
    )
    controller.reset(batch_size=1)
    with controller.causal_scan(differentiable=False), torch.no_grad():
        original_model_fn(**warmup._support_call_inputs(timesteps[0]))
    controller.clear()
    del warmup, warmup_inputs, warmup_latents, warmup_noise
    sync()

    for k in (1, 2, 4):
        selected = support_indices[:k]
        torch.cuda.reset_peak_memory_stats()
        sync()
        encode_start = time.perf_counter()
        prepared = []
        for position, index in enumerate(selected):
            inputs, latents, noise = _prepare_support_model_inputs(
                model,
                samples[index],
                noise_seed=(
                    int(args.seed) + int(args.ttt_support_noise_seed_offset)
                    + environment_id + position
                ),
            )
            prepared.append(SameTimestepSupportQueryModelFn(
                pipe=pipe, controller=controller, original_model_fn=original_model_fn,
                support_model_inputs=inputs, support_input_latents=latents,
                support_noise=noise,
            ))
        sync()
        encode_s = time.perf_counter() - encode_start

        sync()
        cache_start = time.perf_counter()
        cache = {}
        for timestep in timesteps:
            key = float(timestep.detach().float().reshape(-1)[0].item())
            if key in cache:
                raise RuntimeError(f"Duplicate scheduler timestep {key}")
            controller.reset(batch_size=1)
            try:
                with torch.no_grad():
                    for support in prepared:
                        with controller.causal_scan(differentiable=False):
                            original_model_fn(**support._support_call_inputs(timestep))
                cache[key] = {
                    layer: state.detached(requires_grad=False)
                    for layer, state in controller._states.items()
                }
            finally:
                controller.clear()
        sync()
        precompute_s = time.perf_counter() - cache_start
        prepare_peak_gib = peak_gib()
        cached_bytes = sum(
            tensor.numel() * tensor.element_size()
            for states in cache.values() for state in states.values()
            for tensor in state.tensors
        )
        if len(cache) != 25 or not cached_bytes:
            raise RuntimeError("TTT fast-state cache is incomplete")

        del prepared
        torch.cuda.reset_peak_memory_stats()
        cached_model_fn = CachedSupportModelFn(controller, original_model_fn, cache)
        pipe.model_fn = cached_model_fn
        query_times = []
        try:
            for index in query_indices:
                sample = prepare_sample_for_rollout(samples[index], index, pipe, args)
                sample["output_path"] = str(video_dir / f"k{k}" / f"sample_{index:04d}.mp4")
                sync()
                query_start = time.perf_counter()
                with torch.no_grad():
                    _run_autoregressive(pipe=pipe, sample=sample, args=args)
                sync()
                query_times.append(time.perf_counter() - query_start)
        finally:
            pipe.model_fn = original_model_fn
            controller.clear()
        if cached_model_fn.calls != 25 * len(query_indices):
            raise RuntimeError(
                f"Expected {25 * len(query_indices)} cached model calls, "
                f"got {cached_model_fn.calls}"
            )
        row = {
            "method": "ttt_cached_timestep_states",
            "support_k": k,
            "support_indices": json.dumps(selected),
            "query_indices": json.dumps(query_indices),
            "support_encode_s": round(encode_s, 4),
            "fast_state_precompute_s": round(precompute_s, 4),
            "total_prepare_s": round(encode_s + precompute_s, 4),
            "prepare_peak_allocated_gib": round(prepare_peak_gib, 4),
            "cached_state_gib": round(cached_bytes / 2**30, 4),
            "query_rollout_total_s": round(sum(query_times), 4),
            "query_rollout_mean_s": round(sum(query_times) / len(query_times), 4),
            "query_peak_allocated_gib": round(peak_gib(), 4),
            "query_rollout_times_s": json.dumps([round(value, 4) for value in query_times]),
            "cached_model_calls": cached_model_fn.calls,
        }
        rows.append(row)
        print("[benchmark_k_done] " + json.dumps(row, sort_keys=True), flush=True)
        del cache, cached_model_fn
        torch.cuda.empty_cache()

    with (result_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (result_dir / "protocol.json").write_text(json.dumps({
        "method": "ttt_kqv_oneminute_forward",
        "change": "precompute_post_support_fast_states_once_per_denoising_timestep",
        "checkpoint": args.ttt_checkpoint_path,
        "support_candidates": support_indices,
        "query_indices": query_indices,
        "denoising_steps": 25,
        "support_policy": "ordered_causal_scan_at_same_timestep",
        "query_policy": "independent_branch_from_cached_post_support_state_then_causal_scan",
        "model_load_in_timing": False,
        "dataset_read_in_timing": False,
        "video_encoding_in_query_timing": True,
    }, indent=2))
    (result_dir / "complete").touch()


if __name__ == "__main__":
    main()
