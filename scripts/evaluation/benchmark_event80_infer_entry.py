#!/usr/bin/env python3
"""Opt-in timing of an unchanged Event80 inference entry point.

The wrappers synchronize CUDA and observe timings/memory; model inputs, outputs,
optimizer state, checkpoints, and context tables are not modified.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from functools import wraps
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("ours", "lora", "standard", "dino", "ttt"), required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded.pop(0)
    args.trace.parent.mkdir(parents=True, exist_ok=True)

    def measured(phase, function, *fn_args, reset_peak=True, **fn_kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            if reset_peak:
                torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = function(*fn_args, **fn_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ended = time.perf_counter()
        row = {
            "method": args.method,
            "phase": phase,
            "start_s": started,
            "end_s": ended,
            "duration_s": ended - started,
            "allocated_bytes": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
            "max_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "max_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
        }
        with args.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        return result

    module_name = {
        "ours": "scripts.infer_stage2_ttt",
        "lora": "scripts.methods.infer_lora_tta_event80",
        "standard": "scripts.infer",
        "dino": "scripts.methods.infer_dinov2_event80",
        "ttt": "scripts.methods.infer_ttt_kvb_oneminute_event80",
    }[args.method]
    module = importlib.import_module(module_name)

    # _run_autoregressive includes MP4 encoding. Keep the original rollout
    # timing, but also record the actual pipeline generation and video write
    # separately. The dataset item is loaded before _run_autoregressive.
    base_infer = importlib.import_module("scripts.infer")
    original_save_video = base_infer.save_video

    @wraps(original_save_video)
    def timed_save_video(*call_args, **call_kwargs):
        return measured(
            "video_write", original_save_video, *call_args,
            reset_peak=False, **call_kwargs,
        )

    base_infer.save_video = timed_save_video

    if args.method == "ours":
        original_adapt = module._adapt_ttt_state

        @wraps(original_adapt)
        def timed_adapt(*call_args, **call_kwargs):
            return measured("support_adaptation", original_adapt, *call_args, **call_kwargs)

        module._adapt_ttt_state = timed_adapt

    if hasattr(module, "_run_autoregressive"):
        original_rollout = module._run_autoregressive

        @wraps(original_rollout)
        def timed_rollout(*call_args, **call_kwargs):
            pipe = call_kwargs.get("pipe", call_args[0] if call_args else None)
            if pipe is None:
                raise RuntimeError("Cannot identify the inference pipeline")
            pipe_class = type(pipe)
            original_call = pipe_class.__call__

            @wraps(original_call)
            def timed_pipeline_call(instance, *pipe_args, **pipe_kwargs):
                return measured(
                    "generation_core", original_call, instance, *pipe_args,
                    reset_peak=False, **pipe_kwargs,
                )

            pipe_class.__call__ = timed_pipeline_call
            try:
                return measured(
                    "query_rollout", original_rollout, *call_args,
                    reset_peak=True, **call_kwargs,
                )
            finally:
                pipe_class.__call__ = original_call

        module._run_autoregressive = timed_rollout

    if args.method == "dino":
        encoder_class = module.DINOv2AmortizedContextEncoder
        for name, phase in (
            ("extract_visual_features", "support_visual_encoder"),
            ("project_supports", "support_action_projection"),
        ):
            original = getattr(encoder_class, name)

            def make_timed(method, label):
                @wraps(method)
                def timed(*call_args, **call_kwargs):
                    return measured(label, method, *call_args, **call_kwargs)

                return timed

            setattr(encoder_class, name, make_timed(original, phase))

    if args.method == "ttt":
        original_prep = module._prepare_support_model_inputs

        @wraps(original_prep)
        def timed_prep(*call_args, **call_kwargs):
            return measured("support_preparation", original_prep, *call_args, **call_kwargs)

        module._prepare_support_model_inputs = timed_prep

    sys.argv = [module.__file__, *forwarded]
    measured("process_main_including_load", module.main, reset_peak=False)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
