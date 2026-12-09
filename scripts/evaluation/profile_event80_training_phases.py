#!/usr/bin/env python3
"""Benchmark-only phase timing for the existing Event80 training runners.

This module wraps calls without changing inputs, losses, gradients, or outputs.
Each timed region synchronizes CUDA, so timings are diagnostic rather than a
replacement for the uninstrumented throughput benchmark.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from functools import wraps
import importlib
import json
from pathlib import Path
import sys
import time

import torch
from accelerate import Accelerator


class PhaseTimer:
    def __init__(self, method: str, trace: Path) -> None:
        self.method = method
        self.trace = trace
        self.update = 0
        self.reset()

    @staticmethod
    def sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def reset(self) -> None:
        self.started = None
        self.durations = defaultdict(float)
        self.counts = defaultdict(int)

    def timed(self, label, function, *args, **kwargs):
        self.sync()
        started = time.perf_counter()
        if self.started is None:
            self.started = started
        try:
            return function(*args, **kwargs)
        finally:
            self.sync()
            self.durations[label] += time.perf_counter() - started
            self.counts[label] += 1

    def zero_grad(self, function, *args, **kwargs):
        result = function(*args, **kwargs)
        self.sync()
        self.reset()
        self.started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return result

    def optimizer_step(self, function, *args, **kwargs):
        result = self.timed("optimizer_step", function, *args, **kwargs)
        if not self.counts["model_forward"]:
            return result
        self.update += 1
        finished = time.perf_counter()
        additive = (
            "model_forward", "backward", "support_visual", "dataset_getitem",
            "optimizer_step",
        )
        row = {
            "method": self.method,
            "optimizer_step": self.update,
            "profile_window_s": finished - self.started,
            "unattributed_s": (finished - self.started) - sum(
                self.durations[name] for name in additive
            ),
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated() / 2**30
                if torch.cuda.is_available() else 0.0
            ),
        }
        for name in (
            *additive, "support_projection", "dino_backbone",
            "dataset_video_operator", "dataset_action_operator", "dataset_main_operator",
        ):
            row[f"{name}_s"] = self.durations[name]
            row[f"{name}_calls"] = self.counts[name]
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        with self.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.reset()
        return result


def patch_method(owner, name: str, timer: PhaseTimer, label: str) -> None:
    original = getattr(owner, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return timer.timed(label, original, *args, **kwargs)

    setattr(owner, name, wrapped)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("standard", "ours", "dino"), required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded.pop(0)

    timer = PhaseTimer(args.method, args.trace)
    modules = {
        "standard": ("scripts.train", "WanTrainingModule"),
        "ours": ("scripts.train_stage1_grouped_context", "GroupedContextStage1Module"),
        "dino": ("scripts.methods.train_dinov2_event80", "DINOv2WanTrainingModule"),
    }
    module_name, model_class_name = modules[args.method]
    module = importlib.import_module(module_name)
    patch_method(getattr(module, model_class_name), "forward", timer, "model_forward")
    patch_method(Accelerator, "backward", timer, "backward")

    if args.method in ("ours", "dino"):
        from wan_video_action.data.unified_dataset import RoboTwinUnifiedDataset

        original_dataset_init = RoboTwinUnifiedDataset.__init__

        @wraps(original_dataset_init)
        def timed_dataset_init(dataset, *call_args, **call_kwargs):
            original_dataset_init(dataset, *call_args, **call_kwargs)
            original_main_operator = dataset.main_data_operator

            @wraps(original_main_operator)
            def timed_main_operator(*operator_args, **operator_kwargs):
                return timer.timed(
                    "dataset_main_operator", original_main_operator,
                    *operator_args, **operator_kwargs,
                )

            dataset.main_data_operator = timed_main_operator
            for key, original_operator in tuple(dataset.special_operator_map.items()):
                label = f"dataset_{key}_operator"

                def make_operator(function, phase):
                    @wraps(function)
                    def timed_operator(*operator_args, **operator_kwargs):
                        return timer.timed(
                            phase, function, *operator_args, **operator_kwargs,
                        )

                    return timed_operator

                dataset.special_operator_map[key] = make_operator(original_operator, label)

        RoboTwinUnifiedDataset.__init__ = timed_dataset_init
        patch_method(RoboTwinUnifiedDataset, "__getitem__", timer, "dataset_getitem")

    original_zero_grad = torch.optim.Optimizer.zero_grad

    @wraps(original_zero_grad)
    def timed_zero_grad(optimizer, *call_args, **call_kwargs):
        return timer.zero_grad(original_zero_grad, optimizer, *call_args, **call_kwargs)

    torch.optim.Optimizer.zero_grad = timed_zero_grad
    for optimizer_class in (torch.optim.Adam, torch.optim.AdamW):
        original_step = optimizer_class.step

        def make_step(function):
            @wraps(function)
            def timed_step(optimizer, *call_args, **call_kwargs):
                return timer.optimizer_step(function, optimizer, *call_args, **call_kwargs)

            return timed_step

        optimizer_class.step = make_step(original_step)

    if args.method == "dino":
        from wan_video_action.methods.baselines.dinov2_amortized import (
            DINOv2AmortizedContextEncoder,
        )

        patch_method(
            DINOv2AmortizedContextEncoder, "extract_visual_features",
            timer, "support_visual",
        )
        patch_method(
            DINOv2AmortizedContextEncoder, "project_supports",
            timer, "support_projection",
        )
        from transformers.models.dinov2.modeling_dinov2 import Dinov2Model

        patch_method(Dinov2Model, "forward", timer, "dino_backbone")

    sys.argv = [module.__file__, *forwarded]
    if args.method == "standard":
        # scripts/train.py keeps its launcher in a __main__ guard rather than
        # a callable main(). Execute only that guard in the already-imported,
        # already-wrapped module namespace; do not redefine the model class.
        tree = ast.parse(Path(module.__file__).read_text())
        guards = [
            node for node in tree.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ]
        if len(guards) != 1:
            raise RuntimeError(f"Expected one __main__ guard in {module.__file__}")
        body = ast.fix_missing_locations(ast.Module(body=guards[0].body, type_ignores=[]))
        exec(compile(body, module.__file__, "exec"), module.__dict__)
    else:
        module.main()


if __name__ == "__main__":
    main()
