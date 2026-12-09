#!/usr/bin/env python3
"""Benchmark-only pure-generation timing for the cached-TTT K sweep."""

from __future__ import annotations

import csv
from functools import wraps
import json
import os
from pathlib import Path
import re
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.infer as base_infer
from scripts.evaluation import benchmark_event80_ttt_cached_levels as benchmark


result_dir = Path(os.environ["EFF_RESULT_DIR"])
result_dir.mkdir(parents=True, exist_ok=True)
trace_path = result_dir / "core_trace.jsonl"
current = {"k": None, "sample_index": None}


def measured(phase, function, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ended = time.perf_counter()
        row = {
            "phase": phase,
            "support_k": current["k"],
            "sample_index": current["sample_index"],
            "start_s": started,
            "end_s": ended,
            "duration_s": ended - started,
        }
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


original_save_video = base_infer.save_video


@wraps(original_save_video)
def timed_save_video(*args, **kwargs):
    return measured("video_write", original_save_video, *args, **kwargs)


base_infer.save_video = timed_save_video
original_rollout = benchmark._run_autoregressive


@wraps(original_rollout)
def timed_rollout(*args, **kwargs):
    pipe = kwargs.get("pipe", args[0] if args else None)
    sample = kwargs.get("sample", args[1] if len(args) > 1 else None)
    if pipe is None or sample is None:
        raise RuntimeError("Cached-TTT rollout requires pipe and sample")
    output = str(sample["output_path"])
    match = re.search(r"(?:^|/)k([124])(?:/|$)", output)
    if match is None:
        raise RuntimeError(f"Cannot find support K in output path: {output}")
    current["k"] = int(match.group(1))
    current["sample_index"] = int(sample["sample_index"])
    pipe_class = type(pipe)
    original_call = pipe_class.__call__

    @wraps(original_call)
    def timed_pipeline_call(instance, *pipe_args, **pipe_kwargs):
        return measured("generation_core", original_call, instance, *pipe_args, **pipe_kwargs)

    pipe_class.__call__ = timed_pipeline_call
    try:
        return measured("query_rollout", original_rollout, *args, **kwargs)
    finally:
        pipe_class.__call__ = original_call
        current["k"] = None
        current["sample_index"] = None


benchmark._run_autoregressive = timed_rollout
benchmark.main()

events = [json.loads(line) for line in trace_path.read_text().splitlines()]
rows = []
for k in (1, 2, 4):
    item = {"support_k": k}
    for phase in ("query_rollout", "generation_core", "video_write"):
        selected = [row for row in events if row["support_k"] == k and row["phase"] == phase]
        item[f"{phase}_calls"] = len(selected)
        item[f"{phase}_total_s"] = round(sum(row["duration_s"] for row in selected), 4)
        item[f"{phase}_mean_s"] = round(
            item[f"{phase}_total_s"] / len(selected), 4
        ) if selected else None
    if item["query_rollout_calls"] != 5 or item["generation_core_calls"] < 5:
        raise RuntimeError(f"Incomplete cached-TTT core trace for K={k}: {item}")
    rows.append(item)
with (result_dir / "core_summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
