#!/usr/bin/env python3
"""Resolve a real model/C snapshot without trusting legacy completion markers.

During C-only phases, the predictive weights are frozen.  A newer saved C table
can therefore be paired exactly with the preceding model-phase-end checkpoint.
This is an on-demand storage reader/exporter, not a monitoring process.  It never
changes the producer's files, configuration, or running process.

Example:
  python scripts/evaluation/resolve_cached_mainview_checkpoint.py --run OUTPUT
  python scripts/evaluation/resolve_cached_mainview_checkpoint.py --run OUTPUT \
      --materialize NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np
from safetensors import safe_open
import yaml


def flat(config):
    result = {}
    for key, value in config.items():
        result.update(flat(value) if isinstance(value, dict) else {key: value})
    return result


def frozen_anchor(step, config):
    """Return the last required model update, or None if this is a model phase."""
    initial = int(config["grouped_context_curriculum_initial_model_steps"])
    first_groups = int(config["grouped_context_curriculum_initial_groups"])
    added = int(config["grouped_context_curriculum_add_groups"])
    total = int(config["grouped_context_curriculum_total_groups"])
    new = int(config["grouped_context_curriculum_new_context_steps"])
    context = int(config["grouped_context_curriculum_all_context_steps"])
    model = int(config["grouped_context_curriculum_model_steps"])
    cycles = int(config.get("grouped_context_curriculum_activation_interval", 2))
    if config.get("grouped_context_curriculum_variant", "default") != "default":
        raise ValueError("This resolver only supports the default C/model curriculum")
    if cycles != 2 or min(first_groups, added, total, new, context, model) <= 0:
        raise ValueError("Unsupported default curriculum durations or activation interval")
    if step <= initial:
        return None
    rounds = 1 + math.ceil(max(total - first_groups, 0) / added)
    period = new + 2 * (context + model)
    curriculum_end = initial + rounds * period
    if step <= curriculum_end:
        round_index, local = divmod(step - initial - 1, period)
        start = initial + round_index * period
        if local < new + context:
            return start
        if local < new + context + model:
            return None
        if local < new + 2 * context + model:
            return start + new + context + model
        return None
    post_context = int(config["grouped_context_post_curriculum_cycle_steps"])
    if post_context <= 0:
        return None
    index, local = divmod(step - curriculum_end - 1, post_context + model)
    return curriculum_end + index * (post_context + model) if local < post_context else None


def read_table(path):
    value = json.loads(path.read_text())
    records = value["records"]
    contexts = np.asarray([row["context"] for row in records], dtype=np.float32)
    friction = np.asarray([row["friction_mu"] for row in records], dtype=np.float32)
    if (not len(records) or len(set(friction.tolist())) != len(records)
            or not np.isfinite(contexts).all() or not np.isfinite(friction).all()
            or list(contexts.shape) != value["context_shape"]):
        raise ValueError(f"Invalid context snapshot: {path}")
    if value.get("background_context_table"):
        raise ValueError("Background-table runs require a separate paired-state resolver")
    return friction, contexts.shape


def model_matches(path, table):
    friction, _ = read_table(table)
    with safe_open(path, framework="np") as handle:
        key = "friction_context_table.friction_values"
        if key not in handle.keys():
            return False
        reference = handle.get_tensor(key)
    return reference.shape == friction.shape and np.array_equal(reference, friction)


def resolve(run, requested_step=None):
    config = flat(yaml.safe_load((run / "config.yaml").read_text()))
    models = {}
    for path in list(run.glob("step-*.safetensors")) + list(run.glob("protected_checkpoints/step-*/step-*.safetensors")):
        match = re.fullmatch(r"step-(\d+)\.safetensors", path.name)
        if not match:
            continue
        step = int(match[1])
        table = path.with_suffix(".context_table.json")
        if table.is_file() and model_matches(path, table):
            models[step] = path
    if not models:
        raise RuntimeError("No real, readable model/context pair exists; marker files are insufficient")
    tables = list(run.glob("step-*.context_table.json"))
    tables += list(run.glob("phase-*-step-*.context_table.json"))
    tables += [path.with_suffix(".context_table.json") for path in models.values()]
    candidates = []
    for table in tables:
        match = re.search(r"step-(\d+)", table.name)
        if not match:
            continue
        step = int(match[1])
        if requested_step is not None and step != requested_step:
            continue
        if step in models and model_matches(models[step], table):
            model_step = step
        else:
            boundary = frozen_anchor(step, config)
            if boundary is None:
                continue
            available = [n for n in models if boundary <= n <= step]
            if not available:
                continue
            model_step = max(available)
            if not model_matches(models[model_step], table):
                continue
        candidates.append({
            "format_version": 1, "logical_step": step, "model_step": model_step,
            "model": str(models[model_step].resolve()), "context_table": str(table.resolve()),
            "deduplicated_frozen_model": model_step != step,
            "optimizer_state_included": False,
            "scope": "Exact predictive-model weights and saved C table; not an optimizer-state resume",
        })
    if not candidates:
        raise RuntimeError("No snapshot can be proved to have matching, unchanged model weights")
    return max(candidates, key=lambda item: (
        item["logical_step"], not item["deduplicated_frozen_model"],
        Path(item["context_table"]).name.startswith("step-")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--materialize", type=Path)
    args = parser.parse_args()
    pair = resolve(args.run.resolve(), args.step)
    if args.materialize is not None:
        destination = args.materialize.resolve()
        destination.mkdir(parents=True, exist_ok=False)
        name = f"step-{pair['logical_step']}"
        model = destination / (name + ".safetensors")
        context = destination / (name + ".context_table.json")
        # Same-filesystem hard links retain the immutable weights even after
        # producer retention prunes its original path.  No source is modified.
        os.link(pair["model"], model)
        shutil.copy2(pair["context_table"], context)
        if not model_matches(model, context):
            raise RuntimeError("Materialized model/context snapshot failed validation")
        pair.update(materialized_model=str(model), materialized_context_table=str(context))
        (destination / "checkpoint_pair.json").write_text(json.dumps(pair, indent=2) + "\n")
    print(json.dumps(pair, indent=2))


if __name__ == "__main__":
    main()
