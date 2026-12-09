#!/usr/bin/env python3
"""Event80 oracle mu->Z32 ablation with the reference sampler and phases."""
from __future__ import annotations

import contextlib
import json
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import accelerate
import numpy as np
import torch
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from train import WanTrainingModule, wan_parser
from train_stage1_grouped_context import (
    _curriculum_phase_for_step, _metadata_index, _nested_uniform_group_order,
    _sample_update_indices, add_grouped_context_config, build_dataset,
)
from wan_video_action.parsers import merge_yaml_and_args, prepare_runtime_config
from wan_video_action.utils import set_global_seed


def parse_args():
    parser = add_grouped_context_config(wan_parser())
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    return merge_yaml_and_args(args.config, parser, args) if args.config else args


def prepare_metadata(args):
    path = Path(args.dataset_metadata_path)
    source = path.with_name("train.jsonl")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len(rows) != 800 or len({row["friction_mu"] for row in rows}) != 80:
        raise ValueError("Expected the unchanged single-background Event80 80x10 metadata.")
    for row in rows:
        if (row["start_frame"], row["end_frame"], row["length"]) != (65, 105, 41):
            raise ValueError("Oracle ablation must use frames 65-105 (41 frames).")
        mu = float(row["friction_mu"])
        if not np.isfinite(mu) or mu < 0:
            raise ValueError(f"Invalid physical friction {mu}.")
        row["physical_context"] = [mu]
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if not path.is_file() or path.read_text() != text:
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temporary.write_text(text)
        os.replace(temporary, path)
    return rows


def reference_order(args):
    import yaml
    reference = yaml.safe_load((ROOT / "configs/methods/event80/manifests/ours_88823_step7272_active35.yaml").read_text())
    order = _nested_uniform_group_order(80, 5, 35)
    if sorted(order) != sorted(reference["selection"]["active_environment_ids"]):
        raise ValueError("Curriculum differs from the reference active-35 pool.")
    return order


class OracleTrainingModule(WanTrainingModule):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        encoder = self.pipe.physical_context_encoder
        if encoder is None or encoder.oracle_mapper is None or encoder.context_dim != 32:
            raise ValueError("Oracle ablation requires the shared mu->Z32 mapper.")
        encoder.default_context.requires_grad_(False)
        # Capture once, before alternating freezes. Every save contains both
        # mapper and backbone, even if either is frozen at the saving step.
        self.checkpoint_names = {name for name, p in self.named_parameters() if p.requires_grad}

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        return {
            (key[len(remove_prefix):] if remove_prefix and key.startswith(remove_prefix) else key): value
            for key, value in state_dict.items() if key in self.checkpoint_names
        }


def set_phase(model, phase, step):
    mapper_prefix = "pipe.physical_context_encoder.oracle_mapper."
    for name, parameter in model.named_parameters():
        enabled = name in model.checkpoint_names
        if enabled:
            is_mapper = name.startswith(mapper_prefix)
            enabled = (phase == "model" and (not is_mapper or step <= 300)) or (
                phase in ("new_context", "all_context") and is_mapper
            )
        parameter.requires_grad_(enabled)


def save_checkpoint(accelerator, model, args, step, order, all_mus):
    accelerator.wait_for_everyone()
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        exported = unwrapped.export_trainable_state_dict(state, remove_prefix=args.remove_prefix_in_ckpt)
        if not any("oracle_mapper.net.0.weight" in name for name in exported):
            raise RuntimeError("Refusing to save a checkpoint without the oracle mapper.")
        destination = Path(args.output_path)
        destination.mkdir(parents=True, exist_ok=True)
        model_path = destination / f"step-{step}.safetensors"
        temporary = model_path.with_name(f".{model_path.name}.partial")
        save_file({name: tensor.detach().cpu().contiguous() for name, tensor in exported.items()}, str(temporary))
        os.replace(temporary, model_path)
        mapper = unwrapped.pipe.physical_context_encoder.oracle_mapper
        parameter = next(mapper.parameters())
        with torch.no_grad():
            contexts = mapper(torch.tensor(all_mus, device=parameter.device, dtype=parameter.dtype).reshape(-1, 1)).float().cpu()
        phase = _curriculum_phase_for_step(args, order, step)
        payload = {
            "step": step, "source": "shared_oracle_mu_mlp", "normalization": "mu / 0.25",
            "context_shape": [len(all_mus), 1, 32], "num_groups": len(all_mus),
            "active_environment_ids": order[:phase["active_count"]],
            "records": [{"friction_mu": mu, "context": [z.tolist()]} for mu, z in zip(all_mus, contexts)],
        }
        table_path = model_path.with_suffix(".context_table.json")
        temp_table = table_path.with_name(f".{table_path.name}.partial")
        temp_table.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(temp_table, table_path)
        marker = model_path.with_name(f".{model_path.name}.complete")
        marker.write_text(f"{model_path.name}\n")
        if args.checkpoint_keep_last > 0:
            complete = sorted(destination.glob("step-*.safetensors"), key=lambda path: int(path.stem.split("-")[1]))
            for old in complete[:-args.checkpoint_keep_last]:
                old.unlink()
                old.with_suffix(".context_table.json").unlink(missing_ok=True)
                old.with_name(f".{old.name}.complete").unlink(missing_ok=True)
        print(f"[checkpoint] paired model+oracle_mapper+derived_Z step={step} path={model_path}", flush=True)
    accelerator.wait_for_everyone()


def main():
    args = parse_args()
    rows = prepare_metadata(args)
    order = reference_order(args)
    if args.physical_context_dim != 32 or not args.physical_context_oracle_friction:
        raise ValueError("Expected physical_context_oracle_friction=true and dim=32.")
    if args.gradient_accumulation_steps != 1:
        raise ValueError("Logical 16-clip accumulation requires gradient_accumulation_steps=1.")
    if args.preflight_only:
        for row in rows:
            for name in list(row["video"]) + [row["action"]]:
                if not (Path(args.dataset_base_path) / name).is_file():
                    raise FileNotFoundError(name)
        with safe_open(args.ckpt_path, framework="pt", device="cpu") as handle:
            if not list(handle.keys()):
                raise ValueError("Empty BWM initialization checkpoint.")
        print(f"[preflight] metadata=800 clips, 80 groups, active35={order}; files/checkpoint OK", flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing CPU training.")
    set_global_seed(args.seed)
    accelerator = accelerate.Accelerator(
        mixed_precision=args.mixed_precision,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True), InitProcessGroupKwargs(timeout=timedelta(hours=1))],
    )
    if accelerator.num_processes != 2:
        raise ValueError("The reference ablation requires exactly two GPU ranks.")
    runtime = prepare_runtime_config(args)
    dataset = build_dataset(args, runtime)
    model = OracleTrainingModule(
        model_paths=json.dumps(runtime["model_paths_list"]),
        tokenizer_path=runtime["tokenizer_path"], enable_text=args.enable_text,
        trainable_models=args.trainable_models, ckpt_path=args.ckpt_path,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        modules=runtime["modules"], task=args.task, device=accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary, min_timestep_boundary=args.min_timestep_boundary,
        num_history_frames=args.num_history_frames, args=args,
    )
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay)
    model, optimizer = accelerator.prepare(model, optimizer)
    grouped, metadata = _metadata_index(args.dataset_metadata_path)
    all_mus = sorted(grouped)
    output = Path(args.output_path)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / "curriculum_group_order.json").write_text(json.dumps({"group_order": order}, indent=2) + "\n")
    accelerator.wait_for_everyone()
    steps = [1, 301, 501, 701] if args.smoke_test else range(1, args.grouped_context_structured_updates + 1)
    previous_phase = None
    started = time.monotonic()
    last_saved = 0
    deadline = float(os.environ.get("BWM_ORACLE_DEADLINE", "0"))
    for step in steps:
        phase_info = _curriculum_phase_for_step(args, order, step)
        phase = phase_info["phase"]
        unwrapped = accelerator.unwrap_model(model)
        set_phase(unwrapped, phase, step)
        lr = float(args.learning_rate) * min(1.0, step / 100.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if phase != previous_phase or step == phase_info["phase_start"]:
            if accelerator.is_main_process:
                print(f"[phase] step={step} phase={phase} active={phase_info['active_count']} lr={lr:g}", flush=True)
            previous_phase = phase
        indices = _sample_update_indices(
            grouped_indices=grouped, rows=metadata, accelerator=accelerator, args=args,
            update_idx=step - 1, friction_groups=4, actions_per_update=4,
            microbatches_per_update=16,
            allowed_friction_values=[all_mus[index] for index in phase_info["sample_group_indices"]],
        )
        if len(indices) != 16:
            raise ValueError(f"Incorrect logical batch: {len(indices)}.")
        optimizer.zero_grad(set_to_none=True)
        local_loss = torch.zeros((), device=accelerator.device, dtype=torch.float32)
        for position, sample_index in enumerate(indices):
            sync = accelerator.no_sync(model) if position + 1 < len(indices) else contextlib.nullcontext()
            with sync:
                loss = model(dataset[sample_index])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite loss at step={step} sample={sample_index}.")
                accelerator.backward(loss / len(indices))
                local_loss += loss.detach().float() / len(indices)
        if args.smoke_test:
            mapper_parameters = list(unwrapped.pipe.physical_context_encoder.oracle_mapper.parameters())
            mapper_grad = any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in mapper_parameters)
            if mapper_grad != (phase != "model" or step <= 300):
                raise RuntimeError(f"Mapper gradient/freeze mismatch at phase={phase} step={step}.")
            if any(p.grad is not None for p in unwrapped.parameters() if not p.requires_grad):
                raise RuntimeError("A frozen parameter accumulated a gradient.")
        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        mean_loss = accelerator.reduce(local_loss, reduction="mean")
        if accelerator.is_main_process and (step % args.log_steps == 0 or args.smoke_test):
            record = {"step": step, "phase": phase, "active_count": phase_info["active_count"], "loss": float(mean_loss), "lr": lr, "elapsed_seconds": time.monotonic() - started}
            with (output / "losses.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"[train] step={step} phase={phase} loss={float(mean_loss):.6f} elapsed={record['elapsed_seconds']:.1f}s", flush=True)
        # Rank 0 decides the wall-clock boundary once; independent clock checks
        # could make ranks enter different checkpoint/barrier branches.
        stop_flag = torch.tensor(
            int(accelerator.is_main_process and deadline > 0 and time.time() >= deadline),
            device=accelerator.device, dtype=torch.int64,
        )
        torch.distributed.broadcast(stop_flag, src=0)
        should_stop = bool(stop_flag.item())
        if step % args.save_steps == 0 or should_stop or (args.smoke_test and step == 701):
            save_checkpoint(accelerator, model, args, step, order, all_mus)
            last_saved = step
        if should_stop:
            break
    if last_saved != step:
        save_checkpoint(accelerator, model, args, step, order, all_mus)
    if args.smoke_test:
        restored = load_file(str(output / "step-701.safetensors"))
        expected = accelerator.unwrap_model(model).export_trainable_state_dict(
            accelerator.get_state_dict(model), remove_prefix=args.remove_prefix_in_ckpt
        )
        if set(restored) != set(expected) or any(not torch.equal(restored[key], value.cpu()) for key, value in expected.items()):
            raise RuntimeError("Full checkpoint round-trip mismatch.")
        if accelerator.is_main_process:
            print("[smoke_pass] dual-GPU model/mapper phases, finite loss, frozen gradients, complete checkpoint round-trip", flush=True)
    accelerator.end_training()


if __name__ == "__main__":
    main()
