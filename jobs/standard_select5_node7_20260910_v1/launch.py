"""One allocation, isolated CUDA probes, up to two independent trainers."""

import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path("/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt")
HERE = Path(__file__).resolve().parent
PYTHON = str(ROOT / ".venv/bin/python")
CONFIGS = [
    "configs/train/train_real97_stick_standard_pooled_2gpu_20260909_v1.yaml",
    "configs/train/train_real97_soft_standard_pooled_2gpu_20260909_v1.yaml",
]
CHILDREN = []


def stop_groups(processes):
    # Every process was created with start_new_session=True. Never target other jobs.
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(2)
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def interrupted(signum, frame):
    print(f"[allocation] received signal {signum}; stopping own children", flush=True)
    stop_groups(CHILDREN)
    raise SystemExit(128 + signum)


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def probe(command, devices, destination, timeout):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=",".join(devices), OMP_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", NCCL_DEBUG="WARN")
    started = time.monotonic()
    timed_out = False
    with destination.open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        CHILDREN.append(process)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_groups([process])
            code = process.returncode
        finally:
            if process.returncode not in (None, 0) and not timed_out:
                stop_groups([process])
            CHILDREN.remove(process)
    report = {
        "devices": devices, "passed": code == 0 and not timed_out,
        "returncode": code, "timed_out": timed_out,
        "seconds": round(time.monotonic() - started, 3), "log": str(destination),
    }
    print("[probe] " + json.dumps(report), flush=True)
    return report


def matching(edges):
    for first, second in itertools.combinations(edges, 2):
        if set(first).isdisjoint(second):
            return [first, second]
    return edges[:1]


def main():
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    job = os.environ["SLURM_JOB_ID"]
    # Preserve Slurm's CUDA namespace; never translate through NVML numeric IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if len(devices) != 5 or len(set(devices)) != 5:
        raise RuntimeError(f"Expected five distinct Slurm-visible devices, got {visible!r}")
    directory = ROOT / "outputs" / f"standard_gpu_select5_job{job}"
    directory.mkdir(exist_ok=False)
    report = {
        "job_id": job, "node": os.environ.get("SLURMD_NODENAME"),
        "original_cuda_visible_devices": visible,
        "slurm_job_gpus": os.environ.get("SLURM_JOB_GPUS"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "checkpoint_deadline_epoch": os.environ["BWM_STANDARD_DEADLINE_EPOCH"],
        "configs": CONFIGS, "single_probes": [], "pair_probes": [],
        "selected_pairs": [], "trainers": [],
    }
    manifest = directory / "selection.json"
    write_json(manifest, report)
    print("[allocation] " + json.dumps(report), flush=True)
    healthy = []
    for index, device in enumerate(devices):
        result = probe([PYTHON, str(HERE / "probe.py"), "single"], [device],
                       directory / f"single_{index}.log", 60)
        report["single_probes"].append(result)
        if result["passed"]:
            healthy.append(device)
        write_json(manifest, report)

    edges = []
    candidates = list(itertools.combinations(healthy, 2))
    if len(healthy) >= 4:
        preferred = [(healthy[0], healthy[1]), (healthy[2], healthy[3])]
        candidates = preferred + [pair for pair in candidates if pair not in preferred]
    for index, pair in enumerate(candidates):
        result = probe([
            PYTHON, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=2",
            "--max_restarts=0", "--rdzv_backend=c10d", "--rdzv_endpoint=localhost:0",
            f"--rdzv_id=select5_{job}_{index}", str(HERE / "probe.py"), "pair",
        ], list(pair), directory / f"pair_{index}.log", 90)
        report["pair_probes"].append(result)
        if result["passed"]:
            edges.append(pair)
        report["selected_pairs"] = matching(edges)
        write_json(manifest, report)
        if len(report["selected_pairs"]) == 2 or (edges and len(healthy) < 4):
            break

    selected = matching(edges)
    if not selected:
        report["status"] = "NO_USABLE_PAIR_NO_TRAINING_STARTED"
        write_json(manifest, report)
        print("[selection] no usable pair; releasing allocation without loading weights", flush=True)
        return 2

    print(f"[selection] launching {len(selected)} independent trainers on {selected}", flush=True)
    handles = []
    processes = []
    for index, (pair, config) in enumerate(zip(selected, CONFIGS)):
        slot = "stick" if index == 0 else "soft"
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=",".join(pair), BWM_SCREEN_SLOT=slot,
                   BWM_STANDARD_PORT=str(20000 + int(job) % 10000 + index * 10000))
        logfile = directory / f"worker_{slot}.log"
        handle = logfile.open("x")
        handles.append(handle)
        process = subprocess.Popen(["bash", str(HERE / "worker.sh"), config],
                                   cwd=ROOT, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        CHILDREN.append(process)
        processes.append(process)
        report["trainers"].append({
            "slot": slot, "config": config, "devices": pair, "pid": process.pid,
            "worker_log": str(logfile),
            "output": str(ROOT / "outputs" / f"real97_{Path(config).stem}_job{job}"),
        })
        write_json(manifest, report)

    # Blocking waits, not a polling monitor. One exit never cancels the peer.
    statuses = []
    for index, process in enumerate(processes):
        status = process.wait()
        if status != 0:
            stop_groups([process])
        CHILDREN.remove(process)
        statuses.append(status)
        report["trainers"][index]["exit_code"] = status
        write_json(manifest, report)
        print(f"[trainer] {report['trainers'][index]['slot']} exit={status}; peer left running", flush=True)
    for handle in handles:
        handle.close()
    report["status"] = "COMPLETED" if all(code == 0 for code in statuses) else "TRAINER_FAILED"
    write_json(manifest, report)
    return 0 if all(code == 0 for code in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
