import argparse
import datetime
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("single", "pair"))
    args = parser.parse_args()

    # The coordinator sets visibility before this process imports torch.
    import torch

    expected = 1 if args.mode == "single" else 2
    torch.cuda.init()
    if torch.cuda.device_count() != expected:
        raise RuntimeError(f"Expected {expected} visible GPUs, got {torch.cuda.device_count()}")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    properties = torch.cuda.get_device_properties(rank)
    for dtype in (torch.float32, torch.bfloat16):
        matrix = torch.ones((512, 512), device=device, dtype=dtype)
        result = matrix @ matrix
        if not torch.isfinite(result).all().item() or result[0, 0].item() != 512:
            raise RuntimeError(f"Invalid matrix product on rank {rank}, dtype {dtype}")
        torch.cuda.synchronize(device)
        del matrix, result

    if args.mode == "pair":
        import torch.distributed as dist

        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=45))
        try:
            if dist.get_world_size() != 2:
                raise RuntimeError("Pair probe requires exactly two ranks")
            for dtype in (torch.float32, torch.bfloat16):
                value = torch.full((1024,), rank + 1, dtype=dtype, device=device)
                dist.all_reduce(value)
                torch.cuda.synchronize(device)
                if not (value == 3).all().item():
                    raise RuntimeError("NCCL all_reduce returned incorrect values")
            dist.barrier()
        finally:
            dist.destroy_process_group()

    print(json.dumps({
        "status": "PASS", "mode": args.mode, "rank": rank,
        "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "name": properties.name, "uuid": str(getattr(properties, "uuid", "unavailable")),
        "memory_bytes": properties.total_memory, "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
    }), flush=True)


if __name__ == "__main__":
    main()
