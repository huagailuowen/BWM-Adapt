#!/usr/bin/env python3
"""Use the unmodified inference cores with an OpenCV MJPEG main-view reader."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def main():
    import numpy as np
    import torch
    import wan_video_action.data as data_module
    from wan_video_action.evaluation.io import read_video_frames
    @lru_cache(maxsize=128)
    def decode(path, start, count):
        frames = read_video_frames(path, start, count)
        if frames.shape != (41,224,224,3):
            raise ValueError(f"Incorrect new-dataset clip geometry: {path}: {frames.shape}")
        frames.setflags(write=False)
        return frames
    def factory(**settings):
        if (settings["num_frames"],settings["height"],settings["width"]) != (41,224,224):
            raise ValueError("Fixed-actions evaluation requires 41x224x224")
        if int(settings.get("frame_stride",1)) != 1:
            raise ValueError("Fixed-actions evaluation requires stride one")
        def operator(payload):
            views = list(payload) if isinstance(payload,(list,tuple)) else [payload]
            if len(views) == 1 and isinstance(views[0],dict) and isinstance(views[0].get("data"),(list,tuple)):
                views = [dict(views[0],data=path) for path in views[0]["data"]]
            if len(views) != 1:
                raise ValueError("This evaluation has one main camera, never a duplicated wrist view")
            view = views[0]
            if not isinstance(view,dict):
                raise TypeError(f"Expected frame-range metadata, got {type(view)}")
            start,end = int(view["start_frame"]),int(view["end_frame"])
            if (start,end) != (65,105):
                raise ValueError(f"Evaluation window changed: {start}-{end}")
            path = Path(view["data"])
            if not path.is_absolute():
                path = Path(settings["base_path"]) / path
            frames = decode(str(path),start,41)
            return torch.from_numpy(np.array(frames,copy=True)).permute(3,0,1,2).unsqueeze(0).float().mul_(2/255).sub_(1).contiguous()
        return operator
    data_module.create_video_operator = factory
    if len(sys.argv) < 2 or sys.argv[1] not in ("stage1","stage2"):
        raise ValueError("Usage: infer_fixed_actions_entry.py stage1|stage2 [native arguments]")
    stage = sys.argv.pop(1)
    if stage == "stage1":
        import infer as entry
    else:
        import infer_stage2_ttt as entry
    from wan_video_action.evaluation.resume import guard_inference, video_complete, quarantine
    original_parse = entry.parse_args
    def parse_args():
        args = original_parse()
        guard_inference(args)
        return args
    entry.parse_args = parse_args
    original_run = entry._run_autoregressive
    def run_autoregressive(pipe, sample, args):
        result = original_run(pipe=pipe, sample=sample, args=args)
        if not video_complete(result):
            moved = quarantine(result, Path(args.output_path), "invalid_new_video")
            raise RuntimeError(f"Incomplete generated video was quarantined: {moved}")
        return result
    entry._run_autoregressive = run_autoregressive
    entry.main()


if __name__ == "__main__":
    main()
