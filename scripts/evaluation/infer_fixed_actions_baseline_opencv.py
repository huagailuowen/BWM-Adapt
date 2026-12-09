#!/usr/bin/env python3
"""Run native WM/DINO inference with the same inclusive OpenCV video decoder."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def install_decoder():
    import cv2
    from PIL import Image
    from wan_video_action.data.operators import LoadVideoChunk
    from wan_video_action.utils import resolve_path

    cv2.setNumThreads(1)

    @lru_cache(maxsize=64)
    def decode(path, start, end, stride, count):
        capture = cv2.VideoCapture(path)
        frames = []
        indices = [start + i * stride for i in range(count)]
        if indices[-1] > end:
            raise ValueError("Inference window does not contain the requested frames.")
        wanted = set(indices)
        try:
            for index in range(indices[-1] + 1):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Incomplete input video at frame {index}: {path}")
                if index in wanted:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        if len(frames) != count:
            raise RuntimeError(f"Expected {count} frames, decoded {len(frames)}: {path}")
        return tuple(frames)

    def read(self, data, start_frame=None, end_frame=None):
        if not isinstance(data, dict) or self.fix_frame_rate or self.pad_short:
            raise ValueError("This decoder requires fixed, non-padded frame-range metadata.")
        start = int(data["start_frame"] if start_frame is None else start_frame)
        end = int(data["end_frame"] if end_frame is None else end_frame)
        stride = int(data.get("frame_stride", self.frame_stride))
        path = str(Path(resolve_path(self.base_path, data["data"])).resolve())
        frames = decode(path, start, end, stride, int(self.num_frames))
        return [self.frame_processor(Image.fromarray(frame)) for frame in frames]

    LoadVideoChunk.__call__ = read
    print("[video_io] inclusive OpenCV decoder; native resize and normalization retained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", choices=("wm", "dino"), required=True)
    args, remaining = parser.parse_known_args()
    install_decoder()
    sys.argv = [sys.argv[0], *remaining]
    module = "scripts.infer" if args.entry == "wm" else "scripts.methods.infer_dinov2_event80"
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
