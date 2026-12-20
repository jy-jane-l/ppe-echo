"""Run the deterministic demo or process a privately supplied local video."""
import argparse
from pathlib import Path
from .demo import frames
from .engine import Engine, load_config
from .report import write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPE Echo: turn detections into review episodes")
    parser.add_argument("--config", required=True, type=Path, help="Camera and zone configuration JSON")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Report directory")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("demo", help="Use invented, deterministic detections")
    video = sub.add_parser("video", help="Process local video with trained PPE YOLO weights")
    video.add_argument("--video", required=True, type=Path)
    video.add_argument("--weights", required=True, type=Path)
    video.add_argument("--device", default=None)
    video.add_argument("--imgsz", default=960, type=int)
    video.add_argument("--stride", default=1, type=int)
    args = parser.parse_args(argv)
    engine = Engine(load_config(args.config))
    if args.mode == "demo":
        stream = frames()
    else:
        from .vision import video_frames
        stream = video_frames(args.video, args.weights, args.device, args.imgsz, args.stride)
    try:
        for t, detections in stream:
            engine.step(t, detections)
    finally:
        stream.close()
    result = engine.finish()
    write_report(result, args.output, synthetic=args.mode == "demo")
    print(f'{result["episode_count"]} review episodes from {result["frames"]} samples.')
    print(f'Report: {args.output / "report.html"}')
    return 0
