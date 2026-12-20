"""Optional local YOLO11 + ByteTrack adapter. No images are saved."""
from pathlib import Path
import math
from .model import Detection, NAMES


def video_frames(video, weights, device=None, imgsz=960, stride=1):
    import cv2
    from ultralytics import YOLO
    if not Path(video).is_file() or not Path(weights).is_file():
        raise FileNotFoundError("Supply a local video and trained PPE model weights")
    if stride < 1:
        raise ValueError("stride must be at least one")
    model = YOLO(str(weights))
    names = model.names
    values = set(names.values()) if isinstance(names, dict) else set(names)
    if values != set(NAMES):
        raise ValueError(f"Model must use the nine PPE classes: {NAMES}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open video")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video lacks a usable FPS value")
        i = -1
        while True:
            ok, image = cap.read()
            if not ok:
                break
            i += 1
            if i % stride:
                continue
            args = dict(persist=True, conf=.25, imgsz=imgsz,
                        tracker="bytetrack.yaml", verbose=False)
            if device is not None:
                args["device"] = device
            result = model.track(image, **args)[0]
            boxes = result.boxes
            ds = []
            if boxes is not None and len(boxes):
                coords = boxes.xyxyn.cpu().tolist()
                classes = boxes.cls.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for xyxy, c, score, track in zip(coords, classes, scores, ids):
                    label = names[int(c)]
                    xyxy = tuple(max(0., min(1., v)) for v in xyxy)
                    if xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]:
                        continue
                    ds.append(Detection(label, score, xyxy,
                                        int(track) if track is not None and label == "person" else None))
            yield i / fps, ds
    finally:
        cap.release()
