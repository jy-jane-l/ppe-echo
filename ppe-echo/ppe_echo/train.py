"""Prepare a detection-only copy of the Simuletic sample and train YOLO11.

The source dataset remains untouched. Extra pose coordinates are removed.
"""
from pathlib import Path
import argparse
import math
import json
import shutil
from .model import NAMES


def prepare_dataset(source, target):
    import yaml
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Dataset source and prepared destination must be separate")
    if target.exists():
        raise FileExistsError(f"Choose a new prepared path: {target}")
    cfg = yaml.safe_load((source / "data.yaml").read_text())
    names = cfg["names"]
    ordered = tuple(names.get(i, names.get(str(i))) for i in range(len(names))) if isinstance(names, dict) else tuple(names)
    if ordered != NAMES:
        raise ValueError(f"Unexpected class order in data.yaml: {ordered}")
    manifest = {}
    # Stage all labels before creating the prepared copy.
    staged = []
    for split in ("train", "val"):
        images = sorted(p for p in (source / "images" / split).iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not images:
            raise ValueError(f"Empty split: {split}")
        if len({p.stem for p in images}) != len(images):
            raise ValueError(f"Duplicate image stem in {split}")
        manifest[split] = len(images)
        for image in images:
            label = source / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Missing explicit label file: {label}")
            cleaned = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                vals = [float(v) for v in line.split()]
                if len(vals) < 5 or not all(math.isfinite(v) for v in vals):
                    raise ValueError(f"Malformed label: {label}")
                cls, x, y, w, h = vals[:5]
                if (not cls.is_integer() or not 0 <= cls < len(NAMES) or
                        not 0 <= x <= 1 or not 0 <= y <= 1 or not 0 < w <= 1 or not 0 < h <= 1):
                    raise ValueError(f"Invalid box or class: {label}")
                cleaned.append(f"{int(cls)} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
            staged.append((split, image, cleaned))
    for split, image, cleaned in staged:
        dest = target / "images" / split / image.name
        txt = target / "labels" / split / f"{image.stem}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        txt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, dest)
        txt.write_text("\n".join(cleaned) + ("\n" if cleaned else ""))
    (target / "data.yaml").write_text(yaml.safe_dump({
        "path": str(target), "train": "images/train", "val": "images/val",
        "names": list(NAMES)}, sort_keys=False))
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train a PPE-specific YOLO11 detector")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--imgsz", default=960, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--project", default="runs")
    args = parser.parse_args()
    from ultralytics import YOLO
    data = prepare_dataset(args.source, args.prepared)
    model = YOLO("yolo11n.pt")
    kwargs = dict(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                  workers=args.workers, seed=42, project=args.project, name="ppe_echo")
    if args.device is not None:
        kwargs["device"] = args.device
    model.train(**kwargs)
    metrics = model.val(data=str(data), split="val", imgsz=args.imgsz)
    print(f"Validation mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print(f"Run directory: {model.trainer.save_dir if model.trainer else 'See Ultralytics output'}")


if __name__ == "__main__":
    main()
