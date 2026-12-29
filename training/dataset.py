"""Sample videos, propose person boxes, and package human-reviewed labels for Colab."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("badminton_data/training")
SPLITS = ("train", "val", "test")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frames(root, split=None):
    for meta in sorted(root.glob("*/source.json")):
        source = read(meta)
        if split and source["split"] != split:
            continue
        for draft in sorted(meta.parent.glob("[0-9]*.json")):
            yield source, draft


def status(root):
    for meta in sorted(root.glob("*/source.json")):
        source = read(meta)
        counts = Counter()
        for draft in meta.parent.glob("[0-9]*.json"):
            review = draft.with_suffix(".review")
            counts[read(review)["status"] if review.exists() else "pending"] += 1
            if read(draft)["flags"]:
                counts["hard"] += 1
        print(source["split"], source["name"], dict(counts))


def label_text(boxes):
    """Convert normalised xyxy boxes to single-class YOLO labels."""
    lines = []
    for x, y, r, b in boxes:
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1 and min(r-x, b-y) >= 1e-6):
            raise ValueError("Invalid bounding box")
        lines.append(f"0 {(x+r)/2:.8f} {(y+b)/2:.8f} {r-x:.8f} {b-y:.8f}\n")
    if len(set(lines)) != len(lines):
        raise ValueError("Duplicate bounding box")
    return "".join(lines)


def save_review(draft, boxes, skip=False):
    label_text(boxes)
    write_json(draft.with_suffix(".review"), {
        "status": "skip" if skip else "approved", "boxes": boxes,
        "image_sha256": digest(draft.with_suffix(".jpg")),
    })


def _collect_approved(root):
    from PIL import Image

    accepted = []
    images, sources = set(), {}
    positives, counts = Counter(), Counter()
    for meta, draft in frames(root):
        review = draft.with_suffix(".review")
        if not review.exists():
            continue
        item = read(review)
        if item["status"] != "approved":
            continue
        split, source = meta["split"], meta["source"]
        if split not in SPLITS or sources.setdefault(source, split) != split:
            raise ValueError(f"Invalid split or video shared between splits: {draft}")
        jpg = draft.with_suffix(".jpg")
        sha = digest(jpg)
        if sha != item["image_sha256"] or sha in images:
            raise ValueError(f"Changed or duplicate image: {jpg}")
        images.add(sha)
        with Image.open(jpg) as im:
            im.verify()
        with Image.open(jpg) as im:
            w, h = im.size
        labels = label_text(item["boxes"])
        counts[split] += 1
        positives[split] += bool(labels)
        accepted.append((split, jpg, w, h, item["boxes"], labels))
    missing = [s for s in SPLITS if not positives[s]]
    if missing:
        raise ValueError(f"Review at least one image containing people in each missing split: {missing}")
    return accepted, counts


def pack(root, output=None):
    output = output or root / "badminton.zip"
    if output.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip file")
    accepted, counts = _collect_approved(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w") as archive:
        archive.writestr("data.yaml", "train: images/train\nval: images/val\ntest: images/test\nnames: [person]\n")
        for split, jpg, _w, _h, _boxes, labels in accepted:
            # No local paths, video names, original frames outside the selection or review history.
            name = f"{jpg.parent.name}_{jpg.stem}"
            archive.write(jpg, f"images/{split}/{name}.jpg")
            archive.writestr(f"labels/{split}/{name}.txt", labels)
    tmp.replace(output)
    print(f"{output} {dict(counts)} sha256={digest(output)}")
    return counts


def pack_coco(root, output=None):
    """Export approved bounding-box reviews to COCO JSON zip (train2017/val2017/test2017) for YOLOX."""
    output = output or root / "badminton_coco.zip"
    if output.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip file")
    accepted, counts = _collect_approved(root)
    coco = {
        s: {"images": [], "annotations": [], "categories": [{"id": 1, "name": "person", "supercategory": "person"}]}
        for s in SPLITS
    }
    ann_id = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w") as archive:
        for img_id, (split, jpg, w, h, boxes, _labels) in enumerate(accepted, 1):
            name = f"{jpg.parent.name}_{jpg.stem}.jpg"
            archive.write(jpg, f"{split}2017/{name}")
            coco[split]["images"].append({"id": img_id, "file_name": name, "width": w, "height": h})
            for x1, y1, x2, y2 in boxes:
                bx, by = round(float(x1) * w, 2), round(float(y1) * h, 2)
                bw, bh = round(float(x2 - x1) * w, 2), round(float(y2 - y1) * h, 2)
                coco[split]["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [bx, by, bw, bh],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                })
                ann_id += 1
        for split in SPLITS:
            archive.writestr(f"annotations/instances_{split}2017.json", json.dumps(coco[split]))
    tmp.replace(output)
    print(f"{output} {dict(counts)} sha256={digest(output)}")
    return counts


def difficulties(boxes, scores, court, expected):
    """Prioritise review. Court membership never excludes people from labels."""
    flags = []
    if len(boxes):
        feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
        x, y = court.to_court(feet).T
        inside = (x >= -0.5) & (x <= 6.6) & (y >= -1) & (y <= 14.4)
        strong = inside & (scores >= .25)
        if any(np.sum(strong & side) < expected // 2 for side in (y < 6.7, y >= 6.7)):
            flags.append("missing")
        if np.any(inside & (scores < .25)):
            flags.append("weak")
        for i, a in enumerate(boxes[inside]):
            for b in boxes[inside][:i]:
                overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
                if overlap.prod() > .2 * min((a[2:] - a[:2]).prod(), (b[2:] - b[:2]).prod()):
                    return flags + ["overlap"]
    else:
        flags.append("missing")
    return flags


def collect(root, video, split, count, court_path=None, players=4, device="cpu", weights=Path("weights/yolo11n.pt")):
    import cv2
    import torch
    from badminton_analytics.court import Court
    from badminton_analytics.models import YoloDetector
    from badminton_analytics.pipeline import sample_frames

    if count < 1 or split not in SPLITS:
        raise ValueError("Choose a positive count and one split per source")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    source = digest(video)
    folder = root / source[:16]
    folder.mkdir(exist_ok=True, parents=True)
    meta = folder / "source.json"
    settings = dict(source=source, split=split, count=count, players=players, model=digest(weights),
                    court_file=digest(court_path) if court_path else None)
    if meta.exists() and any(read(meta).get(k) != v for k, v in settings.items()):
        raise ValueError("This source already has different settings. Use a separate --root.")
    cap = cv2.VideoCapture(str(video))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < count <= total or fps <= 0:
            raise ValueError(f"Invalid video or insufficient frames: {video}")
        if meta.exists():
            court = Court.coerce(read(meta)["corners"])
        else:
            if court_path:
                court = Court.load(court_path)
            else:
                court, score = Court.detect(sample_frames(cap, 0, total, seek=True))
                print(f"Court agreement {score:.3f}. Used only for review priority.")
            write_json(meta, dict(settings, name=video.name, fps=fps, corners=court.corners))
        detector = YoloDetector(str(weights), device, imgsz=960, conf=.10)
        # Midpoints avoid taking the opening and closing black frames.
        indices = ((np.arange(count) + .5) * total / count).astype(int)
        for n, index in enumerate(indices, 1):
            stem = folder / f"{index:09d}"
            jpg, draft = stem.with_suffix(".jpg"), stem.with_suffix(".json")
            if draft.exists() and jpg.exists():
                continue
            if stem.with_suffix(".review").exists():
                raise ValueError(f"Missing original for reviewed frame {stem}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Cannot read {video}, frame {index}")
            h, w = frame.shape[:2]
            boxes, scores = detector(frame)
            flags = difficulties(boxes, scores, court, players)
            boxes = np.clip(boxes / [w, h, w, h], 0., 1.)
            proposals = [[*box, float(score)] for box, score in zip(boxes, scores)
                         if box[2] > box[0] and box[3] > box[1]]
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(jpg))
            write_json(draft, dict(seconds=float(index / fps), flags=flags, proposals=proposals))
            if n == 1 or n % 10 == 0 or n == count:
                print(f"{split} {video.name} {n}/{count}", flush=True)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("collect")
    add.add_argument("video", type=Path)
    add.add_argument("--split", choices=SPLITS, required=True)
    add.add_argument("--count", type=int, default=100)
    add.add_argument("--court", type=Path, dest="court_path")
    add.add_argument("--players", type=int, choices=(2, 4), default=4)
    add.add_argument("--device", default="cpu")
    add.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    commands.add_parser("status")
    export = commands.add_parser("pack")
    export.add_argument("--output", type=Path)
    coco = commands.add_parser("pack-coco")
    coco.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"collect": collect, "status": status, "pack": pack, "pack-coco": pack_coco}[command](**args)


if __name__ == "__main__":
    main()
