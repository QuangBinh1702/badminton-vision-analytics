"""Bootstrap, manage, and package 17-keypoint COCO pose labels for YOLO-Pose training."""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import DEFAULT_ROOT, SPLITS, digest, read, write_json

KPT_NAMES = (
    "Mũi", "Mắt T", "Mắt P", "Tai T", "Tai P",
    "Vai T", "Vai P", "Khuỷu T", "Khuỷu P", "Cổ tay T", "Cổ tay P",
    "Hông T", "Hông P", "Gối T", "Gối P", "Cổ chân T", "Cổ chân P",
)
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def pose_draft_path(jpg: Path) -> Path:
    return jpg.with_name(f"pose_{jpg.stem}.json")


def pose_review_path(draft: Path) -> Path:
    return draft.with_suffix(".review")


def pose_image_path(draft: Path) -> Path:
    stem = draft.stem[5:] if draft.stem.startswith("pose_") else draft.stem
    return draft.with_name(f"{stem}.jpg")


def pose_frames(root: Path, split: str | None = None):
    for meta in sorted(root.glob("*/source.json")):
        source = read(meta)
        if split and source["split"] != split:
            continue
        for draft in sorted(meta.parent.glob("pose_[0-9]*.json")):
            yield source, draft


def pose_status(root: Path):
    found = False
    for meta in sorted(root.glob("*/source.json")):
        source = read(meta)
        counts = Counter()
        for draft in meta.parent.glob("pose_[0-9]*.json"):
            found = True
            review = pose_review_path(draft)
            counts[read(review)["status"] if review.exists() else "pending"] += 1
            if read(draft).get("flags"):
                counts["hard"] += 1
        print(source["split"], source["name"], dict(counts))
    if not found:
        print("Chưa có dữ liệu pose. Chạy: python -m training.pose_dataset bootstrap")


def pose_label_text(items):
    """Convert normalised [{'box': [x1,y1,x2,y2], 'keypoints': [[x,y,v], ...]}] to YOLO-Pose TXT."""
    lines = []
    seen_boxes = set()
    for item in items:
        x, y, r, b = item["box"]
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1 and min(r - x, b - y) >= 1e-6):
            raise ValueError("Invalid bounding box")
        box_key = (round(x, 6), round(y, 6), round(r, 6), round(b, 6))
        if box_key in seen_boxes:
            raise ValueError("Duplicate bounding box")
        seen_boxes.add(box_key)
        kpts = item["keypoints"]
        if len(kpts) != 17:
            raise ValueError("Expected 17 keypoints per person")
        parts = [f"0 {(x + r) / 2:.8f} {(y + b) / 2:.8f} {r - x:.8f} {b - y:.8f}"]
        for kx, ky, kv in kpts:
            kv = int(kv)
            if kv not in (0, 1, 2):
                raise ValueError(f"Invalid keypoint visibility: {kv}")
            if kv == 0:
                parts.append("0.00000000 0.00000000 0")
            else:
                if not (0 <= kx <= 1 and 0 <= ky <= 1):
                    raise ValueError("Keypoint coordinate outside [0, 1]")
                parts.append(f"{kx:.8f} {ky:.8f} {kv}")
        lines.append(" ".join(parts) + "\n")
    return "".join(lines)


def save_pose_review(draft: Path, items, skip: bool = False):
    pose_label_text(items)
    jpg = pose_image_path(draft)
    write_json(pose_review_path(draft), {
        "status": "skip" if skip else "approved",
        "items": items,
        "image_sha256": digest(jpg),
    })


_COCO_KPTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
_COCO_SKELETON = [[a + 1, b + 1] for a, b in SKELETON]


def _collect_approved_pose(root: Path):
    from PIL import Image

    accepted = []
    images, sources = set(), {}
    positives, counts = Counter(), Counter()
    for meta, draft in pose_frames(root):
        review = pose_review_path(draft)
        if not review.exists():
            continue
        item = read(review)
        if item["status"] != "approved":
            continue
        split, source = meta["split"], meta["source"]
        if split not in SPLITS or sources.setdefault(source, split) != split:
            raise ValueError(f"Invalid split or video shared between splits: {draft}")
        jpg = pose_image_path(draft)
        sha = digest(jpg)
        if sha != item["image_sha256"] or sha in images:
            raise ValueError(f"Changed or duplicate image: {jpg}")
        images.add(sha)
        with Image.open(jpg) as im:
            im.verify()
        with Image.open(jpg) as im:
            w, h = im.size
        labels = pose_label_text(item["items"])
        counts[split] += 1
        positives[split] += bool(labels)
        accepted.append((split, jpg, w, h, item["items"], labels))
    missing = [s for s in SPLITS if not positives[s]]
    if missing:
        raise ValueError(f"Review at least one image containing people in each missing split: {missing}")
    return accepted, counts


def pack_pose(root: Path, output: Path | None = None):
    import yaml

    output = output or root / "badminton_pose.zip"
    if output.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip file")
    accepted, counts = _collect_approved_pose(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.part")
    data_yaml = yaml.safe_dump({
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "kpt_shape": [17, 3],
        "flip_idx": FLIP_IDX,
        "names": ["person"],
    }, sort_keys=False)
    with zipfile.ZipFile(tmp, "w") as archive:
        archive.writestr("data.yaml", data_yaml)
        for split, jpg, _w, _h, _items, labels in accepted:
            name = f"{jpg.parent.name}_{jpg.stem}"
            archive.write(jpg, f"images/{split}/{name}.jpg")
            archive.writestr(f"labels/{split}/{name}.txt", labels)
    tmp.replace(output)
    print(f"{output} {dict(counts)} sha256={digest(output)}")
    return counts


def pack_coco_pose(root: Path, output: Path | None = None):
    """Export approved 17-keypoint reviews to COCO keypoints JSON zip for MMPose / RTMPose."""
    output = output or root / "badminton_pose_coco.zip"
    if output.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip file")
    accepted, counts = _collect_approved_pose(root)
    cat = {
        "id": 1,
        "name": "person",
        "supercategory": "person",
        "keypoints": _COCO_KPTS,
        "skeleton": _COCO_SKELETON,
    }
    coco = {s: {"images": [], "annotations": [], "categories": [cat]} for s in SPLITS}
    ann_id = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w") as archive:
        for img_id, (split, jpg, w, h, items, _labels) in enumerate(accepted, 1):
            name = f"{jpg.parent.name}_{jpg.stem}.jpg"
            archive.write(jpg, f"{split}2017/{name}")
            coco[split]["images"].append({"id": img_id, "file_name": name, "width": w, "height": h})
            for person in items:
                x1, y1, x2, y2 = person["box"]
                bx, by = round(float(x1) * w, 2), round(float(y1) * h, 2)
                bw, bh = round(float(x2 - x1) * w, 2), round(float(y2 - y1) * h, 2)
                flat_kpts, n_vis = [], 0
                for kx, ky, kv in person["keypoints"]:
                    kv = int(kv)
                    if kv > 0:
                        flat_kpts.extend([round(float(kx) * w, 2), round(float(ky) * h, 2), kv])
                        n_vis += 1
                    else:
                        flat_kpts.extend([0.0, 0.0, 0])
                coco[split]["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [bx, by, bw, bh],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                    "num_keypoints": n_vis,
                    "keypoints": flat_kpts,
                    "segmentation": [],
                })
                ann_id += 1
        for split in SPLITS:
            archive.writestr(f"annotations/person_keypoints_{split}2017.json", json.dumps(coco[split]))
    tmp.replace(output)
    print(f"{output} {dict(counts)} sha256={digest(output)}")
    return counts


def _box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)
    return inter / union


def _estimate_pose_for_box(detector, frame_bgr, norm_box, kpt_thr=0.35):
    """Run pose estimator on a zoomed crop around an approved box for high-res keypoints on small players."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = norm_box[0] * w, norm_box[1] * h, norm_box[2] * w, norm_box[3] * h
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = max(24.0, 0.45 * bw), max(24.0, 0.30 * bh)
    cx0, cy0 = max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py)))
    cx1, cy1 = min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))
    crop = np.ascontiguousarray(frame_bgr[cy0:cy1, cx0:cx1])
    boxes, confs, kpts = detector.detect_pose_candidates(crop)
    if kpts is None or len(boxes) == 0:
        return [[0.0, 0.0, 0] for _ in range(17)], 0.0
    target = [x1, y1, x2, y2]
    best_i, best_score = -1, -1.0
    for i, (b, c) in enumerate(zip(boxes, confs)):
        fb = [b[0] + cx0, b[1] + cy0, b[2] + cx0, b[3] + cy0]
        iou = _box_iou(target, fb)
        if iou >= 0.40:
            score = iou + 0.15 * float(c)
            if score > best_score:
                best_i, best_score = i, score
    if best_i < 0:
        return [[0.0, 0.0, 0] for _ in range(17)], 0.0
    raw = kpts[best_i]
    out = []
    for kx, ky, kc in raw:
        if float(kc) < kpt_thr:
            out.append([0.0, 0.0, 0])
            continue
        nx = float(np.clip((kx + cx0) / w, 0.0, 1.0))
        ny = float(np.clip((ky + cy0) / h, 0.0, 1.0))
        vis = 2 if float(kc) >= 0.60 else 1
        out.append([nx, ny, vis])
    return out, float(confs[best_i])


def bootstrap(root: Path, weights: Path = Path("weights/yolo11n-pose.pt"), device: str = "cpu", split: str | None = None):
    """Auto-populate 17-keypoint pose drafts inside every already-approved bbox review."""
    import cv2
    import torch
    from badminton_analytics.models import YoloDetector

    if not weights.is_file():
        raise FileNotFoundError(weights)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    detector = YoloDetector(str(weights), device=device, imgsz=384, conf=0.15)
    if not detector.is_pose:
        raise ValueError(f"Expected a YOLO pose model (.pt), got task={getattr(detector.model, 'task', None)}")

    todo = []
    for meta in sorted(root.glob("*/source.json")):
        source = read(meta)
        if split and source["split"] != split:
            continue
        for bbox_draft in sorted(meta.parent.glob("[0-9]*.json")):
            bbox_rev = bbox_draft.with_suffix(".review")
            if not bbox_rev.exists():
                continue
            rev = read(bbox_rev)
            if rev.get("status") != "approved":
                continue
            jpg = bbox_draft.with_suffix(".jpg")
            p_draft = pose_draft_path(jpg)
            if p_draft.exists():
                continue
            todo.append((source, bbox_draft, rev, jpg, p_draft))

    if not todo:
        print("Không có ảnh mới cần tạo nháp pose.")
        return

    print(f"Tạo nhãn nháp pose cho {len(todo)} ảnh đã duyệt bbox...")
    for n, (source, bbox_draft, rev, jpg, p_draft) in enumerate(todo, 1):
        frame = cv2.imdecode(np.fromfile(str(jpg), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Cannot read {jpg}")
        b_info = read(bbox_draft)
        items = []
        flags = set(b_info.get("flags", []))
        for box in rev["boxes"]:
            kpts, pose_conf = _estimate_pose_for_box(detector, frame, box)
            vis_count = sum(1 for _, _, v in kpts if v > 0)
            if vis_count < 6:
                flags.add("missing_pose")
            if kpts[15][2] == 0 and kpts[16][2] == 0 and (kpts[11][2] > 0 or kpts[12][2] > 0):
                flags.add("low_ankles")
            items.append({"box": [float(v) for v in box[:4]], "keypoints": kpts, "pose_conf": round(pose_conf, 3)})
        write_json(p_draft, {
            "seconds": float(b_info.get("seconds", 0.0)),
            "flags": sorted(flags),
            "items": items,
        })
        if n == 1 or n % 25 == 0 or n == len(todo):
            print(f"{source['split']} {source['name']} {n}/{len(todo)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)

    boot = commands.add_parser("bootstrap", help="Estimate 17 keypoints inside approved bbox reviews")
    boot.add_argument("--split", choices=SPLITS, default=None)
    boot.add_argument("--device", default="cpu")
    boot.add_argument("--weights", type=Path, default=Path("weights/yolo11n-pose.pt"))

    commands.add_parser("status", help="Show pose review counts per video")

    export = commands.add_parser("pack", help="Package approved pose reviews into badminton_pose.zip")
    export.add_argument("--output", type=Path)

    coco = commands.add_parser("pack-coco", help="Package approved pose reviews into COCO JSON zip for RTMPose")
    coco.add_argument("--output", type=Path)

    args = vars(parser.parse_args())
    cmd = args.pop("command")
    {"bootstrap": bootstrap, "status": pose_status, "pack": pack_pose, "pack-coco": pack_coco_pose}[cmd](**args)


if __name__ == "__main__":
    main()
