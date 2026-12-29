"""Harvest self-supervised ReID training crops from a video (no labels needed; see badminton_analytics/reid_harvest.py).

    python tools/harvest_reid.py D:/match.mp4 --court court.json --name match1 --out data/reid \\
        --exclude 90-120 --exclude 150-180

Stage 1 runs the person detector on every --stride-th frame (court ROI + the two halves of its far part, where
players are small) and keeps the detections in <out>/<name>_dets.pkl (re-used on the next run with the same
settings, so stage 2 can be tuned without detecting again; --redo to recompute).  Stage 2 links the boxes into
tracklets, keeps clean full-body views and writes <out>/<name>/t00012_03.jpg (128x256, cut and resized as the tracker
shows a player to the network: the middle half of the box, Appearance.CROP_W) and <out>/<name>.meta.json.  `python tools/harvest_reid.py --zip data/reid` then packs everything for Colab.

--exclude A-B (seconds, repeatable) leaves out time ranges, e.g. the hand-labelled evaluation clips, so a
fine-tuned network can be scored on footage it never saw.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from badminton_analytics.court import Court  # noqa: E402
from badminton_analytics.reid_harvest import (build_tracklets, conflicts, mark_clean, pick_crops)  # noqa: E402
from badminton_analytics.models import file_tag  # noqa: E402
from badminton_analytics.players import Appearance, court_roi  # noqa: E402

CROP_WH = (128, 256)


def look_crop(frame, box):
    """The part of a person box that the tracker shows the network (Appearance.CROP_W / CROP_H), cut out."""
    x1, y1, x2, y2 = (int(v) for v in Appearance.look_boxes(np.asarray(box, np.float32)[None])[0])
    return frame[max(0, y1):y2, max(0, x1):x2]


def load_court(path):
    d = json.load(open(path, encoding="utf-8"))
    return Court(np.float32(d.get("corners") or d["court_corners"]))


def _nms(boxes, confs, thr=0.5):
    if not len(boxes):
        return boxes, confs
    xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, [float(c) for c in confs], 0.0, thr)
    idx = np.asarray(idx).ravel().astype(int) if len(idx) else np.zeros(0, int)
    return boxes[idx], confs[idx]


def detect_sample(det, frame, court):
    """Person boxes (frame px) from the court ROI plus the left and right halves of its far part."""
    h, w = frame.shape[:2]
    roi = court_roi(court, frame.shape) or (0, 0, w, h)
    x0, y0, x1, y1 = roi
    net_y = float(np.max(court.to_image([(0.0, 6.7), (6.1, 6.7)])[:, 1]))
    fy1 = int(min(y1, max(y0 + 64, net_y + 0.05 * (y1 - y0))))
    mid, ov = (x0 + x1) // 2, int(0.08 * (x1 - x0))
    regions = [(x0, y0, x1, y1), (x0, y0, mid + ov, fy1), (mid - ov, y0, x1, fy1)]
    boxes, confs = [], []
    for rx0, ry0, rx1, ry1 in regions:
        if rx1 - rx0 < 32 or ry1 - ry0 < 32:
            continue
        b, c = det.detect_candidates(frame[ry0:ry1, rx0:rx1])
        if len(b):
            boxes.append(np.asarray(b, np.float64) + [rx0, ry0, rx0, ry0])
            confs.append(np.asarray(c, np.float64))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    return _nms(np.concatenate(boxes), np.concatenate(confs))


def sample_frames(n_frames, fps, stride, start, end, exclude, pad=3.0):
    out = []
    lo, hi = int(start * fps), int(min(end, n_frames / fps) * fps)
    for f in range(lo, hi, stride):
        t = f / fps
        if any(a - pad <= t <= b + pad for a, b in exclude):
            continue
        out.append(f)
    return out


def stage1_params(a, court):
    """Everything the detections of stage 1 depend on; kept with them, so that they are not re-used for another
    question - above all not for one that leaves out (--exclude) footage they contain."""
    return dict(video=(os.path.basename(a.video), os.path.getsize(a.video)), detector=file_tag(a.detector),
                court=np.round(np.asarray(court.corners, float), 2).tolist(), stride=a.stride, start=a.start, end=a.end,
                exclude=sorted([float(v) for v in e.split("-")] for e in a.exclude))


def stage1(a, court):
    path = os.path.join(a.out, a.name + "_dets.pkl")
    params = stage1_params(a, court)
    if os.path.exists(path) and not a.redo:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        old = data.get("params")
        if old == params:
            return data
        print(f"{path}: " + ("made with other settings (" + ", ".join(k for k in params if old.get(k) != params[k]) + ")"
                             if old else "does not say with which settings it was made") + " - detecting again", flush=True)
    from badminton_analytics.yolox_pose import YoloxDetector
    det = YoloxDetector(a.detector)
    cap = cv2.VideoCapture(a.video)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    stride = a.stride or max(1, int(round(fps / 10)))
    frames = sample_frames(n, fps, stride, a.start, a.end or 1e9, [tuple(map(float, e.split("-"))) for e in a.exclude])
    dets, fi = [], 0
    print(f"{a.name}: {len(frames)} samples (every {stride} frames)", flush=True)
    for k, f in enumerate(frames):
        if f - fi > 30:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            fi = f
        while fi < f:
            cap.grab()
            fi += 1
        ok, frame = cap.read()
        fi += 1
        if not ok:
            break
        dets.append((f, *detect_sample(det, frame, court)))
        if k % 200 == 0:
            print(f"  {k}/{len(frames)}", flush=True)
    data = dict(fps=fps, wh=wh, stride=stride, dets=dets, params=params)
    os.makedirs(a.out, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(data, fh)
    return data


def stage2(a, data, court):
    fps, wh, stride = data["fps"], data["wh"], data["stride"]
    # consecutive samples only link when they are really `stride` frames apart: cut the list into runs
    runs, cur = [], []
    for d in data["dets"]:
        if cur and d[0] - cur[-1][0] != stride:
            runs.append(cur)
            cur = []
        cur.append(d)
    if cur:
        runs.append(cur)
    tracklets, all_pairs, base = [], [], 0
    for run in runs:
        dets = [(b, c) for _, b, c in run]
        ts = build_tracklets(dets)
        mark_clean(ts, dets, wh)
        all_pairs += [(base + i, base + j) for i, j in conflicts(ts)]
        for t in ts:
            sel = pick_crops(t, a.k)
            if len(sel) < a.min_crops or (t.samples[-1] - t.samples[0]) * stride / fps < a.min_dur:
                continue
            t.frames, t.sel, t.global_id = [run[s][0] for s in t.samples], sel, base + t.id
            tracklets.append(t)
        base += len(ts)
    # crops
    need = {}
    for t in tracklets:
        for i in t.sel:
            need.setdefault(t.frames[i], []).append((t, i))
    os.makedirs(os.path.join(a.out, a.name), exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fi = 0
    meta = {}
    for f in sorted(need):
        if f - fi > 30:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            fi = f
        while fi < f:
            cap.grab()
            fi += 1
        ok, frame = cap.read()
        fi += 1
        if not ok:
            continue
        for t, i in need[f]:
            y1, y2 = (int(round(v)) for v in t.boxes[i][[1, 3]])
            crop = look_crop(frame, t.boxes[i])
            if crop.size == 0:
                continue
            name = f"{a.name}/t{t.global_id:05d}_{t.sel.index(i):02d}.jpg"
            cv2.imwrite(os.path.join(a.out, name), cv2.resize(crop, CROP_WH), [cv2.IMWRITE_JPEG_QUALITY, 95])
            m = meta.setdefault(t.global_id, dict(id=t.global_id, frames=[t.frames[0], t.frames[-1]], files=[], h=[]))
            m["files"].append(name)
            m["h"].append(round(y2 - y1))
    keep_ids = set(meta)
    doc = dict(video=a.name, fps=fps, stride=stride, crop=[Appearance.CROP_W, Appearance.CROP_H], tracklets=sorted(meta.values(), key=lambda m: m["id"]),
               conflicts=[[i, j] for i, j in sorted(set(all_pairs)) if i in keep_ids and j in keep_ids])
    json.dump(doc, open(os.path.join(a.out, a.name + ".meta.json"), "w"))
    n_img = sum(len(m["files"]) for m in meta.values())
    print(f"{a.name}: {len(meta)} tracklets, {n_img} crops, {len(doc['conflicts'])} coexisting pairs")


def pack(folder, zip_path=None):
    zip_path = zip_path or folder.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                if f.endswith((".jpg", ".meta.json")):
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, folder))
    print("wrote", zip_path, f"{os.path.getsize(zip_path) / 1e6:.0f} MB")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("--court")
    p.add_argument("--name")
    p.add_argument("--out", default="data/reid")
    p.add_argument("--detector", default="weights/yolox_s_badminton_v1.onnx")
    p.add_argument("--stride", type=int, default=0, help="frames between samples (default fps/10)")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=0.0)
    p.add_argument("--exclude", action="append", default=[], help="A-B seconds to leave out (repeatable)")
    p.add_argument("--k", type=int, default=24, help="crops kept per tracklet")
    p.add_argument("--min-crops", type=int, default=8)
    p.add_argument("--min-dur", type=float, default=1.5, help="shortest tracklet, seconds")
    p.add_argument("--redo", action="store_true", help="detect again even if <out>/<name>_dets.pkl exists")
    p.add_argument("--zip", metavar="FOLDER", help="only pack FOLDER (crops + meta) into FOLDER.zip")
    a = p.parse_args(argv)
    if a.zip:
        return pack(a.zip)
    if not (a.video and a.court and a.name):
        p.error("video, --court and --name are required")
    court = load_court(a.court)
    stage2(a, stage1(a, court), court)


if __name__ == "__main__":
    main()
