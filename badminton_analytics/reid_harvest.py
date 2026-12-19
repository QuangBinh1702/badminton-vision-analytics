"""Self-supervised training data for the person re-identification network: tracklets from plain detections.

No identity labels are needed.  Two facts come for free from any footage:

  * boxes that follow each other unambiguously (high overlap with exactly one box in the next sample) are the
    SAME person - a *tracklet*;
  * two tracklets that are on screen at the same time, at different places, are DIFFERENT people.

`build_tracklets` cuts a tracklet wherever linking is ambiguous (neighbours, crossings, partners overlapping), so a
tracklet never mixes two people; the price is that one person becomes many tracklets, which is why the only
statement made about two tracklets that do not coexist is "unknown".  `pick_crops` keeps only clean views of the
whole body (no overlap, not cut by the image border, constant size) and `conflicts` lists the coexisting pairs.
tools/harvest_reid.py runs the detector and writes the crops; training/reid_finetune.py learns from them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def iou_matrix(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _inside_fraction(a, b):
    """(len(a), len(b)): share of box a's area covered by box b."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-9)[:, None]


@dataclass
class Tracklet:
    id: int
    samples: list = field(default_factory=list)     # sample index (position in the detection list)
    boxes: list = field(default_factory=list)       # xyxy
    confs: list = field(default_factory=list)
    clean: list = field(default_factory=list)       # bool, set by mark_clean


def build_tracklets(dets, *, min_conf=0.35, link_iou=0.4, amb_iou=0.2):
    """dets: list over consecutive samples of (boxes (N,4), confs (N,)).  -> list of Tracklet.
    A box continues a tracklet only when it is the best match of that tracklet, the tracklet is its best match, and
    no other box/tracklet overlaps either of them by more than `amb_iou`; otherwise the tracklet ends and the box
    starts a new one."""
    tracks, active, out = [], [], []
    for si, (boxes, confs) in enumerate(dets):
        boxes, confs = np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(confs, np.float64).reshape(-1)
        keep = np.flatnonzero(confs >= min_conf)
        boxes, confs = boxes[keep], confs[keep]
        prev = [t for t in active if t.samples[-1] == si - 1]
        m = iou_matrix([t.boxes[-1] for t in prev], boxes) if prev and len(boxes) else np.zeros((len(prev), len(boxes)))
        matched = {}
        for ti in range(len(prev)):
            if not m.shape[1]:
                break
            di = int(np.argmax(m[ti]))
            if m[ti, di] < link_iou:
                continue
            row_rest = np.delete(m[ti], di)
            col_rest = np.delete(m[:, di], ti)
            if (row_rest.size and row_rest.max() > amb_iou) or (col_rest.size and col_rest.max() > amb_iou):
                continue                                  # ambiguous: do not guess
            matched[ti] = di
        nxt = []
        used = set(matched.values())
        for ti, t in enumerate(prev):
            if ti in matched:
                di = matched[ti]
                t.samples.append(si), t.boxes.append(boxes[di]), t.confs.append(float(confs[di]))
                nxt.append(t)
        for di in range(len(boxes)):
            if di in used:
                continue
            t = Tracklet(len(tracks), [si], [boxes[di]], [float(confs[di])])
            tracks.append(t)
            nxt.append(t)
        active = nxt
    out.extend(tracks)
    return out


def mark_clean(tracklets, dets, frame_wh, *, conf=0.5, min_h=70, ar=(1.7, 4.0), border=4, overlap=0.08,
               size_tol=0.15, other_conf=0.15):
    """Flag, for every box of every tracklet, whether it is a clean full-body view (see module doc)."""
    W, H = frame_wh
    for t in tracklets:
        ok = []
        for si, b, c in zip(t.samples, t.boxes, t.confs):
            w, h = b[2] - b[0], b[3] - b[1]
            good = (c >= conf and h >= min_h and w > 0 and ar[0] <= h / w <= ar[1]
                    and b[0] > border and b[1] > border and b[2] < W - border and b[3] < H - border)
            if good:
                ob, oc = np.asarray(dets[si][0], np.float64).reshape(-1, 4), np.asarray(dets[si][1]).reshape(-1)
                others = ob[(oc >= other_conf) & (np.abs(ob - b).max(axis=1) > 1e-6)]
                if len(others):
                    good = (iou_matrix(b[None], others).max() < overlap and _inside_fraction(b[None], others).max() < 0.1)
            ok.append(bool(good))
        hs = np.array([bb[3] - bb[1] for bb, g in zip(t.boxes, ok) if g])
        if len(hs):
            med = float(np.median(hs))
            ok = [g and abs((bb[3] - bb[1]) / med - 1) <= size_tol for bb, g in zip(t.boxes, ok)]
        t.clean = ok
    return tracklets


def pick_crops(t, k=24, min_gap=3):
    """Indices into t.boxes of up to k clean views, spread over the tracklet, at least `min_gap` samples apart."""
    idx = [i for i, g in enumerate(t.clean) if g]
    if not idx:
        return []
    sel, last = [], -10 ** 9
    for i in idx:
        if t.samples[i] - last >= min_gap:
            sel.append(i)
            last = t.samples[i]
    if len(sel) > k:
        sel = [sel[int(round(j))] for j in np.linspace(0, len(sel) - 1, k)]
    return sel


def conflicts(tracklets, *, min_common=3, apart_iou=0.05, same_iou=0.4):
    """Pairs (i, j) of tracklet ids that are different people: on screen together in >= `min_common` samples, always
    at separate places (a duplicate box on one person would overlap and is not counted)."""
    by_sample = {}
    for t in tracklets:
        for k, si in enumerate(t.samples):
            by_sample.setdefault(si, []).append((t.id, t.boxes[k]))
    stat = {}
    for items in by_sample.values():
        if len(items) < 2:
            continue
        ids = [i for i, _ in items]
        m = iou_matrix([b for _, b in items], [b for _, b in items])
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                key = (min(ids[a], ids[b]), max(ids[a], ids[b]))
                s = stat.setdefault(key, [0, False])
                if m[a, b] >= same_iou:
                    s[1] = True
                elif m[a, b] <= apart_iou:
                    s[0] += 1
    return sorted(k for k, (n, same) in stat.items() if n >= min_common and not same)
