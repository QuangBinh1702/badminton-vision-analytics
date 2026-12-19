"""Identity evaluation of the four-player tracker against hand-made labels.

Why this exists: coverage numbers ("how often does slot 4 have a box") and loose position windows
both hid label swaps and slides onto a neighbour. The only trustworthy question is "is the box the
tracker calls P4 on the person who really is P4?", so that is what is scored here.

Label file (JSON, one per clip)::

    {"video": "D:/clip.mp4", "start_s": 0.0, "fps": 60.0,
     "players": ["P1", "P2", "P3", "P4"],               # slot order: near-left, near-right, far-left, far-right
     "labels": [{"t": 13.0, "P1": [x, y], "P2": [x, y], "P3": null, "P4": [x, y]}, ...]}

``[x, y]`` is a point on the player's torso in full-frame pixels (anywhere clearly on the body, the
middle of the chest is best); ``null`` = not visible / not on court at that moment (nothing is scored).
Times are seconds from the start of the *video file* (not of the labelled segment).

Scoring of one slot at one label (on the detection frame nearest in time): its box has its centre within
``tol_w`` box widths of the labelled point horizontally and holds the point vertically -> correct; a box
that does not hold the point -> wrong (``swap`` when it holds another labelled player instead); no box -> missing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

SLOT_NAMES = ["P1", "P2", "P3", "P4"]


@dataclass
class IdentityLabels:
    video: str = ""
    fps: float = 30.0
    players: list = field(default_factory=lambda: list(SLOT_NAMES))
    labels: list = field(default_factory=list)      # sorted by t

    def times(self):
        return [lab["t"] for lab in self.labels]

    def at(self, t, tol=1e-3):
        for lab in self.labels:
            if abs(lab["t"] - t) <= tol:
                return lab
        return None

    def set(self, t, name, point):
        """point = (x, y) or None for 'not visible'."""
        lab = self.at(t)
        if lab is None:
            lab = {"t": float(t)}
            self.labels.append(lab)
            self.labels.sort(key=lambda r: r["t"])
        lab[name] = None if point is None else [float(point[0]), float(point[1])]
        return lab


def load_labels(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return IdentityLabels(video=d.get("video", ""), fps=float(d.get("fps", 30.0)),
                          players=list(d.get("players", SLOT_NAMES)),
                          labels=sorted(d.get("labels", []), key=lambda r: r["t"]))


def save_labels(lab, path):
    out = {"video": lab.video, "fps": lab.fps, "players": lab.players,
           "labels": [{"t": round(r["t"], 3), **{k: v for k, v in r.items() if k != "t"}} for r in lab.labels]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def nearest_detection(records, frame, max_d):
    """Index of the record closest to ``frame`` (within ``max_d`` frames) that came from a detection.
    Between two scheduled detections the tracker appends empty records ([None]*4), which are not evidence."""
    for d in range(0, max_d + 1):
        for f in ((frame,) if d == 0 else (frame - d, frame + d)):
            if 0 <= f < len(records) and records[f] is not None and any(x is not None for x in records[f]):
                return f
    return None


def _record_box(records, frame, slot):
    if frame is None or frame < 0 or frame >= len(records):
        return None
    r = records[frame]
    if r is None or slot >= len(r) or r[slot] is None:
        return None
    return np.asarray(r[slot][0], np.float64)


def _holds(box, pt, tol_w):
    """The labelled body point belongs to this box."""
    w = max(box[2] - box[0], 1.0)
    cx = 0.5 * (box[0] + box[2])
    h = box[3] - box[1]
    return abs(cx - pt[0]) <= tol_w * w and box[1] - 0.05 * h <= pt[1] <= box[3] + 0.05 * h


def score_identity(records, fps, labels, tol_w=0.5, window=0.1, frame_offset=0):
    """records[frame] = [ (box, court_xy) | None ] * 4.  ``frame_offset``: video frame index of record 0.

    A label is judged on the detection frame nearest in time (within ``window`` seconds; the tracker only
    runs a few times per second): its slot box holds the labelled point -> correct; a box that holds
    another labelled player's point instead -> swap; any other box -> wrong; no box -> missing.
    Returns per-slot and overall counts plus the list of (t, name, kind) mistakes.
    """
    names = labels.players
    res = {n: dict(correct=0, wrong=0, swap=0, missing=0, scored=0) for n in names}
    errors = []
    max_d = int(round(window * fps))
    for lab in labels.labels:
        fi = nearest_detection(records, int(round(lab["t"] * fps)) - frame_offset, max_d)
        pts = {n: lab.get(n) for n in names if lab.get(n) is not None}
        for s, n in enumerate(names):
            pt = lab.get(n)
            if pt is None:
                continue
            res[n]["scored"] += 1
            box = _record_box(records, fi, s)
            if box is None:
                kind = "missing"
            elif _holds(box, pt, tol_w):
                kind = "correct"
            else:
                kind = "swap" if any(m != n and _holds(box, p, tol_w) for m, p in pts.items()) else "wrong"
            res[n][kind] += 1
            if kind != "correct":
                errors.append((lab["t"], n, kind))
    tot = dict(correct=0, wrong=0, swap=0, missing=0, scored=0)
    for n in names:
        for k in tot:
            tot[k] += res[n][k]
    res["all"] = tot
    res["errors"] = errors
    return res


def format_scores(name, res, names=SLOT_NAMES):
    def pct(d, k):
        return 100.0 * d[k] / max(d["scored"], 1)
    parts = []
    for n in list(names) + ["all"]:
        d = res.get(n)
        if not d or not d["scored"]:
            continue
        parts.append(f"{n}:{pct(d, 'correct'):4.0f}/{pct(d, 'wrong') + pct(d, 'swap'):3.0f}/{pct(d, 'missing'):3.0f}")
    return f"{name:14s} correct/wrong/missing %  " + "  ".join(parts)
