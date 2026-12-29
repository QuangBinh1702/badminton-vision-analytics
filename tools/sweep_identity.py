"""Score the player tracker on labelled clips over SEVERAL start offsets, with a warm-up before the labels.

One run per clip says little: the tracker's identity decisions depend on the detection rhythm (which frames get
a person detection), so shifting the start by a few frames flips whole stretches from right to wrong (one clip
went 97 % -> 66 % with a 1-frame shift).  This tool runs every clip at several start offsets and reports mean and
worst, which is the number to compare when changing the tracker.

    python tools/sweep_identity.py --clip eval/identity/vid201259_150-180s.json eval/courts/vid201259.json D:/VID20261203201259.mp4 \\
        --clip ... --reid weights/reid_ft.onnx --offsets 0 1 2 3 4 5 --warm 30 --workers 4 \\
        --cache runs/det_{name}.pkl [--set STRONG_GAIN=0.3] [--perspective]

--warm S: start S seconds before the first label so the looks are learnt as in a long match (slots are then named
left->right at the START of the run; names are aligned to the labels' names on the first labelled times, side by side).
--cache: detector outputs memoised on disk per clip ({name} = label file stem), merged after the runs.
--set NAME=VALUE: override a SlotTracker class attribute (numbers), for A/B tests without editing the code.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ALIGN_LABELS = 3        # labelled times (per clip) used to decide which slot name belongs to which labelled player


def _permuted(labels, swap_near, swap_far):
    """Labels with the names of the near / far partners exchanged (the tracker named them the other way round)."""
    from badminton_analytics.identity_eval import IdentityLabels
    sw = {}
    if swap_near:
        sw.update({"P1": "P2", "P2": "P1"})
    if swap_far:
        sw.update({"P3": "P4", "P4": "P3"})
    out = []
    for lab in labels.labels:
        d = {"t": lab["t"]}
        for n in labels.players:
            d[sw.get(n, n)] = lab.get(n)
        out.append(d)
    return IdentityLabels(video=labels.video, fps=labels.fps, players=list(labels.players), labels=out)


def align(records, fps, labels, f0):
    """Pick the naming (P1/P2 and P3/P4 exchanged or not) that fits the first labelled times; returns labels."""
    from badminton_analytics.identity_eval import IdentityLabels, score_identity
    head = IdentityLabels(video=labels.video, fps=labels.fps, players=list(labels.players),
                          labels=labels.labels[:ALIGN_LABELS])
    best = None
    for sn in (False, True):
        for sf in (False, True):
            r = score_identity(records, fps, _permuted(head, sn, sf), frame_offset=f0)
            near = r["P1"]["correct"] + r["P2"]["correct"]
            far = r["P3"]["correct"] + r["P4"]["correct"]
            best = best or {}
            best[(sn, sf)] = (near, far)
    sn = best[(True, False)][0] > best[(False, False)][0]
    sf = best[(False, True)][1] > best[(False, False)][1]
    return _permuted(labels, sn, sf)


def shown(tracks):
    """finalize_tracks output -> records: what the video and the statistics use (gaps filled, smoothed)."""
    return [[(t["box"][f], t["xy"][f]) if t["valid"][f] else None for t in tracks] for f in range(len(tracks[0]["valid"]))]


class CachedAppearance:
    """Memoises the looks per (frame, boxes, crop settings, network): re-running with other tracker settings is fast."""

    def __init__(self, app, reid, path):
        from badminton_analytics.models import file_tag
        self.app, self.path, self.frame, self.new = app, path, 0, False
        self.memo = {}
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                self.memo = pickle.load(fh)
        self.tag = file_tag(reid)

    def __getattr__(self, k):
        return getattr(self.app, k)

    def __call__(self, frame, boxes):
        b = np.asarray(boxes)
        key = (self.tag, self.app.CROP_W, self.app.CROP_H, self.frame, b.dtype.str, b.tobytes())
        if key not in self.memo:
            self.memo[key], self.new = self.app(frame, boxes), True
        return self.memo[key]

    def save(self):
        if self.path and self.new:
            with open(self.path, "wb") as fh:
                pickle.dump(self.memo, fh)


def run_one(job):
    """One tracker run: returns (job key, score dict, new detector memo entries)."""
    import cv2
    from badminton_analytics.court import Court
    from badminton_analytics.identity_eval import load_labels, score_identity
    from badminton_analytics.players import (Appearance, SlotTracker, detect_due, detect_stride, finalize_tracks,
                                            reacquire_frames)
    from badminton_analytics.yolox_pose import YoloxDetector
    from tools.track_clip import CachedDetector, detector_tag

    labels_path, court_path, video, off, warm, reid, cache, perspective, sets, detector, pose, *dump = job
    lab = load_labels(labels_path)
    c = json.load(open(court_path, encoding="utf-8"))
    court = Court(np.float32(c.get("corners") or c["court_corners"]))
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    t0 = max(0.0, lab.labels[0]["t"] - warm)
    f0 = int(round(t0 * fps)) + off
    n = int(round((lab.labels[-1]["t"] + 1.0) * fps)) - f0
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    det = CachedDetector(YoloxDetector(detector, pose=pose), cache,
                         detector_tag(detector, pose, **{k: v for k, v in sets.items() if k.startswith("Detector.")}))
    before = set(det.memo)
    for k, v in sets.items():             # NAME=VALUE sets a SlotTracker constant, Appearance.NAME=VALUE an Appearance one, Detector.NAME=VALUE a YoloxDetector one
        setattr(Appearance if k.startswith("Appearance.") else YoloxDetector if k.startswith("Detector.") else SlotTracker, k.split(".")[-1], v)
    app = CachedAppearance(Appearance(reid, None), reid, f"{cache}.looks{off}" if cache else None)
    tr = SlotTracker(4, court, reacquire_after=reacquire_frames(fps), fps=fps, appearance=app,
                     local_detector=det.detect_local, perspective_height=perspective)
    stride = detect_stride(fps, None, 4)
    for fi in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        app.frame = f0 + fi
        if detect_due(fi, 0, stride) or tr.wants_detection():
            tr.detect(frame, det)
        else:
            tr.skip()
    app.save()
    aligned = align(tr.records, fps, lab, f0)
    res = score_identity(tr.records, fps, aligned, frame_offset=f0)
    res["shown"] = score_identity(shown(finalize_tracks(tr.records, fps, hold=stride - 1)), fps, aligned, frame_offset=f0)
    if dump and dump[0]:
        os.makedirs(dump[0], exist_ok=True)
        name = os.path.splitext(os.path.basename(labels_path))[0]
        with open(os.path.join(dump[0], f"{name}_{off}.pkl"), "wb") as fh:
            pickle.dump(dict(records=tr.records, fps=fps, f0=f0, stride=stride, labels=aligned), fh)
    new = {k: v for k, v in det.memo.items() if k not in before}
    return (labels_path, off), res, new


def _pct(res):
    a = res["all"]
    return 100.0 * a["correct"] / max(a["scored"], 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", nargs=3, action="append", metavar=("LABELS", "COURT", "VIDEO"), required=True)
    p.add_argument("--reid", default="weights/yolo26n-reid.onnx")
    p.add_argument("--detector", default="weights/yolox_s_badminton_v1.onnx")
    p.add_argument("--pose", default="weights/rtmpose_s.onnx")
    p.add_argument("--offsets", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--warm", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cache", default=None, help="detector memo file per clip; {name} = label file stem")
    p.add_argument("--perspective", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--label", default="")
    p.add_argument("--dump", default=None, help="directory: write every run's records there (re-score without re-running)")
    a = p.parse_args(argv)
    sets = {k: float(v) if "." in v or "e" in v.lower() else int(v) for k, v in (s.split("=") for s in a.set)}
    jobs, caches = [], {}
    for labels, court, video in a.clip:
        name = os.path.splitext(os.path.basename(labels))[0]
        cache = a.cache.format(name=name) if a.cache else None
        caches[labels] = cache
        for off in a.offsets:
            jobs.append((labels, court, video, off, a.warm, a.reid, cache, a.perspective, sets, a.detector, a.pose, a.dump))
    results = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for key, res, new in ex.map(run_one, jobs):
            results[key] = res
            cache = caches[key[0]]
            if cache and new:                       # merge what this run detected into the clip's memo file
                memo = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
                memo.update(new)
                tmp = cache + ".tmp"                # atomic: workers started later read this file meanwhile
                with open(tmp, "wb") as fh:
                    pickle.dump(memo, fh)
                for _ in range(20):                 # Windows refuses while a worker still reads the old file
                    try:
                        os.replace(tmp, cache)
                        break
                    except PermissionError:
                        time.sleep(0.5)
    for kind, pick in (("tracker output (live, instant)", lambda r: r), ("shown (gaps filled, smoothed)", lambda r: r["shown"])):
        print(f"== {kind}")
        report(a, {k: pick(r) for k, r in results.items()})


def report(a, results):
    tot = []
    for labels, _, _ in a.clip:
        name = os.path.splitext(os.path.basename(labels))[0]
        pcts = [_pct(results[(labels, off)]) for off in a.offsets]
        tot.append(pcts)
        print(f"{name:28s} mean {np.mean(pcts):5.1f}  worst {min(pcts):5.1f}  per offset {[round(x) for x in pcts]}")
    allp = np.mean([np.mean(x) for x in tot])
    worst = np.mean([min(x) for x in tot])
    print(f"{a.label or 'ALL':28s} MEAN {allp:5.1f}  mean-of-worst {worst:5.1f}  (clips x offsets: {len(tot)} x {len(a.offsets)})")


if __name__ == "__main__":
    main()
