"""Run a player tracker over a clip of a video and (optionally) score it against hand labels.

Used to compare trackers on the same footage without the whole pipeline (events, shuttle, rendering):

    python tools/track_clip.py D:/clip.mp4 --court court.json --start 90 --dur 30 \\
        --labels eval/identity/vid195615_90-120s.json --tracker slot --out runs/slot.pkl

    --tracker slot            SlotTracker (the pipeline's tracker)
    --tracker slot --perspective   ... with perspective_height=True

Detector outputs can be cached on disk (--det-cache FILE, keyed by a hash of the pixels and of the networks): re-running a
tracker variant on the same frames then costs seconds instead of minutes.  --court takes a JSON with "corners" (or
"court_corners", as in <out>_stats.json).  Output pickle: {"records", "fps", "events", "start_frame"}, readable
by tools/eval_identity.py (use --offset START_FRAME there) and tools/label_players.py (--records).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from badminton_analytics.court import Court  # noqa: E402
from badminton_analytics.identity_eval import format_scores, load_labels, score_identity  # noqa: E402
from badminton_analytics.models import file_tag  # noqa: E402
from badminton_analytics.players import Appearance, SlotTracker, detect_due, detect_stride, reacquire_frames  # noqa: E402
from badminton_analytics.yolox_pose import YoloxDetector  # noqa: E402


def _crc(*arrs):
    c = 0
    for a in arrs:
        a = np.ascontiguousarray(a)
        c = zlib.crc32(str(a.shape).encode(), zlib.crc32(a.tobytes(), c))
    return c


def detector_tag(detector, pose, **settings):
    """What a detector's answers depend on besides the picture: the content of its two files, and settings."""
    return (file_tag(detector), file_tag(pose), tuple(sorted(settings.items())))


class CachedDetector:
    """Wraps a detector: every detection call is memoised on disk by a hash of its input pixels and by `tag`,
    which says what networks (and settings) made it: see detector_tag."""
    NAMES = {"detect_candidates", "detect_local", "detect_far", "pose", "detect_pose_local", "detect_pose_far"}

    def __init__(self, det, path, tag):
        self.det, self.path, self.tag, self.dirty = det, path, tag, False
        self.memo = pickle.load(open(path, "rb")) if path and os.path.exists(path) else {}

    def _cached(self, name, fn):
        def f(*a):
            key = (self.tag, name, _crc(*a))
            if key not in self.memo:
                self.memo[key] = fn(*a)
                self.dirty = True
            return self.memo[key]
        return f

    def __getattr__(self, k):
        v = getattr(self.det, k)
        return self._cached(k, v) if k in self.NAMES and callable(v) else v

    def __call__(self, *a):
        return self._cached("__call__", self.det)(*a)

    def save(self):
        if self.path and self.dirty:
            pickle.dump(self.memo, open(self.path, "wb"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--court", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--dur", type=float, default=30.0)
    p.add_argument("--tracker", choices=("slot",), default="slot")
    p.add_argument("--perspective", action="store_true", help="SlotTracker(perspective_height=True)")
    p.add_argument("--detector", default="weights/yolox_s_badminton_v1.onnx")
    p.add_argument("--pose", default="weights/rtmpose_s.onnx")
    p.add_argument("--reid", default="weights/yolo26n-reid.onnx")
    p.add_argument("--det-cache")
    p.add_argument("--labels", help="identity labels JSON to score against")
    p.add_argument("--out", help="write records pickle here")
    a = p.parse_args(argv)

    court = Court(np.float32(json.load(open(a.court, encoding="utf-8")).get("corners") or json.load(open(a.court, encoding="utf-8"))["court_corners"]))
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0, n = int(round(a.start * fps)), int(round(a.dur * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    det = CachedDetector(YoloxDetector(a.detector, pose=a.pose), a.det_cache, detector_tag(a.detector, a.pose))
    app = Appearance(a.reid, None)
    kw = dict(reacquire_after=reacquire_frames(fps), fps=fps, appearance=app)
    tr = SlotTracker(4, court, local_detector=det.detect_local, perspective_height=a.perspective, **kw)
    stride = detect_stride(fps, None, 4)
    for fi in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if detect_due(fi, 0, stride) or tr.wants_detection():
            tr.detect(frame, det)
        else:
            tr.skip()
        if fi % 600 == 0:
            print(f"frame {fi}/{n}", flush=True)
    det.save()
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        with open(a.out, "wb") as fh:
            pickle.dump(dict(records=tr.records, fps=fps, events=list(tr.events), start_frame=f0), fh)
    if a.labels:
        lab = load_labels(a.labels)
        res = score_identity(tr.records, fps, lab, frame_offset=f0)
        print(format_scores(a.tracker + ("+persp" if a.perspective else ""), res, lab.players))
        for t, name, kind in res["errors"]:
            print(f"   {t:7.2f}s {name} {kind}")


if __name__ == "__main__":
    main()
