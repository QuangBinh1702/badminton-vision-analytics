"""Player detection (YOLO11 person class) + identity assignment for a fixed number of players.

Instead of trusting a generic tracker's IDs we use two badminton-specific constraints:
  * a player never crosses the net during a rally  -> players are split by court side
  * the number of players is known (2 or 4)        -> fixed "slots", Hungarian assignment
Cost = distance on the court (metres, after homography) + appearance term (see Appearance: colours
and, when its weights are there, a person re-identification network). Each slot keeps a slowly
learnt picture of its player, so a stranger is refused, a returning player gets its own name back
and two partners whose names got swapped are swapped back.
"""
from __future__ import annotations

import os
from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from functools import lru_cache

from scipy.ndimage import convolve1d
from scipy.signal import savgol_coeffs

from .court import NET_Y, W, L

DETECT_FPS = {2: 5.0, 4: 10.0}   # default person detections per second, singles / doubles.
# Positions in between are interpolated. Doubles needs more: two partners close together are
# told apart by their motion, and sparse boxes at a hit can give it to the wrong one.


def detect_stride(fps, detect_fps=None, players=2):
    """Frames between two scheduled person detections for about `detect_fps` detections per
    second (None: the default for the number of players; 0: every frame).
    Singles at 30 fps -> 6, 25 fps -> 5, 60 fps -> 12; doubles at 30 fps -> 3."""
    if detect_fps is None:
        detect_fps = DETECT_FPS.get(int(players), 5.0)
    if detect_fps <= 0:
        return 1
    return max(1, int(round(float(fps) / float(detect_fps))))


def detect_due(idx, scene_start, stride):
    """Whether frame `idx` gets a person detection. The rhythm restarts at every scene cut, so the
    first frame of a scene is always detected (live and offline use this same rule)."""
    return (idx - scene_start) % stride == 0


def reacquire_frames(fps, seconds=0.5):
    """SlotTracker.reacquire_after (counted in frames) for a slot lost for about `seconds`."""
    return max(2, int(round(seconds * float(fps))))


def _parts_hist(frame, box):
    """Colours of a person: hue-saturation and brightness histograms of the upper body (shirt) and
    of the lower body (shorts / skirt), square-rooted and normalised (dot product = similarity)."""
    x1, y1, x2, y2 = map(int, box)
    h = y2 - y1
    out = []
    for a, b in ((0.12, 0.5), (0.5, 0.8)):
        crop = frame[max(0, y1 + int(a * h)):max(0, y1 + int(b * h)), max(0, x1):max(0, x2)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
        out += [hs / max(hs.sum(), 1.0), v / max(v.sum(), 1.0)]
    x = np.sqrt(np.concatenate(out)).astype(np.float32)
    return x / max(float(np.linalg.norm(x)), 1e-9)


class Appearance:
    """What a person looks like, as a unit vector: (dot product of two = similarity, ~0.8 for the
    same player, ~0.55 for someone else). Colours of the upper and lower body, plus - when the
    person re-identification network (weights/yolo26n-reid.onnx) is there - its embedding, which
    also knows build, hair and the cut of the clothes. The network runs on the GPU when there is
    one (PyTorch, see onnx_torch), else with OpenCV on the CPU."""

    CROP_W = 0.5      # share of the box width that is looked at (the middle)
    CROP_H = 1.0      # share of the box height that is looked at (from the top)

    def __init__(self, reid_path=None, device=None):
        self.net, self.gpu = None, None
        ref = None
        if reid_path and os.path.exists(reid_path):
            blob = np.random.default_rng(0).random((2, 3, 256, 128), dtype=np.float32)
            lvl = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") and hasattr(cv2, "setLogLevel") else None
            try:
                if lvl is not None:
                    cv2.setLogLevel(0)
                net = cv2.dnn.readNetFromONNX(reid_path)
                net.setInput(blob)
                ref = net.forward()
                self.net = net
            except cv2.error:
                self.net, ref = None, None
            finally:
                if lvl is not None:
                    cv2.setLogLevel(lvl)
            if str(device or "").startswith("cuda") or self.net is None:
                try:
                    self._load_torch(reid_path, device or "cpu", blob, ref)
                except Exception:
                    self.gpu = None

    def _load_torch(self, path, device, blob, ref=None):
        import torch
        from .onnx_torch import OnnxTorch
        torch_net = OnnxTorch(path, device)
        got = torch_net(torch.from_numpy(blob).to(device)).cpu().numpy()
        if ref is not None and (got.shape != ref.shape or float(np.abs(got - ref).max()) > 1e-3):
            raise ValueError("PyTorch re-identification differs from OpenCV")
        if got.ndim != 2 or got.shape[0] != len(blob):
            raise ValueError("unexpected re-identification output shape")
        self.gpu = torch_net

    def _forward_gpu(self, blob):
        import torch
        return self.gpu(torch.from_numpy(blob).to(self.gpu.device)).cpu().numpy()

    @classmethod
    def look_boxes(cls, boxes):
        """The part of each person box that is looked at (CROP_W, CROP_H). Crops made to train or to score a
        re-identification network must be cut the same way."""
        if cls.CROP_W < 1.0 and len(boxes):
            # only the middle of the box: its sides are mostly the next person (a partner, a spectator) or the
            # background, which blurs the looks of the one inside (measured: 91.9 -> 92.8 %, B 87.5 -> 94.0 % with
            # the stock network)
            boxes = np.array(boxes, np.float32)
            m = (1 - cls.CROP_W) / 2 * (boxes[:, 2] - boxes[:, 0])
            boxes[:, 0] += m
            boxes[:, 2] -= m
        if cls.CROP_H < 1.0 and len(boxes):
            boxes = np.array(boxes, np.float32)
            boxes[:, 3] = boxes[:, 1] + cls.CROP_H * (boxes[:, 3] - boxes[:, 1])
        return boxes

    def __call__(self, frame, boxes):
        """-> list of unit vectors (None for an empty crop)."""
        boxes = self.look_boxes(boxes)
        hists = [_parts_hist(frame, b) for b in boxes]
        if (self.net is None and self.gpu is None) or not len(boxes):
            return hists
        return self._with_net(frame, boxes, hists)

    def _with_net(self, frame, boxes, hists):
        ok = [i for i, h in enumerate(hists) if h is not None]
        if not ok:
            return hists
        crops = [frame[max(0, int(boxes[i][1])):int(boxes[i][3]), max(0, int(boxes[i][0])):int(boxes[i][2])] for i in ok]
        blob = cv2.dnn.blobFromImages(crops, 1 / 255.0, (128, 256), swapRB=True)
        emb = None
        if self.gpu is not None:
            try:
                emb = self._forward_gpu(blob)
            except Exception:                  # e.g. out of GPU memory: fall back to OpenCV or colours
                self.gpu = None
        if emb is None and self.net is not None:
            self.net.setInput(blob)
            threads = cv2.getNumThreads()      # Ultralytics sets OpenCV to 1 thread: 3x slower here
            cv2.setNumThreads(3)
            try:
                emb = self.net.forward()
            except cv2.error:
                self.net = None
            finally:
                cv2.setNumThreads(threads)
        if emb is None:
            return hists
        out = list(hists)
        for k, i in enumerate(ok):
            e = emb[k] / max(float(np.linalg.norm(emb[k])), 1e-9)
            out[i] = np.concatenate([hists[i], e.astype(np.float32)]) / np.sqrt(2.0)
        return out


def _box_motion(prev, box, gap, weight=4.0):
    """Cost of slot box `prev` becoming `box` `gap` frames later, in metre-equivalents: shift of
    the box centre (x) and top (y) in box heights - both unaffected by hidden feet - plus the
    change of width (two partners merged into one box). 0 for a slot with no box yet."""
    if prev is None:
        return 0.0
    h = max(prev[3] - prev[1], 1.0)
    shift = (abs((box[0] + box[2] - prev[0] - prev[2]) / 2) + 0.5 * abs(box[1] - prev[1])) / h / np.sqrt(gap)
    widen = abs(np.log(max(box[2] - box[0], 1.0) / max(prev[2] - prev[0], 1.0)))
    return weight * (shift + 0.5 * widen)


def detect_people(model, frame, conf=0.25, imgsz=960, device=None, *, return_keypoints=False):
    """Ultralytics model -> (boxes xyxy (N,4), confidences (N,)) for the person class.
    When return_keypoints=True, also returns (N, 17, 3) pose keypoints or None for non-pose models."""
    kw = {} if device is None else {"device": device}
    r = model.predict(frame, classes=[0], conf=conf, imgsz=imgsz, verbose=False, **kw)[0]
    if r.boxes is None or len(r.boxes) == 0:
        empty_b, empty_c = np.zeros((0, 4)), np.zeros(0)
        if not return_keypoints:
            return empty_b, empty_c
        empty_k = np.zeros((0, 17, 3), dtype=np.float32) if getattr(model, "task", None) == "pose" else None
        return empty_b, empty_c, empty_k
    boxes, confs = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    if not return_keypoints:
        return boxes, confs
    kpts = r.keypoints.data.cpu().numpy() if getattr(r, "keypoints", None) is not None else None
    return boxes, confs, kpts


def court_roi(court, frame_shape):
    """Image crop (x0, y0, x1, y1) around `court` with room for players stepping out and jumping,
    or None when the court already fills almost the whole frame (or is hidden)."""
    if court is None or getattr(court, "hidden", False):
        return None
    fh, fw = frame_shape[:2]
    cache = getattr(court, "_roi_cache", None)
    if cache is not None and (fh, fw) in cache:
        return cache[(fh, fw)]
    # Project outer floor margin while guarding against points near/behind the horizon
    floor_pts = np.float64([[-1.5, -2.0], [W + 1.5, -2.0], [W + 1.5, L + 2.5], [-1.5, L + 2.5]])
    hom = court.H @ np.c_[floor_pts, np.ones(len(floor_pts))].T
    pts = [np.asarray(court.img_corners, np.float64)]
    valid_w = hom[2] > 0.1
    if valid_w.any():
        pts.append((hom[:2, valid_w] / hom[2, valid_w]).T)
    all_pts = np.concatenate(pts, axis=0)
    x0, y0 = all_pts.min(axis=0)
    x1, y1 = all_pts.max(axis=0)
    cw, ch = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad_x = max(0.08 * cw, 0.04 * fw)
    pad_top = max(0.28 * ch, 0.16 * fh)        # headroom for jump smashes behind the far baseline
    pad_bot = max(0.08 * ch, 0.04 * fh)
    rx0 = max(0, int(np.floor(x0 - pad_x)))
    ry0 = max(0, int(np.floor(y0 - pad_top)))
    rx1 = min(fw, int(np.ceil(x1 + pad_x)))
    ry1 = min(fh, int(np.ceil(y1 + pad_bot)))
    if rx1 - rx0 < 64 or ry1 - ry0 < 64 or (rx1 - rx0) * (ry1 - ry0) >= 0.85 * fw * fh:
        roi = None
    else:
        roi = (rx0, ry0, rx1, ry1)
    if not hasattr(court, "_roi_cache"):
        court._roi_cache = {}
    court._roi_cache[(fh, fw)] = roi
    return roi


def detect_in_court(detector, frame_bgr, court=None):
    """Run `detector` on the court ROI when smaller than the frame, shifting boxes back to frame px
    (only for detectors that say they can take a part of the frame, see SlotTracker.detect)."""
    roi = court_roi(court, frame_bgr.shape)
    if roi is None:
        return detector(frame_bgr)
    return _detect_region(detector, frame_bgr, roi)


def far_roi(court, frame_shape):
    """Image crop (x0, y0, x1, y1) framing the far half-court (with jump headroom)."""
    if court is None or getattr(court, "hidden", False):
        return None
    fh, fw = frame_shape[:2]
    pts = court.to_image([[0.0, 0.0], [W, 0.0], [W, NET_Y], [0.0, NET_Y]])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    cw, ch = max(1.0, x1 - x0), max(1.0, y1 - y0)
    # On low-angle courts perspective compresses `ch` while standing players still have ~0.22*cw headroom.
    pad_top = max(0.85 * ch, 0.22 * cw, 0.12 * fh)
    rx0, ry0 = max(0, int(np.floor(x0 - 0.15 * cw))), max(0, int(np.floor(y0 - pad_top)))
    rx1, ry1 = min(fw, int(np.ceil(x1 + 0.15 * cw))), min(fh, int(np.ceil(y1 + 0.20 * ch)))
    return (rx0, ry0, rx1, ry1) if min(rx1 - rx0, ry1 - ry0) >= 48 else None


def _detect_region(detector, frame_bgr, roi):
    """Keep detector inputs contiguous, and always return full-image box (and keypoint) coordinates."""
    x0, y0, x1, y1 = roi
    res = detector(np.ascontiguousarray(frame_bgr[y0:y1, x0:x1]))
    boxes, confs = res[0], res[1]
    if len(boxes):
        boxes = np.asarray(boxes, np.float64).copy()
        boxes[:, [0, 2]] += x0
        boxes[:, [1, 3]] += y0
    if len(res) == 3:
        kpts = res[2]
        if kpts is not None and len(kpts):
            kpts = np.asarray(kpts, np.float32).copy()
            vis = kpts[:, :, 2] > 0
            kpts[:, :, 0][vis] += x0
            kpts[:, :, 1][vis] += y0
        return boxes, confs, kpts
    return boxes, confs


def _pose_anchors(kp):
    """Extract (shoulder_y | None, max_hip_conf, max_ankle_conf) from a (17, 3) COCO keypoint array."""
    if kp is None:
        return None, 0.0, 0.0
    sh_c = kp[[5, 6], 2]
    if min(sh_c) >= 0.45:
        sh_y = float(0.5 * (kp[5, 1] + kp[6, 1]))
    elif max(sh_c) >= 0.55:
        sh_y = float(kp[5 if sh_c[0] >= sh_c[1] else 6, 1])
    else:
        sh_y = None
    return sh_y, float(max(kp[11, 2], kp[12, 2])), float(max(kp[15, 2], kp[16, 2]))


def _torso(kp, min_conf=0.35):
    """Shoulder-to-hip length in image px (middle to middle), or None when one of the four points is unsure."""
    if kp is None or min(kp[[5, 6, 11, 12], 2]) < min_conf:
        return None
    return float(np.hypot(*(kp[[5, 6], :2].mean(0) - kp[[11, 12], :2].mean(0))))


def _dedup_boxes(boxes, confs, indices, iou_thr=0.65, contain_thr=0.85, sides=None):
    """Suppress duplicate or nested partial boxes on the same person, keeping highest confidence.
    sides: side of the net each box stands on - a box nested in one of the other side is a far player seen
    through the gap beside a near one, not a part of him (nearly the same box twice still is a duplicate)."""
    kept = []
    for i in sorted(indices, key=lambda k: -confs[k]):
        ax1, ay1, ax2, ay2 = boxes[i]
        ai = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        dup = False
        for j in kept:
            bx1, by1, bx2, by2 = boxes[j]
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            aj = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            # Two partners lined up can have almost nested boxes. A head clearly
            # above the foreground box is evidence of a second person.
            separate = ay1 < by1 - 0.02 * (ay2 - ay1) and ay2 < by2 - 0.1 * (by2 - by1)
            nested = inter > contain_thr * ai and not separate and (sides is None or sides[i] == sides[j])
            if inter / max(ai + aj - inter, 1e-6) > iou_thr or nested:
                dup = True
                break
        if not dup:
            kept.append(i)
    return kept


class Held(tuple):
    """(box, court_xy) of a player not seen in this detection: his last ones, kept (SlotTracker.HOLD_S)."""


class SlotTracker:
    # appearance similarity (dot product of Appearance vectors): measured on club doubles footage,
    # the same player is above ~0.65 nineteen times in twenty, a stranger below ~0.68 likewise
    SAME = 0.65          # good enough to learn from / to give a lost name back
    STEP_OUT_CONT = 0.68   # same, for a slot that was matched a moment ago (its player stepping out)
    REJOIN_OUT = 1         # 1: a slot lost for a while takes back a box outside the lines that looks like its player (>= SAME)
    STEP_OUT = 0.68      # a box outside the lines must look at least this much like the slot's player
    STRANGER = 0.5       # below: someone else, even inside the lines
    W_APP = 4.0          # metres of court distance per unit of appearance distance
    SWAP_MARGIN = 0.06   # partners' names swapped back after SWAP_VOTES clear detections in a row
    SWAP_VOTES = 3
    STRONG_GAIN = 0.25   # ...even when the learnt looks are too alike to count as distinct, if both boxes clearly look like the other
    DISTINCT = 0.88      # partners whose learnt looks are more alike than this are not told apart by them
    SETTLED = 20         # clear views of both before their looks are trusted to tell partners apart
    FAR_ALWAYS = 1       # 1: the far-half crop (more pixels per player) is detected on every detection, not only when a far player is missing
    HOLD_S = 1.5         # a slot with nobody seen for up to this long (hidden behind a player) keeps its last box in the output
    TORSO = 1            # 1: legs are only taken for hidden if the torso has the size it would have there (see _stands_far)
    HOLD_BARE_S = 0.4    # ...but only this long when nobody stands in front of that spot: he is not hidden, he left it
    OUT_MEM = 1          # 1: remember what the people outside the lines look like (see _remember_outsiders)
    OUT_GAP = 0.08       # a box that looks this much more like one of them than like the slot's player is not him
    OUT_BACK = 1         # 1: a lost player standing just outside the lines is taken back if he looks like himself rather than like them
    OWN_GAIN = 0.08     # a weak box that looks this much more like the slot's player replaces a box that does not

    ENTER_FAR = 0.06     # an empty far slot also takes somebody whose feet are at most this many box heights (in the picture)
    ENTER_FAR_M = 1.5    # and this many metres behind the far baseline: one pixel is ~0.1 m on the court there -
    ENTER_WAIT_S = 1.0   # but only when nobody inside the lines took it for this long (else a spectator does at the first missed box)

    def __init__(self, n_players: int, court, margin_side=0.6, margin_back=2.0, keep_records=True, reacquire_after=15,
                 fps=30.0, max_speed=6.0, enter_side=0.08, enter_back=0.10, appearance=None, reseed_s=4.0,
                 local_detector=None, perspective_height=False):
        assert n_players in (2, 4)
        # perspective_height: judge a player's height in the picture by where he stands (a person is ~25%
        # smaller at the far baseline than at the net) instead of one fixed number of pixels. Physically
        # right, but in our test footage it traded one kind of error for another (fewer swapped partners
        # in one clip, more lost/mismatched far players in another), so it is off unless asked for.
        self.perspective_height = bool(perspective_height)
        self.per_side = n_players // 2
        self.court = court
        # a known player is followed up to margin_* outside the lines; someone not followed yet is
        # taken only well inside them (enter_*): a passer-by, a coach or a player of the next court
        # walking by is no new player. Outside the lines a box must also look like the slot's player.
        self.ms, self.mb = margin_side, margin_back
        self.es, self.eb = enter_side, enter_back
        self.appearance = appearance or Appearance()
        self._has_reid = (getattr(self.appearance, "net", None) is not None
                          or getattr(self.appearance, "gpu", None) is not None)
        self.local_detector = local_detector
        self._pose_local = None
        self.n_searches = self.n_recovered = self.n_weak_recovered = 0
        self._search_stride = max(1, int(np.ceil(fps / 10)))
        self.reseed = max(1, int(round(reseed_s * fps)))   # lost this long: the slot may follow a newcomer
        self.adopt = 40                    # clear looks at a newcomer (~10-20 s) before it is the slot's player
        # slots 0..per_side-1 = near side, per_side.. = far side
        self.n = n_players
        self.init_done = False
        self.reacquire_after = reacquire_after
        self._bystander_ttl = max(reacquire_after, int(round(2.0 * float(fps))))
        self.risk_stride = max(1, int(round(float(fps) / 15.0))) if n_players == 4 else 1   # singles: rare anyway
        self.fps, self.max_speed = float(fps), max_speed     # the match gate widens by max_speed per skipped frame
        self.keep_records = keep_records   # False for endless streams (the caller keeps its own window)
        self.records = []                  # per frame: list of (box, court_xy) or None per slot
        self.swaps = []                    # (slot a, slot b, frames back) of the last update: names swapped back
        self.n_updates = 0                 # detections run
        self.look = [None] * self.n        # learnt appearance of the slot's player (unit vector)
        self.looks = [0] * self.n          # how many clear views it was learnt from
        self.alt = [None] * self.n         # a newcomer followed in the slot's place while its player is away
        self.alts = [0] * self.n           # (kept, not overwriting look: the player gets the name back on return)
        self._outsiders = []               # [looks (unit vector), frame last seen] of people outside the lines
        self._out_seen = -10 ** 9          # frame of the last look at them
        self.events = deque(maxlen=500)    # (detection number, "swap" / "newcomer" / "returned" / "adopted", slot)
        if not self._has_reid:
            # colours only (no re-identification network): same player ~0.9, partner ~0.85,
            # stranger ~0.7 - partners are not told apart reliably, so no swapping back
            self.SAME, self.STEP_OUT, self.STRANGER, self.SWAP_VOTES, self.DISTINCT = 0.85, 0.85, 0.7, 10 ** 9, 0.85
            self.STEP_OUT_CONT = 0.85
        self.reset()

    def skip(self):
        """A frame without detection (between two detections): nothing seen, nothing learned."""
        self.gap += 1
        self._since += 1
        self.swaps = []
        out = [None] * self.n
        if self.keep_records:
            self.records.append(out)
        return out

    def reset(self):
        """Scene cut (the camera moved, footage edited together): where everyone was is forgotten,
        not what they look like - the next frame gives each name back to the one who looks like
        its player (left to right the first time)."""
        self.pos = [None] * self.n         # last court position
        self.vel = [np.zeros(2)] * self.n
        self._P = [None] * self.n          # 4x4 Kalman covariance per slot
        self.ref_bh = [None] * self.n      # clean bounding-box height in image px
        self.ref_sh_foot = [None] * self.n # clean shoulder-to-feet span in image px (pose)
        self.ref_torso = [None] * self.n   # (shoulder-to-hip length in image px, court point where it was measured)
        self.ref_xy = [None] * self.n      # court point where those two were measured (perspective, see _ref_at)
        self.miss = [0] * self.n           # frames since the slot was last matched
        self.box = [None] * self.n         # last image box per slot
        self.votes = [0, 0]                # per side: detections in a row saying the partners' names are swapped
        self.vote_from = [0, 0]            # frames since the first of those votes
        # the frame count starts again: people outside the lines are still known, seen that long before it
        self._outsiders = [[v, t - getattr(self, "_since", 0)] for v, t in self._outsiders]
        self._out_seen = -10 ** 9
        self.gap, self._since = 1, 0
        self._last_primary = [None] * self.n
        self._last_search = [-self._search_stride] * self.n
        self._bystanders = []              # (court_xy, box, last_seen_since) outside court, unclaimed
        self.held = set()                  # slots whose output box in the last update is held, not seen (HOLD_S)
        self.init_done = False

    def _kalman_init(self, s, cxy, reset_bh=True):
        self.pos[s] = np.asarray(cxy, np.float64).copy()
        self.vel[s] = np.zeros(2, np.float64)
        self._P[s] = np.diag([0.25, 0.25, 0.25, 0.25])
        if reset_bh:
            self.ref_bh[s] = None
            self.ref_sh_foot[s] = None
            self.ref_torso[s] = None
            self.ref_xy[s] = None

    def change_court(self, court):
        """Reproject live positions and discard motion and scale from the old view."""
        old, self.court = self.court, court
        self._last_primary = [None] * self.n
        self._bystanders = []
        for s, pos in enumerate(self.pos):
            if pos is not None:
                self._kalman_init(s, court.to_court(old.to_image([pos]))[0])

    def _kalman_predict(self, s, dt):
        pos = np.asarray(self.pos[s], np.float64)
        vel = np.asarray(self.vel[s], np.float64)
        P = self._P[s] if self._P[s] is not None else np.diag([0.25, 0.25, 0.25, 0.25])
        dt = max(1, int(dt))
        damp = 0.96 ** max(0, dt - 1)
        F = np.array([[1.0, 0.0, float(dt), 0.0],
                      [0.0, 1.0, 0.0, float(dt)],
                      [0.0, 0.0, damp, 0.0],
                      [0.0, 0.0, 0.0, damp]], dtype=np.float64)
        x_pred = F @ np.r_[pos, vel]
        Q = np.diag([0.02 * dt, 0.02 * dt, 0.03 * dt, 0.03 * dt])
        return x_pred[:2], x_pred[2:], F @ P @ F.T + Q

    def _kalman_update(self, s, z, dt, noisy=False):
        z = np.asarray(z, np.float64)
        if self.pos[s] is None or self.miss[s] > 2 * dt or self._P[s] is None:
            self._kalman_init(s, z, reset_bh=False)
            return
        x_pred, v_pred, P_pred = self._kalman_predict(s, dt)
        R = np.eye(2, dtype=np.float64) * (0.35 if noisy else 0.06)
        S = P_pred[:2, :2] + R
        K = P_pred[:, :2] @ np.linalg.inv(S)
        state = np.r_[x_pred, v_pred] + K @ (z - x_pred)
        P_new = P_pred - K @ P_pred[:2, :]
        self.pos[s] = state[:2]
        self.vel[s] = state[2:]
        self._P[s] = 0.5 * (P_new + P_new.T)

    def wants_detection(self):
        """Run the detector on the next frame even between two scheduled detections: every frame
        until all slots are assigned, about 15 times a second while identities are at risk (in a low
        camera view that is most of a doubles match: every frame cost twice as much, no better)."""
        return not self.init_done or (self.gap >= self.risk_stride and self._at_risk())

    def _at_risk(self):
        """The moments when identities are easily swapped with sparse detections: slots not assigned
        yet, a player just lost, or (doubles) two partners overlapping in the picture."""
        if not self.init_done or any(0 < m <= self.reacquire_after for m in self.miss):
            return True
        for side in range(2):
            boxes = [self.box[s] for s in range(side * self.per_side, (side + 1) * self.per_side)]
            if len(boxes) == 2 and all(b is not None for b in boxes):
                (a1, _, a2, _), (b1, _, b2, _) = boxes
                pad = 0.25 * max(a2 - a1, b2 - b1)
                if a1 - pad < b2 and b1 - pad < a2:
                    return True
        return False

    def _pred_occluded(self, pred, boxes, idx):
        """True if `pred` projected into the image sits behind a closer detected person."""
        if not idx:
            return False
        px, py = self.court.to_image([pred])[0]
        for j in idx:
            bx1, by1, bx2, by2 = boxes[j]
            bw, bh = bx2 - bx1, by2 - by1
            if bx1 - 0.15 * bw <= px <= bx2 + 0.15 * bw and by1 <= py and by2 > py + 0.25 * bh:
                return True
        return False

    def _is_bystander(self, ci, box, slot_pos):
        """True if (ci, box) matches a previously unmatched outside-court person and the slot was not already there."""
        if slot_pos is not None and np.linalg.norm(ci - slot_pos) <= 0.7:
            return False
        for bxy, bbox, since in self._bystanders:
            if self._since - since <= self._bystander_ttl and _same_stranger(box, bbox):
                return True
        return False

    def _update_bystanders(self, cand, used, out, boxes, cxy, slots, register=True):
        """Remember unclaimed people outside the lines. A stranger still in view is always refreshed (also
        while a slot of ours is lost - that is when it matters); new ones are only registered when all our
        players on this side are matched, else the lost player's own box would be taken for a stranger."""
        self._bystanders = [b for b in self._bystanders if self._since - b[2] <= self._bystander_ttl]
        matched_xy = [out[s][1] for s in slots if out[s] is not None]
        if matched_xy:
            self._bystanders = [b for b in self._bystanders if all(np.linalg.norm(b[0] - m) > 0.7 for m in matched_xy)]
        for i in cand:
            if i in used.values():
                continue
            inside = 0.0 <= cxy[i, 0] <= W and 0.0 <= cxy[i, 1] <= L
            if any(self.pos[s] is not None and np.linalg.norm(cxy[i] - self.pos[s]) <= 0.8 for s in slots):
                continue
            if any(out[s] is not None and _same_detection(boxes[i], out[s][0]) for s in slots):
                continue
            replaced = False
            for k, (bxy, bbox, _) in enumerate(self._bystanders):
                if _same_stranger(boxes[i], bbox):
                    self._bystanders[k] = (cxy[i].copy(), boxes[i].copy(), self._since)
                    replaced = True
                    break
            # right next to where our player was a moment ago (head-and-shoulders box of a player whose legs
            # are hidden): ours, not a stranger
            if not replaced and register and not inside \
                    and not self._continues_a_slot(boxes[i], max_lost_s=1.5, reach_h=0.5, top_h=0.2, slots=slots):
                self._bystanders.append((cxy[i].copy(), boxes[i].copy(), self._since))

    def _remember_outsiders(self, frame, boxes, xy, out):
        """Learn, about once a second, what the people outside the lines look like: spectators, the next
        court. Only while all our players are in view (so none of them can be taken for an outsider), and
        never somebody who looks like one of ours. Small and blurred at the far side, a stranger can look 0.7
        like a player - but he then looks 0.8 like himself a while ago."""
        if not (self.OUT_MEM and self._has_reid) or self._since - self._out_seen < self.fps or any(o is None for o in out):
            return
        self._out_seen = self._since
        fw = frame.shape[1]
        sel = [i for i in range(len(boxes))
               if (xy[i][1] < -0.8 or xy[i][1] > L + 0.8 or xy[i][0] < -0.8 or xy[i][0] > W + 0.8)
               and -16.0 < xy[i][1] < L + 4 and -4.0 < xy[i][0] < W + 4 and boxes[i][0] >= 3 and boxes[i][2] <= fw - 3
               and all(_iou(boxes[i], o[0]) < 0.15 for o in out)][:8]
        if not sel:
            return
        for f in self.appearance(frame, boxes[sel]):
            if f is None or any(k is not None and len(k) == len(f) and float(k @ f) >= 0.72 for k in self.look):
                continue
            sims = [float(v @ f) for v, _ in self._outsiders]
            if sims and max(sims) >= 0.92:
                k = int(np.argmax(sims))
                v = 0.8 * self._outsiders[k][0] + 0.2 * f
                self._outsiders[k] = [v / max(float(np.linalg.norm(v)), 1e-9), self._since]
            else:
                self._outsiders.append([f.copy(), self._since])
        self._outsiders = sorted(self._outsiders, key=lambda o: -o[1])[:80]

    def _outsider_sim(self, f):
        """How much f looks like the people outside the lines (mean of the three most alike), None: too few known."""
        if f is None or len(self._outsiders) < 5:
            return None
        return float(np.mean(sorted(float(v @ f) for v, _ in self._outsiders)[-3:]))

    def _is_outsider(self, f, sim):
        """Whether f looks more like somebody outside the lines than like the slot's player (similarity sim)."""
        q = self._outsider_sim(f) if sim is not None else None
        return q is not None and q - sim > self.OUT_GAP

    SNAP_K = 0.25        # floor-contact uncertainty at the far baseline, as a fraction of the box height

    DEPTH_PX = 0.2       # pixel error of a floor point, as a fraction of the person's box height

    def _depth_tol(self, xy, h_px):
        """Metres of court depth that DEPTH_PX x h_px pixels of vertical error stand for at court point `xy`.
        Huge at the far baseline (~3.5 m for a 125 px person), under a metre next to the near one."""
        x, y = float(xy[0]), float(np.clip(xy[1], -1.0, L))
        a, b = self.court.to_image([[x, y], [x, y + 0.5]])
        per_m = max(abs(b[1] - a[1]) / 0.5, 1.0)
        return self.DEPTH_PX * float(h_px) / per_m

    def _stands_far(self, s, raw_xy, est_xy, kp):
        """A box that ends well above where slot s's feet should be is either its player with his legs hidden
        (he stands at `est_xy`) or somebody else standing further back (`raw_xy`, where the box ends): a
        spectator, the next court. The low camera sees both heads at the same height, but the one further back
        is smaller: whichever place explains the size of the torso better is where he stands."""
        if not self.TORSO or self.ref_torso[s] is None or raw_xy[1] >= est_xy[1]:
            return False
        t = _torso(kp)
        if t is None:
            return False
        ref, at = self.ref_torso[s]
        ref = ref / self._px_per_m(at, 12.0)
        far, here = ref * self._px_per_m(raw_xy, 12.0), ref * self._px_per_m(est_xy, 12.0)
        return t < np.sqrt(far * here)

    def _px_per_m(self, xy, beyond=1.5):
        """Image pixels per metre at court point `xy` (about 1 / its distance from the camera: a person is
        ~2.5x as tall in the picture at the near baseline as at the far one)."""
        x, y = float(xy[0]), float(np.clip(xy[1], -beyond, L + beyond))
        a, b = self.court.to_image([[x - 0.25, y], [x + 0.25, y]])
        return max(float(np.hypot(b[0] - a[0], b[1] - a[1])) / 0.5, 1e-3)

    def _scale_between(self, old_xy, new_xy):
        """Factor a pixel size measured at `old_xy` becomes at `new_xy` (limited: a noisy position must not
        blow the reference up). 1 when perspective_height is off."""
        if not self.perspective_height:
            return 1.0
        return float(np.clip(self._px_per_m(new_xy) / self._px_per_m(old_xy), 0.5, 2.0))

    def _ref_at(self, s, xy, which="bh"):
        """The slot's reference height (box, or shoulder-to-feet) as it would be in the picture with the
        feet at court point `xy`. The heights are measured where the player was seen clearly (`ref_xy`) and
        follow him in depth from there: a fixed number of pixels misjudges a player at the other end of
        the court by +-20% (3 m on the court at the far baseline). Not tied to the tracked position: that
        is noisy exactly when the legs are hidden."""
        ref = self.ref_bh[s] if which == "bh" else self.ref_sh_foot[s]
        if ref is None or self.ref_xy[s] is None:
            return ref
        return ref * self._scale_between(self.ref_xy[s], xy)

    def _floor_y(self, anchor_y, ref_px, cx, ref_xy, iters=3):
        """Image y of the floor below a head (or shoulder) at `anchor_y`, x=`cx`, for a person whose height is
        `ref_px` pixels at court point `ref_xy`. The height depends on where the feet are, and where they
        are depends on the height: settled by a few fixed-point steps."""
        foot = anchor_y + ref_px
        for _ in range(iters):
            xy = self.court.to_court([[cx, foot]])[0]
            foot = anchor_y + ref_px * self._scale_between(ref_xy, xy)
        return foot

    def _continues_a_slot(self, box, max_lost_s=4.0, reach_h=0.8, top_h=0.25, slots=None):
        """Whether `box` is where one of OUR players (seen within max_lost_s) could be in the picture: not
        further sideways than a walking pace allows (reach_h box heights, plus half a height per second
        lost), and either at the same head height or lying inside the player's last box (a foreground
        player hides his head or his legs: the visible part is a smaller box). A stranger who just
        appeared at the back line is not. slots: only these slots count (those of the box's own side of the
        net - a far player standing behind a near one is not "continuing" the near one)."""
        cx = 0.5 * (box[0] + box[2])
        for s in (range(self.n) if slots is None else slots):
            prev = self.box[s]
            if prev is None or self.miss[s] > max_lost_s * self.fps:
                continue
            h = prev[3] - prev[1]
            reach = (reach_h + 0.5 * self.miss[s] / self.fps) * h
            inside = box[1] >= prev[1] - top_h * h and box[3] <= prev[3] + top_h * h
            if abs(cx - 0.5 * (prev[0] + prev[2])) <= reach and (abs(box[1] - prev[1]) <= top_h * h or inside):
                return True
        return False

    def _snap_far(self, cxy, boxes, kpts=None):
        """Perspective-aware tolerance at the FAR baseline: a few pixels of box-bottom error (legs hidden
        by a foreground player, shadow, racket) are metres on the court there (10 px ~ 1.5 m). A box whose
        bottom is within SNAP_K x box height of the baseline line is taken as standing ON the line - if it
        continues one of our players (see _continues_a_slot)."""
        if not len(boxes) or self.SNAP_K <= 0:
            return cxy
        out = np.array(cxy, np.float64, copy=True)
        for i, b in enumerate(boxes):
            y = out[i, 1]
            if -10.0 < y < 0.0 and -1.0 <= out[i, 0] <= W + 1.0:
                base_y = self.court.to_image([[out[i, 0], 0.0]])[0][1]
                kp = kpts[i] if kpts is not None else None
                if base_y - b[3] <= self.SNAP_K * (b[3] - b[1]) and any(
                        self._continues_a_slot(b, slots=[s]) and not self._stands_far(s, out[i], (out[i, 0], 0.0), kp)
                        for s in range(self.per_side, self.n)):
                    out[i, 1] = 0.0
        return out

    def _on_court(self, cxy, entering=False):
        x, y = cxy
        ms, mb = (self.es, self.eb) if entering else (self.ms, self.mb)
        return -ms <= x <= W + ms and -mb <= y <= L + mb

    def _behind_far_line(self, xy, box):
        """Whether somebody at court point `xy`, just behind the far baseline, is close enough to it to start as a
        player there: serving and receiving players stand on the line, and the box ends a few pixels off."""
        if not (-self.ENTER_FAR_M <= xy[1] < 0.0 and -self.es <= xy[0] <= W + self.es):
            return False
        line = self.court.to_image([[float(xy[0]), 0.0]])[0][1]
        return line - box[3] <= self.ENTER_FAR * (box[3] - box[1])

    def _needs_looks(self, cands, cxy, gap, cut=()):
        """Whether to look at who is who this time (the network costs ~2 ms a person): when it
        matters - a slot empty or lost, someone else near a player, partners close together, somebody
        cut by the edge of the picture (`cut`), a name swap being checked - and every 4th detection to
        keep learning. Otherwise distance and motion alone are unambiguous."""
        if self.n_updates % 4 == 0 or any(v > 0 for v in self.votes):
            return True
        if cut or any(p is None for p in self.pos) or any(m > 0 for m in self.miss):
            return True
        for side in (0, 1):
            if len(cands[side]) != self.per_side:       # someone more (or fewer) than our players
                return True
            if any(not self._on_court(cxy[i], entering=True) for i in cands[side]):
                return True                              # a box beyond the lines: ours stepping out, or not
            slots = range(side * self.per_side, (side + 1) * self.per_side)
            reach = 0.3 + self.max_speed * gap / self.fps           # how far a player can have moved
            for s in slots:
                d = [np.linalg.norm(cxy[i] - self.pos[s] - self.vel[s] * gap) for i in cands[side]]
                if sum(x < 2.5 for x in d) >= 2 or not d or min(d) > reach:
                    return True                          # someone else close, or nobody where ours should be
        return self._at_risk()                      # partners overlapping in the picture

    def _sim(self, s, f, own=False):
        """Appearance similarity of whoever slot s follows now (own=True: its own player, not a
        newcomer standing in) and vector f. None: unknown -> neutral."""
        look = self.look[s] if own or self.alt[s] is None else self.alt[s]
        if look is None or f is None or len(look) != len(f):
            return None
        return float(look @ f)

    def _partners_own(self, s, f, sim, margin):
        """Whether f looks more like (by margin) the player of another slot on s's side."""
        if sim is None or f is None:
            return False
        side = range(0, self.per_side) if s < self.per_side else range(self.per_side, self.n)
        for p in side:
            if p != s and self._known(p) and self._distinct(s, p):
                q = self._sim(p, f)
                if q is not None and q - sim > margin:
                    return True
        return False

    def _is_partner(self, s, f):
        """Whether f looks like the player of another slot on s's side (and those two can be told apart)."""
        side = range(0, self.per_side) if s < self.per_side else range(self.per_side, self.n)
        return self._has_reid and any(p != s and self._known(p) and self._distinct(s, p)
                                      and (self._sim(p, f, own=True) or 0.0) >= self.STRANGER + 0.05 for p in side)

    def _distinct(self, s, p):
        """Whether the players of slots s and p can be told apart by their looks at all (a doubles
        pair in the same kit, seen small on a broadcast, cannot: there position and motion decide)."""
        a, b = self.look[s], self.look[p]
        if a is None or b is None or len(a) != len(b):
            return False
        similarity = float(a @ b)
        views = min(self.looks[s], self.looks[p])
        # Far players can spend most of a rally behind the near pair. Trust
        # very different ReID templates sooner, never colour histograms alone.
        return ((views >= self.SETTLED and similarity < self.DISTINCT)
                or (self._has_reid and views >= 8 and similarity < 0.72))

    def _known(self, s):
        return (self.alts[s] if self.alt[s] is not None else self.looks[s]) >= 5

    def _learn(self, s, f, fresh=False):
        """Learn the looks of whoever slot s follows. A newcomer seen clearly for long enough
        (ADOPT_S of detections) is taken as the slot's new player: pairs change between games."""
        if f is None:
            return
        if self.look[s] is None or len(self.look[s]) != len(f):
            self.look[s], self.looks[s], self.alt[s] = f.copy(), 1, None
            return
        if fresh:                                   # someone else in the slot's place, for now
            self.alt[s], self.alts[s] = f.copy(), 1
            self.events.append((self.n_updates, "newcomer", s))
            return
        a_look, n = (self.alt[s], self.alts[s]) if self.alt[s] is not None else (self.look[s], self.looks[s])
        a = max(0.05, 1.0 / (n + 1))                # an average of the first views, then slow
        v = (1 - a) * a_look + a * f
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        if self.alt[s] is None:
            self.look[s], self.looks[s] = v, n + 1
        else:
            self.alt[s], self.alts[s] = v, n + 1
            side = range(0, self.per_side) if s < self.per_side else range(self.per_side, self.n)
            if any(p != s and self.look[p] is not None and len(self.look[p]) == len(v) and float(self.look[p] @ v) >= self.SAME
                   for p in side):
                self.alts[s] = 1                    # it is the partner, not a newcomer: never adopted
            elif self.alts[s] >= self.adopt:
                self.look[s], self.looks[s], self.alt[s] = v, self.alts[s], None
                self.events.append((self.n_updates, "adopted", s))

    def _recover_feet(self, boxes, feet, cxy, kpts=None):
        """A truncated box can land across the net or beyond the far baseline.
        Correct those cases before splitting sides, only for a recent track
        with a matching head and a foreground person covering the feet."""
        recovered = {}
        for s, ref in enumerate(self.ref_bh):
            if ref is None or self.box[s] is None or self.miss[s] >= self.reacquire_after:
                continue
            height = self._ref_at(s, self.pos[s])
            sh_foot = self._ref_at(s, self.pos[s], "sh")
            prev = self.box[s]
            near = s < self.per_side
            # Never move a real opponent or bystander into a slot that already
            # has a plausible inside-court detection.
            if any(self._on_court(q, entering=True) and (q[1] > NET_Y) == near
                   and np.linalg.norm(q - self.pos[s]) < 1.2 for q in cxy):
                continue
            prev_cx = 0.5 * (prev[0] + prev[2])
            for i, box in enumerate(boxes):
                if i in recovered or (self._on_court(cxy[i], entering=True) and (cxy[i, 1] > NET_Y) == near):
                    continue
                bh = box[3] - box[1]
                if abs(feet[i, 0] - prev_cx) > 0.42 * height or abs(box[1] - prev[1]) > 0.18 * height:
                    continue
                sh_y = _pose_anchors(kpts[i])[0] if kpts is not None else None
                if sh_y is not None and sh_foot is not None:
                    bottom = self._floor_y(sh_y, sh_foot, feet[i, 0], self.pos[s])
                else:
                    bottom = self._floor_y(box[1], height, feet[i, 0], self.pos[s])
                height_here = bottom - box[1]          # his height where the feet would be (perspective)
                if not 0.35 * height_here < bh < 0.92 * height_here:
                    continue
                if box[3] >= bottom - 0.05 * height_here:
                    continue
                if not any(b[3] > bottom + 0.1 * height_here and b[0] < feet[i, 0] < b[2]
                           and b[1] < box[3] for b in boxes):
                    continue
                if any(p is not None and np.linalg.norm(cxy[i] - p) < 1.2 for p in self.pos):
                    continue
                xy = self.court.to_court([[feet[i, 0], bottom]])[0]
                if self._on_court(xy) and (xy[1] > NET_Y) == near \
                        and np.linalg.norm(xy - self.pos[s]) < max(1.5, self._depth_tol(self.pos[s], height)) \
                        and not self._stands_far(s, cxy[i], xy, kpts[i] if kpts is not None else None):
                    cxy[i] = xy
                    recovered[i] = s
        return recovered

    def _merge_far(self, frame, boxes, confs, kpts, far_fn, threshold, far_on_miss_only=False):
        """Run dedicated far-half crop when far players are missing or too small, then dedup."""
        froi = far_roi(self.court, frame.shape) if callable(far_fn) else None
        if froi is None:
            return boxes, confs, kpts
        base = court_roi(self.court, frame.shape) or (0, 0, frame.shape[1], frame.shape[0])
        froi_area = (froi[2] - froi[0]) * (froi[3] - froi[1])
        base_area = max(1, (base[2] - base[0]) * (base[3] - base[1]))
        n_far_strong = 0
        if len(boxes):
            s_idx = np.flatnonzero(confs >= threshold)
            if len(s_idx):
                s_xy = self.court.to_court(np.stack([(boxes[s_idx, 0] + boxes[s_idx, 2]) / 2, boxes[s_idx, 3]], 1))
                n_far_strong = sum(1 for xy in s_xy if self._on_court(xy) and xy[1] <= NET_Y)
        need_height = (not far_on_miss_only) and (froi[3] - froi[1]) < 0.38 * (base[3] - base[1])
        if froi_area < 0.65 * base_area and (n_far_strong < self.per_side or need_height or self.FAR_ALWAYS):
            res = _detect_region(far_fn, frame, froi)
            fb = np.asarray(res[0]).reshape(-1, 4)
            fc = np.asarray(res[1])
            fk = np.asarray(res[2]).reshape(-1, 17, 3) if (len(res) > 2 and res[2] is not None) else None
            if len(fb):
                f_xy = self.court.to_court(np.stack([(fb[:, 0] + fb[:, 2]) / 2, fb[:, 3]], 1))
                keep_far = [i for i, xy in enumerate(f_xy) if self._on_court(xy) and xy[1] <= NET_Y + 0.5]
                if keep_far:
                    boxes = np.concatenate([boxes, fb[keep_far]]) if len(boxes) else fb[keep_far]
                    confs = np.concatenate([confs, fc[keep_far]]) if len(confs) else fc[keep_far]
                    if kpts is not None and fk is not None:
                        kpts = np.concatenate([kpts, fk[keep_far]]) if len(kpts) else fk[keep_far]
                    floor = self.court.to_court(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1))
                    kept = _dedup_boxes(boxes, confs, list(range(len(boxes))), sides=floor[:, 1] > NET_Y)
                    boxes, confs = boxes[kept], confs[kept]
                    if kpts is not None:
                        kpts = kpts[kept]
        return boxes, confs, kpts

    def _matches_tracked_head(self, box):
        cx = 0.5 * (box[0] + box[2])
        for s, prev in enumerate(self.box):
            h = self.ref_bh[s]
            if prev is None or h is None or self.miss[s] >= self.reacquire_after:
                continue
            if abs(cx - 0.5 * (prev[0] + prev[2])) <= 0.45 * h and abs(box[1] - prev[1]) <= 0.20 * h:
                return True
        return False

    def _run_deferred_pose(self, frame, boxes, confs, pose_fn, threshold, max_weak=4):
        """Estimate top-down keypoints only for valid on-court (or occluded-slot) proposals."""
        kpts = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        if not len(boxes):
            return kpts
        cxy = self.court.to_court(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1))
        on_court = [i for i, xy in enumerate(cxy)
                    if (self._on_court(xy) or self._matches_tracked_head(boxes[i]))
                    and min(boxes[i, 2] - boxes[i, 0], boxes[i, 3] - boxes[i, 1]) >= 12]
        strong = [i for i in on_court if confs[i] >= threshold]
        weak = [i for i in on_court if confs[i] < threshold]
        if len(weak) > max_weak:
            weak.sort(key=lambda i: -confs[i])
            weak = weak[:max_weak]
        chosen = strong + weak
        if chosen:
            kpts[chosen] = pose_fn(frame, boxes[chosen])
        return kpts

    def detect(self, frame, detector):
        """Keep the normal threshold for assignment and identity learning.
        A detector without a separate proposal API is called exactly as before. It gets the whole frame,
        as documented, unless it says it can be given only the part around the court (court_crop)."""
        area = self.court if getattr(detector, "court_crop", False) else None
        is_pose = bool(getattr(detector, "is_pose", False))
        defer_pose = bool(getattr(detector, "defer_pose", False))
        far_on_miss = bool(getattr(detector, "far_on_miss_only", False))
        pose_fn = getattr(detector, "pose", None)
        propose_boxes = getattr(detector, "detect_candidates", None)
        propose_pose = getattr(detector, "detect_pose_candidates", None)
        threshold = getattr(detector, "conf", None)

        if is_pose and defer_pose and callable(pose_fn) and callable(propose_boxes) and threshold is not None:
            self._pose_local = getattr(detector, "detect_pose_local", None) if self.local_detector is not None else None
            boxes, confs = detect_in_court(propose_boxes, frame, area)
            boxes, confs = np.asarray(boxes).reshape(-1, 4), np.asarray(confs)
            boxes, confs, _ = self._merge_far(frame, boxes, confs, None,
                                                getattr(detector, "detect_far", None), threshold, True)
            kpts = self._run_deferred_pose(frame, boxes, confs, pose_fn, threshold)
            strong = confs >= threshold
            reserve = (boxes[~strong], confs[~strong], kpts[~strong]) if self.local_detector is not None else None
            return self.update(frame, boxes[strong], confs[strong], reserve=reserve, keypoints=kpts[strong])

        if is_pose and callable(propose_pose) and threshold is not None:
            self._pose_local = getattr(detector, "detect_pose_local", None) if self.local_detector is not None else None
            boxes, confs, kpts = detect_in_court(propose_pose, frame, area)
            boxes = np.asarray(boxes).reshape(-1, 4)
            confs = np.asarray(confs)
            kpts = np.asarray(kpts).reshape(-1, 17, 3) if kpts is not None else None
            boxes, confs, kpts = self._merge_far(frame, boxes, confs, kpts,
                                                   getattr(detector, "detect_pose_far", None), threshold, far_on_miss)
            strong = confs >= threshold
            if self.local_detector is None:
                return self.update(frame, boxes[strong], confs[strong],
                                   keypoints=kpts[strong] if kpts is not None else None)
            reserve = (boxes[~strong], confs[~strong], kpts[~strong] if kpts is not None else None)
            return self.update(frame, boxes[strong], confs[strong], reserve=reserve,
                               keypoints=kpts[strong] if kpts is not None else None)
        self._pose_local = None
        if self.local_detector is None or not callable(propose_boxes) or threshold is None:
            return self.update(frame, *detect_in_court(detector, frame, area))
        boxes, confs = detect_in_court(propose_boxes, frame, area)
        boxes, confs = np.asarray(boxes).reshape(-1, 4), np.asarray(confs)
        if far_on_miss:
            boxes, confs, _ = self._merge_far(frame, boxes, confs, None,
                                                getattr(detector, "detect_far", None), threshold, True)
        strong = confs >= threshold
        return self.update(frame, boxes[strong], confs[strong], reserve=(boxes[~strong], confs[~strong]))

    def search_stats(self):
        return dict(attempts=self.n_searches, recovered=self.n_recovered,
                    weak_recovered=self.n_weak_recovered)

    def _search_roi(self, frame, pred, h, pad_x=0.85, pad_top=1.35, pad_bot=0.35):
        x, y = self.court.to_image([pred])[0]
        fh, fw = frame.shape[:2]
        if not (0 <= x < fw and 0 <= y < fh):
            return None
        x0, y0 = max(0, int(x - pad_x * h)), max(0, int(y - pad_top * h))
        x1, y1 = min(fw, int(x + pad_x * h)), min(fh, int(y + pad_bot * h))
        return (x0, y0, x1, y1) if min(x1 - x0, y1 - y0) >= 48 else None

    _MOTION = ("pos", "vel", "_P", "ref_bh", "ref_sh_foot", "ref_torso", "ref_xy")

    def _motion_state(self):
        """Position, motion and size of every slot (the arrays are replaced, never changed in place)."""
        return {k: list(getattr(self, k)) for k in self._MOTION}

    def _restore_motion(self, s, state, src=None):
        for k in self._MOTION:
            getattr(self, k)[s] = state[k][s if src is None else src]

    def _prefer_own_weak(self, frame, out, gap, reserve, before):
        """A slot sits on a box that does not look like its player (below SAME), while a weak box from the same
        picture - too unsure to be a candidate on its own, as a far player half hidden behind the net or a near
        player is - near where he should be does, and clearly more so (OWN_GAIN): the weak box is him, the strong
        one is somebody next to him (a spectator, the next court). Needs the ReID look: colours alone do not
        separate players well enough to overrule a confident detection.
        before: _motion_state() before this picture. The strong box has already moved the slot: that is undone,
        else the weak one would be a second step for the same moment, starting from the wrong place."""
        if not self._has_reid or reserve is None or len(reserve[0]) == 0 or self.court.hidden:
            return
        res_kpts = reserve[2] if len(reserve) > 2 else None
        for s, match in enumerate(out):
            if match is None or self.looks[s] < 5 or self.ref_bh[s] is None or self.box[s] is None:
                continue
            f_now = self.appearance(frame, np.array([match[0]]))[0]
            sim_now = self._sim(s, f_now, own=True)          # against the slot's own player, not a newcomer
            if sim_now is None or sim_now >= self.SAME:
                continue
            src = next((b if s == a else a for a, b, _ in self.swaps if s in (a, b)), s)      # names just swapped
            if before["pos"][src] is None or before["ref_bh"][src] is None:
                continue                          # the slot was given to somebody only now
            after = self._motion_state()
            self._restore_motion(s, before, src)
            dt = gap + self.miss[s]
            pred, _, _ = self._kalman_predict(s, min(dt, max(1, round(0.2 * self.fps))))
            roi = self._search_roi(frame, pred, self._ref_at(s, pred), 0.85, 1.35, 0.35)
            others = list(out)
            others[s] = None
            best = None if roi is None else self._match_recovery(
                frame, others, s, pred, dt, roi, reserve[0], reserve[1], kpts=res_kpts, max_dist=1.5, min_sim=self.STRANGER + 0.05)
            if best is not None:
                sim_new = self._sim(s, self.appearance(frame, np.array([best[0]]))[0], own=True)
                if sim_new is None or sim_new < sim_now + self.OWN_GAIN:
                    best = None
            if best is None:
                self._restore_motion(s, after)
                continue
            self._kalman_update(s, best[1], dt, noisy=True)
            out[s] = best
            self.n_weak_recovered += 1
            self.events.append((self.n_updates, "own_weak", s))

    def _search_missing(self, frame, out, gap, reserve):
        """One small crop at most per 100 ms, only after the main assignment.
        Local matches never extend the search window or teach the appearance model."""
        for s, match in enumerate(out):
            if match is not None:
                self._last_primary[s] = self._since
        if self.court.hidden:
            return
        can_crop = self._since - max(self._last_search) >= self._search_stride
        have_weak = reserve is not None and len(reserve[0]) > 0
        if not can_crop and not have_weak:
            return
        res_kpts = reserve[2] if (have_weak and len(reserve) > 2) else None
        eligible = []
        for s, last in enumerate(self._last_primary):
            if out[s] is not None or last is None:
                continue
            since_last = self._since - last
            if since_last > self.reseed:
                continue
            if self._known(s) and self.ref_bh[s] is not None:
                dt = self.miss[s] + gap
                expired = since_last > self.reacquire_after
                pred, _, _ = self._kalman_predict(s, min(dt, max(1, round(0.2 * self.fps))))
                pad = (1.6, 1.6, 0.8) if expired else (0.85, 1.35, 0.35)
                roi = self._search_roi(frame, pred, self._ref_at(s, pred), *pad)
                # Try a weak box from the main pass before spending a second YOLO inference.
                if have_weak and roi is not None:
                    best = self._match_recovery(frame, out, s, pred, dt, roi, reserve[0], reserve[1],
                                                kpts=res_kpts, max_dist=2.8 if expired else 1.5)
                    if best is not None:
                        self._kalman_update(s, best[1], dt, noisy=True)
                        out[s] = best
                        self.n_weak_recovered += 1
                        continue
                if not expired:
                    eligible.append((s, pred, roi, dt))
            elif have_weak and since_last <= round(0.2 * self.fps):
                # A player behind an opponent may have no clean ReID template
                # yet. Only bridge a very short gap with a near-identical box.
                prev = self.box[s]
                h = prev[3] - prev[1]
                x0, y0, x1, y1 = prev
                pad = h / 3
                roi = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
                dt = gap + self.miss[s]
                pred, _, _ = self._kalman_predict(s, dt)
                match = self._match_recovery(frame, out, s, pred, dt, roi, reserve[0], reserve[1],
                                             kpts=res_kpts, bootstrap=True)
                if match is not None:
                    self._kalman_update(s, match[1], dt, noisy=True)
                    out[s] = match
                    self.n_weak_recovered += 1
        if not eligible or not can_crop:
            return
        # Rotate between simultaneous misses, prioritising smaller players on ties.
        s, pred, roi, dt = min(eligible, key=lambda item: (self._last_search[item[0]], self.ref_bh[item[0]]))
        if roi is None:
            return
        self._last_search[s] = self._since
        self.n_searches += 1
        local_fn = self._pose_local if callable(self._pose_local) else self.local_detector
        local = _detect_region(local_fn, frame, roi)
        lk = local[2] if len(local) > 2 else None
        best = self._match_recovery(frame, out, s, pred, dt, roi, local[0], local[1], kpts=lk)
        if best is None:
            return
        self.n_recovered += 1
        self._kalman_update(s, best[1], dt, noisy=True)
        out[s] = best

    def _estimate_occluded_feet(self, box, ci, exp_h, ref_pos, side, *, entering=False, sh_y=None, ref_sh_foot=None):
        """When net/foreground cuts off legs, project feet from shoulders (if clear) or head + height."""
        cx = 0.5 * (box[0] + box[2])
        if sh_y is not None and ref_sh_foot is not None:
            foot_y = self._floor_y(sh_y, ref_sh_foot, cx, ref_pos)
        else:
            foot_y = self._floor_y(box[1], exp_h, cx, ref_pos)
        estimate = self.court.to_court([[cx, foot_y]])[0]
        if not self._on_court(estimate, entering=entering) or (estimate[1] > NET_Y) != (side == 0):
            return ci, False
        d_raw = float(np.linalg.norm(ci - ref_pos))
        if d_raw > 0.75 and float(np.linalg.norm(estimate - ref_pos)) < 0.80 * d_raw:
            return estimate, True
        return ci, False

    def _match_recovery(self, frame, out, s, pred, dt, roi, boxes, confs, kpts=None, bootstrap=False, max_dist=1.5,
                        min_sim=None):
        x0, y0, x1, y1 = roi
        prev = self.box[s]
        ref_pos = self.pos[s] if self.pos[s] is not None else pred
        h0 = prev[3] - prev[1] if bootstrap else self._ref_at(s, ref_pos)      # pixels at ref_pos
        sh0 = None if bootstrap else self._ref_at(s, ref_pos, "sh")
        h = h0 if bootstrap else h0 * self._scale_between(ref_pos, pred)   # ... and at where he should be now
        pred_top = self.court.to_image([pred])[0][1] - h if not bootstrap else None
        side = 0 if s < self.per_side else 1
        min_ratio = 0.65 if bootstrap else 0.45
        dist_limit = min(max_dist, 0.45 + self.max_speed * min(dt, self.reseed if max_dist > 1.5 else self.reacquire_after) / self.fps)
        candidates = []
        for idx_b, (box, conf) in enumerate(zip(boxes, confs)):
            l, top, r, bot = box
            bh = bot - top
            # A person truncated by the crop often looks like a smaller player.
            if min(l - x0, top - y0, x1 - r, y1 - bot) < 2 or not min_ratio * h <= bh <= 1.35 * h:
                continue
            cx = (l + r) / 2
            kp = kpts[idx_b] if kpts is not None else None
            xy = self._snap_far(self.court.to_court([[cx, bot]]), [box], None if kp is None else [kp])[0]
            sh_y, hip_c, ank_c = _pose_anchors(kpts[idx_b]) if kpts is not None else (None, 0.0, 0.0)
            ank_missing = kpts is not None and (sh_y is not None or hip_c >= 0.45) and ank_c < 0.40
            sh_cut = sh_y is not None and sh0 is not None and bot - sh_y < 0.90 * self._ref_at(s, pred, "sh")
            if not bootstrap and (bh < 0.85 * h or sh_cut or (ank_missing and bh < 0.95 * h)) \
                    and ((pred_top is not None and abs(top - pred_top) <= 0.25 * h) or sh_cut):
                est, est_ok = self._estimate_occluded_feet(box, xy, h0, ref_pos, side, entering=True,
                                                           sh_y=sh_y, ref_sh_foot=sh0)
                if est_ok and not self._stands_far(s, self.court.to_court([[cx, bot]])[0], est, kp):
                    xy = est
            if not self._on_court(xy, entering=True) or (xy[1] > NET_Y) != (s < self.per_side):
                continue
            raw_xy = self.court.to_court([[cx, bot]])[0]
            if not (0.0 <= raw_xy[0] <= W and 0.0 <= raw_xy[1] <= L) and self._is_bystander(raw_xy, box, ref_pos):
                continue
            dist = np.linalg.norm(xy - pred)
            if dist > dist_limit:
                continue
            if bootstrap and (dist > 0.8 or not _same_detection(box, prev)
                              or abs(bot - prev[3]) > 0.1 * h or abs(top - prev[1]) > 0.12 * h
                              or abs(l + r - prev[0] - prev[2]) > 0.4 * h):
                continue
            # A second box for a matched player must not fill the missing slot.
            if any(m is not None and (_same_detection(box, m[0]) or np.linalg.norm(xy - m[1]) < 0.25)
                   for m in out):
                continue
            candidates.append((box, xy, dist, conf))
        if not candidates:
            return
        feats = self.appearance(frame, np.array([c[0] for c in candidates]))
        best, best_cost = None, np.inf
        for (box, xy, dist, conf), feat in zip(candidates, feats):
            sim = self._sim(s, feat)
            if (sim is None and not bootstrap) or (sim is not None and sim < (self.SAME if min_sim is None else min_sim)) \
                    or self._partners_own(s, feat, sim, 0.03) or self._is_outsider(feat, sim):
                continue
            cost = dist + self.W_APP * (1 - (sim if sim is not None else self.SAME)) + 0.5 * (1 - conf)
            if cost < best_cost:
                best, best_cost = (box, xy), cost
        return best

    def update(self, frame, boxes, confs, *, reserve=None, keypoints=None):
        gap, self.gap = self.gap, 1
        self._since += 1
        self.swaps = []
        self.n_updates += 1
        kpts = np.asarray(keypoints).reshape(-1, 17, 3) if keypoints is not None else None
        gate = 3.5 + self.max_speed * (gap - 1) / self.fps
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1) if len(boxes) else np.zeros((0, 2))
        cxy = self.court.to_court(feet) if len(feet) else np.zeros((0, 2))
        self._raw = np.array(cxy, np.float64, copy=True)      # unsnapped floor points (bystander memory)
        cxy = self._snap_far(cxy, boxes, kpts)
        recovered = self._recover_feet(boxes, feet, cxy, kpts=kpts)
        keep = [i for i in range(len(boxes)) if self._on_court(cxy[i])]
        side_of = lambda i: 0 if cxy[i][1] > NET_Y else 1
        cands = {side: _dedup_boxes(boxes, confs, [i for i in keep if side_of(i) == side])[: self.per_side + 4]
                 for side in (0, 1)}
        idx = cands[0] + cands[1]
        out = [None] * self.n
        fh, fw = frame.shape[:2]
        # a box cut by the left or right edge of the picture (a spectator next to the camera) shows
        # no feet: where it stands is unknown, so it is never taken as someone entering the court.
        # (The bottom edge is not counted: a broadcast often cuts the near players' feet off.)
        cut = {i for i in idx if boxes[i][0] < 3 or boxes[i][2] > fw - 3}
        feats = dict(zip(idx, self.appearance(frame, boxes[idx]))) if idx and self._needs_looks(cands, cxy, gap, cut) else {}
        before = self._motion_state()               # as it was before this picture (see _prefer_own_weak)
        for side in (0, 1):  # 0 = near (y > net), 1 = far
            cand = cands[side]
            inside = {i for i in cand if self._on_court(cxy[i], entering=True) and i not in cut}
            late = [i for i in cand if i not in inside and i not in cut and self._behind_far_line(cxy[i], boxes[i])] \
                if side == 1 and self._since > self.ENTER_WAIT_S * self.fps else []
            overlaps = {i for i in cand if i in recovered or any(j != i and _overlap(boxes[i], boxes[j]) for j in idx)}
            partner_overlap = {i for i in overlaps if i in recovered
                               or any(j != i and _overlap(boxes[i], boxes[j]) for j in cand)}
            slots = list(range(side * self.per_side, (side + 1) * self.per_side))
            if all(self.pos[s] is None for s in slots):
                ins = [i for i in cand if i in inside]
                ins += late[:max(0, self.per_side - len(ins))]          # only when too few stand inside the lines
                plausible = [i for i in ins if boxes[i][3] - boxes[i][1] >= 0.04 * fh]
                pool = plausible if plausible or len(ins) < self.per_side else ins
                if pool:
                    if all(self.look[s] is not None for s in slots) and all(feats.get(i) is not None for i in pool):
                        # after a cut: by looks
                        sims = np.array([[self._sim(s, feats[i], own=True) or 0.0 for i in pool] for s in slots])
                        ra, cb = linear_sum_assignment(-sims)
                        pairs = [(slots[a], pool[b], sims[a, b]) for a, b in zip(ra, cb)]
                    else:
                        # first time: left to right by image x so names map predictably
                        chosen = sorted(pool[: self.per_side], key=lambda i: feet[i][0])
                        # A lone player at startup gets the slot on their side
                        # of the centre line, regardless of detection stride.
                        if len(chosen) == 1 and self.per_side == 2:
                            slots = [slots[int(cxy[chosen[0], 0] > W / 2)]]
                        pairs = [(s, i, None) for s, i in zip(slots, chosen)]
                    for s, i, sim in pairs:
                        self._kalman_init(s, cxy[i])
                        if i not in overlaps:
                            self.ref_bh[s] = float(boxes[i][3] - boxes[i][1])
                            self.ref_xy[s] = np.asarray(cxy[i], np.float64).copy()
                        # clearly the same player: his name, learning on; otherwise (a moved or zoomed
                        # camera, another match) followed as a newcomer, in the order of the looks
                        if sim is not None and sim >= self.SAME:
                            self.alt[s] = None
                            self._learn(s, feats.get(i))
                        else:
                            self._learn(s, feats.get(i), fresh=self.look[s] is not None)
                        out[s] = (boxes[i], cxy[i])
                continue
            if not cand:
                continue
            cost = np.full((len(slots), len(cand)), 1e3)
            motion = np.zeros_like(cost)        # picture continuity, see below (not part of the gate)
            adj_cxy = {}                        # (s, i) -> (court_xy, occluded_feet)
            for a, s in enumerate(slots):
                if self.pos[s] is None:
                    for b, i in enumerate(cand):
                        if (i in inside or i in late) and i not in recovered and boxes[i][3] - boxes[i][1] >= 0.04 * fh:
                            cost[a, b] = 5.0 if i in inside else 5.5
                    continue
                dt = gap + self.miss[s] if self.miss[s] <= 2 * gap else gap
                pred, _, _ = self._kalman_predict(s, dt)
                slot_gate = gate + self.max_speed * min(self.miss[s], self.reacquire_after) / self.fps
                step_out_gate = 0.65 + self.max_speed * dt / self.fps
                occluded_pred = self._pred_occluded(pred, boxes, idx)
                known = self._known(s)
                for b, i in enumerate(cand):
                    if i in recovered and recovered[i] != s:
                        continue
                    sim = self._sim(s, feats.get(i))
                    if sim is not None and known and sim < self.STRANGER:
                        continue                  # looks like someone else altogether
                    outside = not (0.0 <= self._raw[i, 0] <= W and 0.0 <= self._raw[i, 1] <= L)
                    if known and (outside or self.miss[s] > 2 * gap) and self._is_outsider(feats.get(i), sim):
                        continue
                    # A partner's shirt inside the crop can explain a better
                    # partner match. An opponent across the net cannot, but
                    # require a larger similarity margin while partly hidden.
                    margin = 0.12 if i in overlaps else 0.08
                    check_owner = i not in overlaps or (self._has_reid and i not in partner_overlap)
                    if check_owner and self._partners_own(s, feats.get(i), sim, margin):
                        continue
                    if outside and self._is_bystander(self._raw[i], boxes[i], self.pos[s]):
                        continue
                    if i not in inside:
                        cont = self.miss[s] <= 2 * gap
                        if (sim is not None and sim < (self.STEP_OUT_CONT if cont else self.STEP_OUT)) or (sim is None and known) \
                                or (not cont and not (self.REJOIN_OUT and sim is not None and sim >= self.SAME)):
                            # outside the lines: only the slot's own player stepping out (seen a moment
                            # ago, same looks), not someone standing there while ours is hidden
                            continue
                        if occluded_pred and self._on_court(self.pos[s], entering=True):
                            continue              # hidden behind a foreground player: hold rather than jump outside
                    ci = cxy[i]
                    occl = i in recovered
                    bh_i = boxes[i][3] - boxes[i][1]
                    prev_b = self.box[s]
                    exp_h0 = self._ref_at(s, self.pos[s]) if self.ref_bh[s] is not None else (   # pixels at the slot's position
                        (prev_b[3] - prev_b[1]) if prev_b is not None else 0.0
                    )
                    sh_foot0 = self._ref_at(s, self.pos[s], "sh")
                    exp_h = exp_h0 * self._scale_between(self.pos[s], pred)         # ... at where it is expected
                    if not occl and exp_h > 0:
                        sh_y, hip_c, ank_c = _pose_anchors(kpts[i]) if kpts is not None else (None, 0.0, 0.0)
                        ank_missing = kpts is not None and (sh_y is not None or hip_c >= 0.45) and ank_c < 0.40
                        sh_cut = sh_y is not None and sh_foot0 is not None and boxes[i][3] - sh_y < 0.90 * self._ref_at(s, pred, "sh")
                        if i in overlaps and self.ref_bh[s] is not None and (bh_i < 0.78 * exp_h or sh_cut or ank_missing):
                            # legs hidden behind partner: estimate floor contact from shoulders (if clear) or head + height
                            if sh_y is not None and sh_foot0 is not None:
                                foot_y = self._floor_y(sh_y, sh_foot0, feet[i, 0], self.pos[s])
                            else:
                                foot_y = self._floor_y(boxes[i][1], exp_h0, feet[i, 0], self.pos[s])
                            estimate = self.court.to_court([[feet[i, 0], foot_y]])[0]
                            if self._on_court(estimate) and (estimate[1] > NET_Y) == (side == 0) \
                                    and np.linalg.norm(estimate - pred) < np.linalg.norm(ci - pred) \
                                    and not self._stands_far(s, self._raw[i], estimate, kpts[i] if kpts is not None else None):
                                ci, occl = estimate, True
                        elif prev_b is not None and (
                                self.miss[s] <= 2 * gap
                                or (self.ref_bh[s] is not None and self.miss[s] <= self.reacquire_after)):
                            if (bh_i < 0.88 * exp_h or sh_cut or (ank_missing and bh_i < 0.95 * exp_h)) \
                                    and (abs(boxes[i][1] - prev_b[1]) <= 0.20 * exp_h or sh_cut) \
                                    and (sim is None or sim >= self.STRANGER):
                                # legs cut off by the net or lifted in a jump: keep floor estimate from shoulders/head + height
                                est, est_ok = self._estimate_occluded_feet(boxes[i], ci, exp_h0, self.pos[s], side,
                                                                           sh_y=sh_y, ref_sh_foot=sh_foot0)
                                if est_ok and not self._stands_far(s, self._raw[i], est, kpts[i] if kpts is not None else None):
                                    ci, occl = est, True
                    phys_dist = float(np.linalg.norm(ci - pred))
                    if i not in inside and phys_dist > step_out_gate:
                        continue
                    if occluded_pred:
                        on_court_confirmed = i in inside and (not known or (sim is not None and sim >= self.SAME))
                        occ_gate = max(
                            step_out_gate,
                            1.0 + self.max_speed * (gap + min(self.miss[s], self.reacquire_after)) / self.fps,
                        ) if on_court_confirmed else step_out_gate
                        if phys_dist > occ_gate:
                            continue
                    if phys_dist > slot_gate:
                        continue
                    # Jumps over ~2.2 m in a short step require strong appearance confirmation
                    if phys_dist > 2.2 + self.max_speed * dt / self.fps and (sim is None or sim < self.SAME):
                        continue
                    adj_cxy[(s, i)] = (ci, occl)
                    app = 0.0 if sim is None else 1.0 - sim
                    # Reject impossible matches before assignment so they cannot
                    # take a valid detection away from the other player.
                    score = phys_dist + self.W_APP * app
                    if score > slot_gate + self.W_APP * 0.35:
                        continue
                    cost[a, b] = score
                    motion[a, b] = _box_motion(self.box[s], boxes[i], gap)
            # Doubles partners wear the same kit and, when one stands behind the other, the hidden
            # one's feet (box bottom) are cut off: its court position jumps a metre or two towards
            # the net, onto its partner, and distance + colour alone swap the two names. Where the
            # box moved in the picture does not suffer from that, so it decides between them.
            ra, cb = linear_sum_assignment(cost + motion)
            used = {}
            occluded_slots = set()
            for a, b in zip(ra, cb):
                s, i = slots[a], cand[b]
                if cost[a, b] >= 1e3:
                    continue
                used[s] = i
                ci, occl = adj_cxy.get((s, i), (cxy[i], False))
                if occl:
                    occluded_slots.add(s)
                dt = gap + self.miss[s] if self.miss[s] <= 2 * gap else gap
                self._kalman_update(s, ci, dt, noisy=occl or (i in overlaps))
                out[s] = (boxes[i], self.pos[s].copy() if occl else ci)
            # A slot that found nobody for a while takes back its own player - the one inside the
            # lines who looks like it, wherever it reappears - and only after a long time without
            # him (pairs change between games) whoever is inside the lines, learning the new looks.
            free = [i for i in cand if i not in used.values() and i not in recovered and i not in cut
                    and (i in inside or self.OUT_BACK) and not self._is_bystander(self._raw[i], boxes[i], None)]
            lost = [s for s in slots if out[s] is None and self.pos[s] is not None and self.miss[s] >= self.reacquire_after]
            if lost and free:
                c = np.full((len(lost), len(free)), 1e3)
                for a, s in enumerate(lost):
                    for b, i in enumerate(free):
                        sim = self._sim(s, feats.get(i))
                        if i not in inside:
                            q = self._outsider_sim(feats.get(i))
                            if q is None or sim is None or sim < max(self.SAME, q) or self._partners_own(s, feats.get(i), sim, 0.0):
                                continue
                        elif self._is_outsider(feats.get(i), self._sim(s, feats.get(i), own=True)):
                            continue
                        elif sim is not None and sim < self.SAME and self._is_partner(s, feats.get(i)):
                            continue              # the partner, out of sight for a moment: no newcomer
                        if sim is None or sim >= self.SAME or self.miss[s] >= self.reseed:
                            c[a, b] = self.W_APP * (1.0 - (sim if sim is not None else self.SAME)) \
                                + 0.3 * np.linalg.norm(cxy[i] - self.pos[s])
                for a, b in zip(*linear_sum_assignment(c)):
                    if c[a, b] >= 1e3:
                        continue
                    s, i = lost[a], free[b]
                    sim = self._sim(s, feats.get(i))
                    if sim is not None and sim < self.SAME:
                        self._learn(s, feats.get(i), fresh=True)       # someone else, followed meanwhile
                    self._kalman_init(s, cxy[i], reset_bh=sim is not None and sim < self.SAME)
                    used[s] = i
                    out[s] = (boxes[i], cxy[i])
            # a slot following a newcomer: its own player is back (inside, unclaimed, looking like
            # him) -> the name goes back to him
            for s in slots:
                if self.alt[s] is None:
                    continue
                back = [(self._sim(s, feats.get(i), own=True), i) for i in cand
                        if i in inside and i not in used.values() and i not in recovered]
                back = [(x, i) for x, i in back if x is not None and x >= self.SAME]
                if back:
                    _, i = max(back)
                    self.alt[s] = None
                    self._kalman_init(s, cxy[i])
                    used[s] = i
                    out[s] = (boxes[i], cxy[i])
                    self.events.append((self.n_updates, "returned", s))
            if self.per_side == 2 and self._check_swap(side, slots, used, feats, boxes):
                out[slots[0]], out[slots[1]] = out[slots[1]], out[slots[0]]
            self._update_bystanders(cand, used, out, boxes, self._raw, slots,
                                    register=all(out[s] is not None for s in slots))
            # learn from clear views only: inside the lines, nobody overlapping, and alike already
            for s, i in used.items():
                f = feats.get(i)
                sim = self._sim(s, f)
                clear = i in inside and i not in overlaps and s not in occluded_slots
                # A wide foreground box's padding can block every clear view
                # of a small far-side player. Bootstrap only from actual gaps,
                # retaining the full margin for teammates and established IDs.
                if side == 1 and not clear and not self._known(s) and i in inside and i not in recovered and s not in occluded_slots:
                    clear = not any(j != i and _overlap(boxes[i], boxes[j], pad=0.1 if j in cand else 0)
                                    for j in idx)
                sh_y, hip_c, ank_c = _pose_anchors(kpts[i]) if kpts is not None else (None, 0.0, 0.0)
                if clear and kpts is not None and (sh_y is not None or hip_c >= 0.45) and ank_c < 0.35:
                    clear = False                 # ankles missing while torso visible -> legs truncated, do not corrupt height/ReID
                if clear:
                    # a clear view: the heights move towards what is seen here, and are now measured here
                    here = np.asarray(self._raw[i], np.float64)
                    bh_i = float(boxes[i][3] - boxes[i][1])
                    self.ref_bh[s] = bh_i if self.ref_bh[s] is None else \
                        0.85 * self._ref_at(s, here) + 0.15 * bh_i
                    if sh_y is not None and ank_c >= 0.50:
                        sh_foot = float(boxes[i][3] - sh_y)
                        self.ref_sh_foot[s] = sh_foot if self.ref_sh_foot[s] is None else \
                            0.85 * self._ref_at(s, here, "sh") + 0.15 * sh_foot
                    elif self.ref_sh_foot[s] is not None:
                        self.ref_sh_foot[s] = self._ref_at(s, here, "sh")
                    torso = _torso(kpts[i], 0.5) if kpts is not None else None
                    if torso is not None:
                        old = self.ref_torso[s]
                        if old is not None:           # upright is what counts: bending down shortens it for a moment
                            was = old[0] * self._px_per_m(here, 12.0) / self._px_per_m(old[1], 12.0)
                            torso = was + (0.2 if torso > was else 0.05) * (torso - was)
                        self.ref_torso[s] = (torso, here)
                    self.ref_xy[s] = here
                if clear and (sim is None or sim >= self.SAME or not self._known(s)) \
                        and not self._partners_own(s, f, sim, 0.03):
                    self._learn(s, f)
        if self.local_detector is not None:
            self._prefer_own_weak(frame, out, gap, reserve, before)
            self._search_missing(frame, out, gap, reserve)
        self._remember_outsiders(frame, boxes, self._raw, out)
        for s in range(self.n):
            self.miss[s] = 0 if out[s] is not None else self.miss[s] + gap
            if out[s] is not None:
                self.box[s] = out[s][0]
        self.init_done = all(p is not None for p in self.pos)
        if self.keep_records:
            for a, b, back in self.swaps:          # names were swapped for a while: fix them there too
                for r in self.records[len(self.records) - back + 1:]:
                    if r is not None:
                        r[a], r[b] = r[b], r[a]
        out = self._hold(out, boxes)
        if self.keep_records:
            self.records.append(out)
        return out

    def _hold(self, out, boxes=()):
        """A player hidden for a moment (behind his partner or an opponent) is still where he was: the
        output keeps his last box for up to HOLD_S seconds, flagged in ``self.held``. The tracker's own
        state is untouched - the held box is not a detection and is never learnt from."""
        self.held = set()
        if self.HOLD_S <= 0:
            return out
        limit = self.HOLD_S * self.fps
        res = list(out)
        for s in range(self.n):
            if res[s] is None and self.box[s] is not None and self.pos[s] is not None and 0 < self.miss[s] <= limit:
                if self.miss[s] > self.HOLD_BARE_S * self.fps and not any(_covers(b, self.box[s]) for b in boxes):
                    continue
                res[s] = Held((self.box[s], self.pos[s].copy()))
                self.held.add(s)
        return res

    def _check_swap(self, side, slots, used, feats, boxes):
        """Both partners seen apart, each looking more like the other's player than like its own,
        several detections in a row: the names were swapped (crossing, one hidden behind the
        other) - swap them back. The frames since the first such detection are relabelled too."""
        a, b = slots
        if a not in used or b not in used or not self._known(a) or not self._known(b) \
                or self.alt[a] is not None or self.alt[b] is not None:
            return False
        ia, ib = used[a], used[b]
        s = [self._sim(a, feats.get(ia)), self._sim(b, feats.get(ib)), self._sim(a, feats.get(ib)), self._sim(b, feats.get(ia))]
        if any(x is None for x in s):
            return False
        gain = (s[2] + s[3]) - (s[0] + s[1])
        if _overlap(boxes[ia], boxes[ib]) or not self._distinct(a, b):
            # standing together (the boxes share pixels) or looks not (yet) a reliable tell: only overwhelming evidence
            # counts - each box looks clearly more like the other's player. (Partners that stay together for
            # a long time would otherwise never be sorted out: they are "overlapping" all the while.)
            if not (self._has_reid and gain > self.STRONG_GAIN and s[2] > s[0] + 0.05 and s[3] > s[1] + 0.05):
                return False
        if gain > self.SWAP_MARGIN:
            if self.votes[side] == 0:
                self.vote_from[side] = self._since
            self.votes[side] += 1
        elif gain < 0:
            self.votes[side] = 0
        if self.votes[side] >= self.SWAP_VOTES:
            self.votes[side] = 0
            back = self._since - self.vote_from[side] + 1
            for arr in (self.pos, self.vel, self.box, self.miss, self._P, self.ref_bh,
                        self.ref_sh_foot, self.ref_torso, self.ref_xy, self._last_primary, self._last_search):
                arr[a], arr[b] = arr[b], arr[a]
            used[a], used[b] = used[b], used[a]
            self.swaps.append((a, b, back))
            self.events.append((self.n_updates, "swap", a))
            return True
        return False


def _same_detection(p, q):
    """Substantial IoU or the same feet, even if a second pass changed box width."""
    w = max(0, min(p[2], q[2]) - max(p[0], q[0]))
    h = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    area = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1])
    return 3 * w * h >= area or (w > 0 and abs(p[3] - q[3]) < 0.1 * h)


def _same_stranger(p, q):
    """Whether image boxes p and q (some detections apart) are the same standing person: they overlap a lot,
    or the box hardly moved sideways (a quarter of its height at most), has the same floor line and size.
    Court metres would not do: far from the camera two people a pace apart are under a metre apart."""
    if _iou(p, q) >= 0.4:
        return True
    hp, hq = p[3] - p[1], q[3] - q[1]
    h = max(min(hp, hq), 1.0)
    return (abs((p[0] + p[2] - q[0] - q[2]) / 2) <= 0.25 * h and abs(p[3] - q[3]) <= 0.15 * h
            and 0.7 <= hp / max(hq, 1.0) <= 1.4)


def _iou(p, q):
    """Intersection over union of two image boxes."""
    w = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    h = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = w * h
    return inter / max((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter, 1e-9)


def _covers(front, box):
    """Whether the person in `front` (standing nearer: the box ends lower) hides a good part of `box`."""
    w = min(front[2], box[2]) - max(front[0], box[0])
    h = min(front[3], box[3]) - max(front[1], box[1])
    return front[3] > box[3] and w > 0.3 * (box[2] - box[0]) and h > 0.3 * (box[3] - box[1])


def _overlap(p, q, pad=0.1):
    """Two image boxes touching (with a margin of pad x the wider one)."""
    m = pad * max(p[2] - p[0], q[2] - q[0])
    return p[0] - m < q[2] and q[0] - m < p[2] and p[1] < q[3] and q[1] < p[3]


def recourt(record, court, previous=None):
    """One frame's tracker output with the court positions recomputed for another court."""
    if record is None:
        return None
    if previous is not None:
        # A corrected ground contact may differ from the visible box bottom.
        moved = [None if r is None else (r[0], court.to_court(previous.to_image([r[1]]))[0]) for r in record]
    else:
        moved = [None if r is None else (r[0], court.to_court([[(r[0][0] + r[0][2]) / 2, r[0][3]]])[0]) for r in record]
    return [Held(m) if isinstance(r, Held) else m for r, m in zip(record, moved)]


def _interp(x, xp, fp, smooth=False):
    """np.interp, or (smooth=True) a shape-preserving cubic through the samples: with sparse
    detections straight lines cut the corners of a player's path (distance comes out short)."""
    if smooth and len(xp) >= 3:
        from scipy.interpolate import PchipInterpolator
        y = PchipInterpolator(xp, fp, extrapolate=False)(x)
        y[x < xp[0]], y[x > xp[-1]] = fp[0], fp[-1]
        return y
    return np.interp(x, xp, fp)


@lru_cache(maxsize=16)
def _savgol_parts(win, order):
    """Savitzky-Golay pieces that depend only on the window: the kernel, and for the ends the
    least-squares polynomial fit over the first / last window as a matrix (it is linear in the data)."""
    v = np.vander(np.arange(win, dtype=np.float64), order + 1)
    fit = v @ np.linalg.pinv(v)                     # data -> fitted values at the same points
    half = win // 2
    return savgol_coeffs(win, order), fit[:half], fit[win - half:]


def _savgol(x, win, order=2):
    """scipy's savgol_filter(x, win, order, axis=0) in its default 'interp' mode, without working
    out the kernel and polynomial-fitting both ends again on every call: live analysis smooths
    every track of the window several times a second, and that was most of its CPU time."""
    coeffs, head, tail = _savgol_parts(win, order)
    y = convolve1d(x, coeffs, axis=0, mode="constant")
    y[:len(head)] = head @ x[:win]
    y[len(y) - len(tail):] = tail @ x[len(x) - win:]
    return y


def smooth_window(fps):
    """Length (odd, frames) of the Savitzky-Golay window that smooths player tracks: ~0.6 s."""
    return int(max(5, round(fps * 0.6)) // 2 * 2 + 1)


PATH_CALM = 4.0      # smoothing (s) of the path whose length is reported, per metre that one image pixel stands for
PATH_CALM_MAX = 0.35


def _m_per_px(xy, court, frames):
    """Metres on the court that one image pixel stands for at each point, across (x) and along (y) the court,
    in the camera view of its frame."""
    out = np.empty_like(xy)
    views = [court.at(f) for f in frames]
    for view in {id(v): v for v in views}.values():
        k = np.array([v is view for v in views])
        p = view.to_image(xy[k])
        for ax, d in ((0, (0.25, 0.0)), (1, (0.0, 0.25))):
            out[k, ax] = 0.25 / np.maximum(np.linalg.norm(view.to_image(xy[k] + np.array(d)) - p, axis=1), 1e-3)
    return out


def _calm_path(xy, court, fps, frame0=0):
    """The path whose length is the distance covered. Around the far baseline one pixel up or down is ~0.1 m on
    the court (0.02 m at the near one): the jitter of a box's lower edge alone added ~50 % to a far player's
    distance. Smoothed by as much as a pixel weighs at that place: hardly at all near the camera. Looks at
    most 2 x PATH_CALM_MAX seconds ahead (live mode has a second). frame0: frame of xy[0], for the camera
    view (Court.at) it was seen in."""
    m_per_px = _m_per_px(xy, court, range(frame0, frame0 + len(xy)))
    out = np.empty_like(xy)
    levels = np.linspace(0.0, PATH_CALM_MAX, 5)
    k = np.arange(len(xy))
    for ax in (0, 1):
        want = np.clip(PATH_CALM * m_per_px[:, ax], 0.0, PATH_CALM_MAX)
        rows = [xy[:, ax]]
        for sd in levels[1:] * fps:
            h = max(1, int(2 * sd))
            w = np.exp(-0.5 * (np.arange(-h, h + 1) / max(sd, 1e-3)) ** 2)
            rows.append(np.convolve(np.pad(xy[:, ax], h, mode="edge"), w / w.sum(), "valid"))
        rows = np.stack(rows)
        i = np.clip(np.searchsorted(levels, want) - 1, 0, len(levels) - 2)
        f = (want - levels[i]) / (levels[i + 1] - levels[i])
        out[:, ax] = (1 - f) * rows[i, k] + f * rows[i + 1, k]
    return out


def finalize_tracks(records, fps, max_gap_s=1.0, breaks=(), hold=0, court=None, frame0=0):
    """records -> per slot arrays: court xy (N,2), boxes (N,4), valid mask; smoothed + gap-filled.
    step[i] = metres moved between frame i and i+1, dist = its running sum.
    breaks: indices where a new scene starts (cuts): nothing is interpolated, smoothed or counted
    as movement across them.
    hold: frames before the first / after the last detection of each part that keep that
    detection (detector run every hold + 1 frames: a part's ends fall between two detections).
    court: the distance covered is measured on a path calmed according to the size of a pixel on it (_calm_path).
    frame0: frame number of records[0] for `court`, which may have one view per scene (Court.at).
    Boxes the tracker kept for a hidden player (Held) only fill what cannot be interpolated between
    two real detections: he moved meanwhile, standing still and then jumping would be wrong."""
    breaks = sorted(b for b in breaks if 0 < b < len(records))
    if breaks:
        parts = [finalize_tracks(records[a:b], fps, max_gap_s, hold=hold, court=court, frame0=frame0 + a)
                 for a, b in zip([0] + breaks, breaks + [len(records)])]
        res = []
        for s in range(len(parts[0])):
            step = np.concatenate([np.r_[p[s]["step"], 0.0] for p in parts])[:-1]
            res.append(dict(xy=np.concatenate([p[s]["xy"] for p in parts]), box=np.concatenate([p[s]["box"] for p in parts]),
                            valid=np.concatenate([p[s]["valid"] for p in parts]), step=step,
                            dist=np.concatenate([[0], np.cumsum(step)])))
        return res
    n_frames, n_slots = len(records), len(records[0]) if records else 0
    res = []
    for s in range(n_slots):
        xy = np.full((n_frames, 2), np.nan)
        bx = np.full((n_frames, 4), np.nan)
        for f, rec in enumerate(records):
            if rec[s] is not None:
                bx[f], xy[f] = rec[s][0], rec[s][1]
        seen = np.array([f for f, rec in enumerate(records) if rec[s] is not None and not isinstance(rec[s], Held)], int)
        for a, b in zip(seen[:-1], seen[1:]):
            if 1 < b - a <= max_gap_s * fps:
                bx[a + 1:b] = xy[a + 1:b] = np.nan
        valid = ~np.isnan(xy[:, 0])
        idx = np.where(valid)[0]
        filled = np.zeros(n_frames, bool)
        win = smooth_window(fps)
        bx_win = max(5, win // 2 * 2 - 1)
        xy_s = xy.copy()
        bx_s = bx.copy()
        if len(idx) == 1:
            filled[idx[0]] = True
        elif len(idx) >= 2:
            # Split at gaps > max_gap_s so interpolation and Savitzky-Golay never bridge long absences
            max_gap = max_gap_s * fps
            splits = np.flatnonzero(np.diff(idx) > max_gap) + 1
            runs = np.split(idx, splits)
            for k_run, r_idx in enumerate(runs):
                if len(r_idx) < 2:
                    filled[r_idx[0]] = True
                    continue
                # Only hold at scene boundaries. A large hold must never join
                # two unrelated runs or count the gap as distance travelled.
                s0 = max(0, int(r_idx[0]) - (hold if k_run == 0 else 0))
                e0 = min(n_frames - 1, int(r_idx[-1]) + (hold if k_run == len(runs) - 1 else 0))
                xs = np.arange(s0, e0 + 1)
                for arr in (xy, bx):
                    for c in range(arr.shape[1]):
                        arr[s0:e0 + 1, c] = _interp(xs, r_idx, arr[r_idx, c], smooth=hold > 0)
                filled[s0:e0 + 1] = True
                seg_len = e0 - s0 + 1
                xy_s[s0:e0 + 1] = xy[s0:e0 + 1]
                bx_s[s0:e0 + 1] = bx[s0:e0 + 1]
                if seg_len > win:
                    xy_s[s0:e0 + 1] = _savgol(xy[s0:e0 + 1], win)
                if seg_len > bx_win:
                    bx_s[s0:e0 + 1] = _savgol(bx[s0:e0 + 1], bx_win)
        path = xy_s
        if court is not None and filled.any():
            path = xy_s.copy()
            at = np.flatnonzero(filled)
            for part in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1):
                path[part] = _calm_path(xy_s[part], court, fps, frame0 + int(part[0]))
        step = np.linalg.norm(np.diff(path, axis=0), axis=1)
        step[~(filled[1:] & filled[:-1])] = 0
        step[step < 0.005] = 0             # ignore sub-5mm jitter
        dist = np.concatenate([[0], np.cumsum(step)])
        res.append(dict(xy=xy_s, box=bx_s, valid=filled, dist=dist, step=step))
    return res
