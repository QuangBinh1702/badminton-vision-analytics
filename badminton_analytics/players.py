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

    def __init__(self, reid_path=None, device=None):
        self.net, self.gpu = None, None
        if reid_path and os.path.exists(reid_path):
            try:
                self.net = cv2.dnn.readNetFromONNX(reid_path)
            except cv2.error:
                self.net = None
        if self.net is not None and str(device or "").startswith("cuda"):
            try:
                self._load_gpu(reid_path, device)
            except Exception:              # anything unexpected: OpenCV on the CPU, same numbers
                self.gpu = None

    def _load_gpu(self, path, device):
        import torch
        from .onnx_torch import OnnxTorch
        gpu = OnnxTorch(path, device)
        blob = np.random.default_rng(0).random((2, 3, 256, 128), dtype=np.float32)
        self.net.setInput(blob)
        ref = self.net.forward()
        got = gpu(torch.from_numpy(blob).to(device)).cpu().numpy()
        if got.shape != ref.shape or float(np.abs(got - ref).max()) > 1e-3:
            raise ValueError("GPU re-identification differs from OpenCV")
        self.gpu = gpu

    def _forward_gpu(self, blob):
        import torch
        return self.gpu(torch.from_numpy(blob).to(self.gpu.device)).cpu().numpy()

    def __call__(self, frame, boxes):
        """-> list of unit vectors (None for an empty crop)."""
        hists = [_parts_hist(frame, b) for b in boxes]
        if self.net is None or not len(boxes):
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
            except Exception:                  # e.g. out of GPU memory: OpenCV from now on
                self.gpu = None
        if emb is None:
            self.net.setInput(blob)
            threads = cv2.getNumThreads()      # Ultralytics sets OpenCV to 1 thread: 3x slower here
            cv2.setNumThreads(3)
            try:
                emb = self.net.forward()
            finally:
                cv2.setNumThreads(threads)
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


def detect_people(model, frame, conf=0.25, imgsz=960, device=None):
    """Ultralytics model -> (boxes xyxy (N,4), confidences (N,)) for the person class."""
    kw = {} if device is None else {"device": device}
    r = model.predict(frame, classes=[0], conf=conf, imgsz=imgsz, verbose=False, **kw)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


class SlotTracker:
    # appearance similarity (dot product of Appearance vectors): measured on club doubles footage,
    # the same player is above ~0.65 nineteen times in twenty, a stranger below ~0.68 likewise
    SAME = 0.65          # good enough to learn from / to give a lost name back
    STEP_OUT = 0.68      # a box outside the lines must look at least this much like the slot's player
    STRANGER = 0.5       # below: someone else, even inside the lines
    W_APP = 4.0          # metres of court distance per unit of appearance distance
    SWAP_MARGIN = 0.06   # partners' names swapped back after SWAP_VOTES clear detections in a row
    SWAP_VOTES = 3
    DISTINCT = 0.88      # partners whose learnt looks are more alike than this are not told apart by them
    SETTLED = 20         # clear views of both before their looks are trusted to tell partners apart

    def __init__(self, n_players: int, court, margin_side=0.6, margin_back=2.0, keep_records=True, reacquire_after=15,
                 fps=30.0, max_speed=6.0, enter_side=0.3, enter_back=0.8, appearance=None, reseed_s=4.0):
        assert n_players in (2, 4)
        self.per_side = n_players // 2
        self.court = court
        # a known player is followed up to margin_* outside the lines; someone not followed yet is
        # taken only well inside them (enter_*): a passer-by, a coach or a player of the next court
        # walking by is no new player. Outside the lines a box must also look like the slot's player.
        self.ms, self.mb = margin_side, margin_back
        self.es, self.eb = enter_side, enter_back
        self.appearance = appearance or Appearance()
        self.reseed = max(1, int(round(reseed_s * fps)))   # lost this long: the slot may follow a newcomer
        self.adopt = 40                    # clear looks at a newcomer (~10-20 s) before it is the slot's player
        # slots 0..per_side-1 = near side, per_side.. = far side
        self.n = n_players
        self.init_done = False
        self.reacquire_after = reacquire_after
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
        self.events = deque(maxlen=500)    # (detection number, "swap" / "newcomer" / "returned" / "adopted", slot)
        if getattr(self.appearance, "net", 0) is None:
            # colours only (no re-identification network): same player ~0.9, partner ~0.85,
            # stranger ~0.7 - partners are not told apart reliably, so no swapping back
            self.SAME, self.STEP_OUT, self.STRANGER, self.SWAP_VOTES, self.DISTINCT = 0.85, 0.85, 0.7, 10 ** 9, 0.85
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
        self.miss = [0] * self.n           # frames since the slot was last matched
        self.box = [None] * self.n         # last image box per slot
        self.votes = [0, 0]                # per side: detections in a row saying the partners' names are swapped
        self.vote_from = [0, 0]            # frames since the first of those votes
        self.gap, self._since = 1, 0
        self.init_done = False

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

    def _on_court(self, cxy, entering=False):
        x, y = cxy
        ms, mb = (self.es, self.eb) if entering else (self.ms, self.mb)
        return -ms <= x <= W + ms and -mb <= y <= L + mb

    def _needs_looks(self, cands, cxy, gap):
        """Whether to look at who is who this time (the network costs ~2 ms a person): when it
        matters - a slot empty or lost, someone else near a player, partners close together, a
        name swap being checked - and every 4th detection to keep learning. Otherwise distance
        and motion alone are unambiguous."""
        if self.n_updates % 4 == 0 or any(v > 0 for v in self.votes):
            return True
        if any(p is None for p in self.pos) or any(m > 0 for m in self.miss):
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

    def _distinct(self, s, p):
        """Whether the players of slots s and p can be told apart by their looks at all (a doubles
        pair in the same kit, seen small on a broadcast, cannot: there position and motion decide)."""
        a, b = self.look[s], self.look[p]
        return a is not None and b is not None and len(a) == len(b) and float(a @ b) < self.DISTINCT \
            and min(self.looks[s], self.looks[p]) >= self.SETTLED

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

    def update(self, frame, boxes, confs):
        gap, self.gap = self.gap, 1
        self._since += 1
        self.swaps = []
        self.n_updates += 1
        gate = 3.5 + self.max_speed * (gap - 1) / self.fps
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1) if len(boxes) else np.zeros((0, 2))
        cxy = self.court.to_court(feet) if len(feet) else np.zeros((0, 2))
        keep = [i for i in range(len(boxes)) if self._on_court(cxy[i])]
        side_of = lambda i: 0 if cxy[i][1] > NET_Y else 1
        cands = {side: sorted([i for i in keep if side_of(i) == side], key=lambda i: -confs[i])[: self.per_side + 4]
                 for side in (0, 1)}
        idx = cands[0] + cands[1]
        feats = dict(zip(idx, self.appearance(frame, boxes[idx]))) if idx and self._needs_looks(cands, cxy, gap) else {}
        out = [None] * self.n
        fh, fw = frame.shape[:2]
        # a box cut by the left or right edge of the picture (a spectator next to the camera) shows
        # no feet: where it stands is unknown, so it is never taken as someone entering the court.
        # (The bottom edge is not counted: a broadcast often cuts the near players' feet off.)
        cut = {i for i in idx if boxes[i][0] < 3 or boxes[i][2] > fw - 3}
        for side in (0, 1):  # 0 = near (y > net), 1 = far
            cand = cands[side]
            inside = {i for i in cand if self._on_court(cxy[i], entering=True) and i not in cut}
            slots = list(range(side * self.per_side, (side + 1) * self.per_side))
            if all(self.pos[s] is None for s in slots):
                ins = [i for i in cand if i in inside]
                if len(ins) >= self.per_side:
                    if all(self.look[s] is not None for s in slots) and all(feats.get(i) is not None for i in ins):
                        # after a cut: by looks
                        sims = np.array([[self._sim(s, feats[i], own=True) or 0.0 for i in ins] for s in slots])
                        ra, cb = linear_sum_assignment(-sims)
                        pairs = [(slots[a], ins[b], sims[a, b]) for a, b in zip(ra, cb)]
                    else:
                        # first time: left to right by image x so names map predictably
                        chosen = sorted(ins[: self.per_side], key=lambda i: feet[i][0])
                        pairs = [(s, i, None) for s, i in zip(slots, chosen)]
                    for s, i, sim in pairs:
                        self.pos[s] = cxy[i]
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
            for a, s in enumerate(slots):
                if self.pos[s] is None:
                    cost[a, [b for b, i in enumerate(cand) if i in inside]] = 5.0
                    continue
                pred = self.pos[s] + self.vel[s] * gap
                known = self._known(s)
                for b, i in enumerate(cand):
                    sim = self._sim(s, feats.get(i))
                    if sim is not None and known and sim < self.STRANGER:
                        continue                  # looks like someone else altogether
                    if self._partners_own(s, feats.get(i), sim, 0.08):
                        continue                  # clearly the partner: never under this name
                    if i not in inside and ((sim is not None and sim < self.STEP_OUT) or self.miss[s] > 2 * gap):
                        # outside the lines: only the slot's own player stepping out (seen a moment
                        # ago, same looks), not someone standing there while ours is hidden
                        continue
                    app = 0.0 if sim is None else 1.0 - sim
                    cost[a, b] = np.linalg.norm(cxy[i] - pred) + self.W_APP * app
                    motion[a, b] = _box_motion(self.box[s], boxes[i], gap)
            # Doubles partners wear the same kit and, when one stands behind the other, the hidden
            # one's feet (box bottom) are cut off: its court position jumps a metre or two towards
            # the net, onto its partner, and distance + colour alone swap the two names. Where the
            # box moved in the picture does not suffer from that, so it decides between them.
            ra, cb = linear_sum_assignment(cost + motion)
            used = {}
            for a, b in zip(ra, cb):
                if cost[a, b] > gate + self.W_APP * 0.35:    # > ~3 m jump in one frame (more if frames were skipped)
                    continue
                s, i = slots[a], cand[b]
                used[s] = i
                if self.pos[s] is not None and self.miss[s] <= 2 * gap:
                    self.vel[s] = 0.7 * self.vel[s] + 0.3 * (cxy[i] - self.pos[s]) / gap     # per frame
                else:
                    self.vel[s] = np.zeros(2)
                self.pos[s] = cxy[i]
                out[s] = (boxes[i], cxy[i])
            # A slot that found nobody for a while takes back its own player - the one inside the
            # lines who looks like it, wherever it reappears - and only after a long time without
            # him (pairs change between games) whoever is inside the lines, learning the new looks.
            free = [i for i in cand if i not in used.values() and i in inside]
            lost = [s for s in slots if out[s] is None and self.pos[s] is not None and self.miss[s] >= self.reacquire_after]
            if lost and free:
                c = np.full((len(lost), len(free)), 1e3)
                for a, s in enumerate(lost):
                    for b, i in enumerate(free):
                        sim = self._sim(s, feats.get(i))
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
                    self.pos[s], self.vel[s] = cxy[i], np.zeros(2)
                    used[s] = i
                    out[s] = (boxes[i], cxy[i])
            # a slot following a newcomer: its own player is back (inside, unclaimed, looking like
            # him) -> the name goes back to him
            for s in slots:
                if self.alt[s] is None:
                    continue
                back = [(self._sim(s, feats.get(i), own=True), i) for i in cand
                        if i in inside and i not in used.values()]
                back = [(x, i) for x, i in back if x is not None and x >= self.SAME]
                if back:
                    _, i = max(back)
                    self.alt[s] = None
                    self.pos[s], self.vel[s] = cxy[i], np.zeros(2)
                    used[s] = i
                    out[s] = (boxes[i], cxy[i])
                    self.events.append((self.n_updates, "returned", s))
            if self.per_side == 2 and self._check_swap(side, slots, used, feats, boxes):
                out[slots[0]], out[slots[1]] = out[slots[1]], out[slots[0]]
            # learn from clear views only: inside the lines, nobody overlapping, and alike already
            for s, i in used.items():
                f = feats.get(i)
                sim = self._sim(s, f)
                clear = i in inside and not any(j != i and _overlap(boxes[i], boxes[j]) for j in cand)
                if clear and (sim is None or sim >= self.SAME or not self._known(s)) \
                        and not self._partners_own(s, f, sim, 0.03):
                    self._learn(s, f)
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
            self.records.append(out)
        return out

    def _check_swap(self, side, slots, used, feats, boxes):
        """Both partners seen apart, each looking more like the other's player than like its own,
        several detections in a row: the names were swapped (crossing, one hidden behind the
        other) - swap them back. The frames since the first such detection are relabelled too."""
        a, b = slots
        if a not in used or b not in used or not self._known(a) or not self._known(b) \
                or self.alt[a] is not None or self.alt[b] is not None or not self._distinct(a, b):
            return False
        ia, ib = used[a], used[b]
        if _overlap(boxes[ia], boxes[ib]):
            return False
        s = [self._sim(a, feats.get(ia)), self._sim(b, feats.get(ib)), self._sim(a, feats.get(ib)), self._sim(b, feats.get(ia))]
        if any(x is None for x in s):
            return False
        gain = (s[2] + s[3]) - (s[0] + s[1])
        if gain > self.SWAP_MARGIN:
            if self.votes[side] == 0:
                self.vote_from[side] = self._since
            self.votes[side] += 1
        elif gain < 0:
            self.votes[side] = 0
        if self.votes[side] >= self.SWAP_VOTES:
            self.votes[side] = 0
            back = self._since - self.vote_from[side] + 1
            for arr in (self.pos, self.vel, self.box, self.miss):
                arr[a], arr[b] = arr[b], arr[a]
            used[a], used[b] = used[b], used[a]
            self.swaps.append((a, b, back))
            self.events.append((self.n_updates, "swap", a))
            return True
        return False


def _overlap(p, q, pad=0.1):
    """Two image boxes touching (with a margin of pad x the wider one)."""
    m = pad * max(p[2] - p[0], q[2] - q[0])
    return p[0] - m < q[2] and q[0] - m < p[2] and p[1] < q[3] and q[1] < p[3]


def recourt(record, court):
    """One frame's tracker output with the court positions recomputed for another court."""
    if record is None:
        return None
    return [None if r is None else (r[0], court.to_court([[(r[0][0] + r[0][2]) / 2, r[0][3]]])[0]) for r in record]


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


def finalize_tracks(records, fps, max_gap_s=1.0, breaks=(), hold=0):
    """records -> per slot arrays: court xy (N,2), boxes (N,4), valid mask; smoothed + gap-filled.
    step[i] = metres moved between frame i and i+1, dist = its running sum.
    breaks: indices where a new scene starts (cuts): nothing is interpolated, smoothed or counted
    as movement across them.
    hold: frames before the first / after the last detection of each part that keep that
    detection (detector run every hold + 1 frames: a part's ends fall between two detections)."""
    breaks = sorted(b for b in breaks if 0 < b < len(records))
    if breaks:
        parts = [finalize_tracks(records[a:b], fps, max_gap_s, hold=hold) for a, b in zip([0] + breaks, breaks + [len(records)])]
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
        valid = ~np.isnan(xy[:, 0])
        idx = np.where(valid)[0]
        filled = valid.copy()
        if len(idx) >= 2:
            for arr in (xy, bx):
                for c in range(arr.shape[1]):
                    arr[:, c] = _interp(np.arange(n_frames), idx, arr[idx, c], smooth=hold > 0)
            # only trust interpolation over short gaps
            gaps = np.diff(idx)
            for a, g in zip(idx[:-1], gaps):
                if 1 < g <= max_gap_s * fps:
                    filled[a + 1:a + g] = True
            filled[: idx[0]] = False
            filled[idx[-1] + 1:] = False
            filled[max(0, idx[0] - hold): idx[0]] = True            # ends between two detections
            filled[idx[-1] + 1: idx[-1] + 1 + hold] = True
        win = smooth_window(fps)
        if filled.sum() > win:
            xy_s = _savgol(xy, win)
            bx_s = _savgol(bx, max(5, win // 2 * 2 - 1))
        else:
            xy_s, bx_s = xy, bx
        step = np.linalg.norm(np.diff(xy_s, axis=0), axis=1)
        step[~(filled[1:] & filled[:-1])] = 0
        step[step < 0.005] = 0             # ignore sub-5mm jitter
        dist = np.concatenate([[0], np.cumsum(step)])
        res.append(dict(xy=xy_s, box=bx_s, valid=filled, dist=dist, step=step))
    return res
