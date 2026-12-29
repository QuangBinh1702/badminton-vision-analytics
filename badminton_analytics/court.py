"""Badminton court model, automatic court detection and homography.

Court frame (metres): x across the court 0..6.10 (left->right as seen from the camera),
y along the court 0..13.40 (0 = far baseline, 13.40 = near baseline). Net at y = 6.70.
"""
from __future__ import annotations

import itertools
import json

import cv2
import numpy as np

W, L = 6.10, 13.40
NET_Y = L / 2
SINGLES = 0.46          # singles sideline offset
SHORT = 1.98            # short service line distance from net
LONG_D = 0.76           # doubles long service line from baseline

# floor lines as segments ((x1,y1),(x2,y2)) – the net is NOT a floor line
LINES = [
    ((0, 0), (W, 0)), ((0, L), (W, L)),                                  # baselines
    ((0, LONG_D), (W, LONG_D)), ((0, L - LONG_D), (W, L - LONG_D)),      # doubles long service
    ((0, NET_Y - SHORT), (W, NET_Y - SHORT)), ((0, NET_Y + SHORT), (W, NET_Y + SHORT)),  # short service
    ((0, 0), (0, L)), ((W, 0), (W, L)),                                  # doubles sidelines
    ((SINGLES, 0), (SINGLES, L)), ((W - SINGLES, 0), (W - SINGLES, L)),  # singles sidelines
    ((W / 2, 0), (W / 2, NET_Y - SHORT)), ((W / 2, NET_Y + SHORT), (W / 2, L)),  # centre lines
]
CORNERS = np.float32([[0, 0], [W, 0], [W, L], [0, L]])  # far-left, far-right, near-right, near-left


class Court:
    """The court seen by one camera position. Footage that cuts between camera positions (rallies
    edited together, a broadcast changing angle) has one court per scene: the first Court carries
    the later ones in `scenes`, and `court.at(frame)` is the one to use for a frame."""
    hidden = False          # True: the camera has been turned away from the court (see CameraFollower)
    trusted = True          # False: an automatic fit that may be wrong - ask for the corners
    method = "manual"       # how the court was found: manual / broadcast / any-view
    scenes = ()             # [(first frame, Court)], ascending - only on the court of the first scene

    def __init__(self, img_corners: np.ndarray):
        self.img_corners = np.float32(img_corners)
        self.H = cv2.getPerspectiveTransform(CORNERS, self.img_corners)        # court -> image
        self.Hinv = np.linalg.inv(self.H)                                       # image -> court

    @classmethod
    def from_points(cls, court_pts, img_pts):
        c = cls.__new__(cls)
        c.H, _ = cv2.findHomography(np.float32(court_pts), np.float32(img_pts), 0)
        c.Hinv = np.linalg.inv(c.H)
        c.img_corners = c.to_image(CORNERS)
        return c

    def at(self, frame):
        """The court valid at this frame (this one unless a later scene has its own)."""
        for start, c in reversed(self.scenes):
            if frame >= start:
                return c
        return self

    def add_scene(self, frame, court):
        """From `frame` on the camera shows the court as `court` (scenes are added in order)."""
        self.scenes = [s for s in self.scenes if s[0] < frame] + [(int(frame), court)]

    def fresh(self):
        """A copy without scenes (H as is), for a new run over other footage."""
        c = Court.__new__(Court)
        c.H, c.Hinv, c.img_corners = self.H, self.Hinv, self.img_corners
        return c

    def fit(self, frames_bgr):
        """How well this court agrees with the painted lines in these frames, 0..1."""
        bg = frames_bgr[0] if len(frames_bgr) == 1 else np.median(np.stack(frames_bgr), axis=0).astype(np.uint8)
        return max(float(_score(self, cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0, mask.shape))
                   for mask in (line_mask(bg), line_mask(bg, colored=True)))     # white or yellow lines, as detect_court

    def to_court(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)

    def to_image(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def draw(self, img, color=(0, 255, 255), thickness=2):
        for a, b in LINES:
            p = self.to_image([a, b]).astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), color, thickness, cv2.LINE_AA)
        return img

    @classmethod
    def detect(cls, frames_bgr, detector=None):
        """Auto-detect from a few frames of a static camera at any angle (see court_auto.find_court).
        Returns (Court, score 0..1); raises RuntimeError when no court is found."""
        from .court_auto import find_court
        court, score, info = find_court(frames_bgr, detector=detector)
        if court is None:
            raise RuntimeError("court not found - pass corners manually (--court)")
        court.trusted = bool(info.get("trusted"))
        court.method = info.get("method")
        return court, float(score)

    @property
    def corners(self):
        """Image corners [[x, y] * 4]: far-left, far-right, near-right, near-left."""
        return [[float(v) for v in p] for p in self.img_corners]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"corners_far_left_far_right_near_right_near_left": self.img_corners.tolist()}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(np.float32(list(d.values())[0]))

    @classmethod
    def coerce(cls, value):
        """Accept a Court, a JSON path, "x,y,x,y,x,y,x,y" or a 4x2 list of image corners."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, str):
            if value.endswith(".json"):
                return cls.load(value)
            value = [float(v) for v in value.split(",")]
        pts = np.float32(value).reshape(-1, 2)
        if pts.shape != (4, 2):
            raise ValueError("court needs 4 corners: far-left, far-right, near-right, near-left")
        return cls(pts)


# ----------------------------------------------------------------------------------------------
# automatic detection (camera behind one baseline, roughly centred — the usual broadcast/tripod view)
# ----------------------------------------------------------------------------------------------
def line_mask(img_bgr: np.ndarray, colored=False) -> np.ndarray:
    """Thin bright lines: white ones, and with colored=True yellow ones too (club halls)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(img_bgr.shape[1] / 120)) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    paint = (sat < 90) & (val > 140)
    m = (tophat > 35) & paint
    if colored:
        # Thin yellow paint blends into the green floor at a distance. Accept a
        # wider hue range and faint, washed-out ridges in the fallback search.
        m |= (tophat > 35) & (hue >= 18) & (hue <= 45) & (sat >= 90) & (val > 120)
        m |= (tophat > 18) & (sat < 110) & (val > 155)
    return (m * 255).astype(np.uint8)


def _segments(mask):
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=40, minLineLength=w // 25, maxLineGap=w // 60)
    return [] if segs is None else np.asarray(segs).reshape(-1, 4).astype(np.float64)


def _merge(segs, horizontal: bool, h, w):
    """Group collinear segments into infinite lines; return list of (line as 2 points, total length)."""
    items = []
    for x1, y1, x2, y2 in segs:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        # From a low, off-centre camera a sideline can be almost horizontal.
        # Let the full court model disambiguate segments tilted by 12-20 degrees.
        tilt = min(ang, 180 - ang)
        if (horizontal and tilt >= 20) or (not horizontal and tilt < 12):
            continue
        ln = np.hypot(x2 - x1, y2 - y1)
        if horizontal:  # param: y at x=w/2 and slope
            s = (y2 - y1) / (x2 - x1 + 1e-9)
            key = (y1 + s * (w / 2 - x1), s)
        else:          # param: x at y=h/2 and inverse slope
            s = (x2 - x1) / (y2 - y1 + 1e-9)
            key = (x1 + s * (h / 2 - y1), s)
        items.append((key, ln))
    items.sort(key=lambda t: t[0][0])
    groups = []
    for (pos, s), ln in items:
        if groups and abs(pos - groups[-1]["pos"]) < (h if horizontal else w) * 0.012 \
                and abs(s - groups[-1]["s"]) < 0.08:
            g = groups[-1]
            tot = g["len"] + ln
            g["pos"] = (g["pos"] * g["len"] + pos * ln) / tot
            g["s"] = (g["s"] * g["len"] + s * ln) / tot
            g["len"] = tot
        else:
            groups.append({"pos": pos, "s": s, "len": ln})
    out = []
    for g in groups:
        if horizontal:
            p1, p2 = (0, g["pos"] - g["s"] * w / 2), (w, g["pos"] + g["s"] * w / 2)
        else:
            p1, p2 = (g["pos"] - g["s"] * h / 2, 0), (g["pos"] + g["s"] * h / 2, h)
        out.append((np.float64([p1, p2]), g["len"]))
    return out


def _intersect(l1, l2):
    (x1, y1), (x2, y2) = l1
    (x3, y3), (x4, y4) = l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return None
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return np.array([(a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d])


_T = np.linspace(0, 1, 40)[:, None]
_MODEL_PTS = np.concatenate([np.float64(a) * (1 - _T) + np.float64(b) * _T for a, b in LINES])    # 40 points per line


def _score(court: Court, dist_ok: np.ndarray, shape):
    """Fraction of sampled points on projected model lines that land on detected line pixels."""
    h, w = shape
    pts = court.to_image(_MODEL_PTS)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    p = pts[inside].astype(int)
    return dist_ok[p[:, 1], p[:, 0]].sum() / len(pts)


def _refine(court: Court, mask, iters=2, max_pts=None):
    """Fit each model line to nearby mask pixels, then re-estimate H from all line intersections."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    pix = np.stack([xs, ys], 1).astype(np.float64)
    for _ in range(iters):
        fitted = {}
        for i, (a, b) in enumerate(LINES):
            p = court.to_image([a, b])
            d = p[1] - p[0]
            n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            dist = np.abs((pix - p[0]) @ n)
            t = ((pix - p[0]) @ d) / (d @ d + 1e-9)
            sel = pix[(dist < max(4, w / 250)) & (t > -0.02) & (t < 1.02)]
            if len(sel) > 40:
                if max_pts and len(sel) > max_pts:
                    sel = sel[::len(sel) // max_pts]
                vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                fitted[i] = np.float64([[x0, y0], [x0 + vx, y0 + vy]])
        src, dst = [], []
        for i, j in itertools.combinations(fitted, 2):
            (a1, b1), (a2, b2) = LINES[i], LINES[j]
            mp = _intersect(np.float64([a1, b1]), np.float64([a2, b2]))
            if mp is None or not (-0.01 <= mp[0] <= W + 0.01 and -0.01 <= mp[1] <= L + 0.01):
                continue
            ip = _intersect(fitted[i], fitted[j])
            if ip is None or not (0 <= ip[0] < w and 0 <= ip[1] < h):
                continue
            src.append(mp)
            dst.append(ip)
        if len(src) >= 6:
            H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 4.0)
            if H is not None:
                c = Court.__new__(Court)
                c.H, c.Hinv = H, np.linalg.inv(H)
                c.img_corners = c.to_image(CORNERS).astype(np.float32)
                court = c
    return court


# Which painted lines a pair of detected lines may be. The usual view shows both baselines and the
# doubles sidelines; a low camera in a hall full of courts may show its far half only faintly and the
# next court's lines beside it, so other pairs are tried too (near short service line, singles lines).
_PAIRS_Y = ((0, L), (0, L - LONG_D), (LONG_D, L), (NET_Y + SHORT, L), (NET_Y + SHORT, L - LONG_D), (NET_Y - SHORT, L))
_PAIRS_X = ((0, W), (SINGLES, W - SINGLES), (0, W - SINGLES), (SINGLES, W))
GOOD_FIT = 0.9          # below this the wider search (coloured lines, more line pairs) is tried as well


def _plausible(court, h, w):
    """Could a camera behind the baseline see a court like this? A collapsed one can lie on line pixels
    all over (all its lines on one poster edge) and score well."""
    q = np.float32(court.to_image(CORNERS))
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    far, near = q[1, 0] - q[0, 0], q[2, 0] - q[3, 0]
    return bool(far > 0.06 * w and near > far and min(q[3, 1] - q[0, 1], q[2, 1] - q[1, 1]) > 0.1 * h)


def _search(mask, h, w, wide, fast):
    dist_ok = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    segs = _segments(mask)
    hor = sorted(_merge(segs, True, h, w), key=lambda t: -t[1])[:12]
    ver = sorted(_merge(segs, False, h, w), key=lambda t: -t[1])[:10]
    pairs_y, pairs_x = (_PAIRS_Y, _PAIRS_X) if wide else (((0, L),), ((0, W),))
    cands = []
    for (ha, _), (hb, _) in itertools.combinations(hor, 2):
        top, bot = (ha, hb) if ha[:, 1].mean() < hb[:, 1].mean() else (hb, ha)
        ys = pairs_y
        if bot[:, 1].mean() - top[:, 1].mean() < h * 0.15:
            # two lines close together: only the near baseline and the doubles long service line
            # (often the clearest pair when the far half is faint); the refinement then fits the rest
            if not wide or bot[:, 1].mean() - top[:, 1].mean() < h * 0.03:
                continue
            ys = ((L - LONG_D, L),)
        for (va, _), (vb, _) in itertools.combinations(ver, 2):
            left, right = (va, vb) if va[:, 0].mean() < vb[:, 0].mean() else (vb, va)
            pts = [_intersect(top, left), _intersect(top, right), _intersect(bot, right), _intersect(bot, left)]
            if any(p is None for p in pts):
                continue
            q = np.float32(pts)
            if not cv2.isContourConvex(q.reshape(-1, 1, 2)) or q[1, 0] - q[0, 0] < w * 0.1:
                continue
            if q[2, 0] - q[3, 0] < q[1, 0] - q[0, 0]:   # near edge must look wider than far edge
                continue
            for (y0, y1), (x0, x1) in itertools.product(ys, pairs_x):
                c = Court.from_points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], q)
                if not _plausible(c, h, w):
                    continue
                cands.append((_score(c, dist_ok, (h, w)), c))
    if not cands:
        return None, -1.0
    cands.sort(key=lambda t: -t[0])
    best, best_s = None, -1.0
    for s0, c in cands[:3 if fast else 8]:        # refine the few best hypotheses, keep the winner
        r = _refine(c, mask, max_pts=500 if fast else None)
        s1 = _score(r, dist_ok, (h, w))
        if s1 < s0 or not _plausible(r, h, w):
            r, s1 = c, s0
        if s1 > best_s:
            best, best_s = r, s1
    return best, best_s


def detect_court(frames_bgr, verbose=False, fast=False):
    """frames_bgr: a few frames sampled from a static-camera video. Returns (Court, score, the
    frames' median, its line mask).
    fast: about three times quicker (fewer hypotheses refined, line fits on a sample of the
    pixels) for use while a stream is running; the corners agree with the full search to a
    fraction of a pixel when both find the court.
    White lines, both baselines and sidelines first; if that fits poorly (yellow lines, a far half
    hardly visible) coloured lines and other line pairs are tried, and the better fit is kept."""
    bg = np.median(np.stack(frames_bgr), axis=0).astype(np.uint8)   # removes players & shuttle
    h, w = bg.shape[:2]
    mask = line_mask(bg)
    best, best_s = _search(mask, h, w, False, fast)
    if verbose:
        print(f"[court] white lines: {best_s:.3f}")
    if best_s < GOOD_FIT:
        mask2 = line_mask(bg, colored=True)
        other, other_s = _search(mask2, h, w, True, fast)
        if verbose:
            print(f"[court] coloured lines, more line pairs: {other_s:.3f}")
        if other_s > best_s:
            best, best_s, mask = other, other_s, mask2
    if best is None:
        raise RuntimeError("court not found - pass corners manually (--court)")
    return best, best_s, bg, mask


class CameraFollower:
    """Keeps the court on its lines when the camera is nudged, turned or zoomed without a cut (a
    phone on a tripod, a hand-held camera). Each check matches picture features with the last view
    whose court was known, moves the court along and settles it on the painted lines.

    check(frame, court) -> "same", "lost" (turned away: the court is not in the picture where it
    was, nor found elsewhere) or the moved Court."""
    WIDTH = 960

    def __init__(self):
        self._orb = cv2.ORB_create(1200, fastThreshold=12)
        self._match = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.reset()

    def reset(self):
        """The court was set by someone else: the next check's picture becomes the known view."""
        self._ref, self._base, self._misses = None, None, 0

    def _features(self, frame):
        k = self.WIDTH / frame.shape[1]
        grey = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        kp, desc = self._orb.detectAndCompute(grey, None)
        return np.float32([p.pt for p in kp]).reshape(-1, 2) / k, desc

    @staticmethod
    def _lines(frame):
        return cv2.dilate(line_mask(frame, colored=True), np.ones((5, 5), np.uint8)) > 0

    def check(self, frame, court):
        pts, desc = self._features(frame)
        shape = frame.shape[:2]
        if self._ref is None:
            if desc is not None and len(pts) >= 50:
                self._ref, self._base = (pts, desc, court), _score(court, self._lines(frame), shape)
            return "same"
        rpts, rdesc, rcourt = self._ref
        M, n_in = None, 0
        if desc is not None and len(pts) >= 30:
            found = self._match.match(rdesc, desc)
            if len(found) >= 30:
                a, b = rpts[[m.queryIdx for m in found]], pts[[m.trainIdx for m in found]]
                M, ok = cv2.findHomography(a, b, cv2.RANSAC, 3.0 * shape[1] / self.WIDTH)
                n_in = 0 if M is None else int(ok.sum())
        moved = None
        if n_in >= 40:
            moved = Court.__new__(Court)
            moved.H = M @ rcourt.H
            if abs(np.linalg.det(moved.H)) < 1e-12:
                moved = None
        if moved is not None:
            moved.Hinv = np.linalg.inv(moved.H)
            moved.img_corners = moved.to_image(CORNERS).astype(np.float32)
            old, new = court.to_image(_MODEL_PTS), moved.to_image(_MODEL_PTS)
            seen = ((old >= 0) & (old < (shape[1], shape[0]))).all(1)
            if not court.hidden and seen.any() and np.median(np.linalg.norm(new - old, axis=1)[seen]) < 1.5 * shape[1] / self.WIDTH:
                self._misses = 0
                return "same"
        # the picture has changed: judge by the painted lines
        lines = self._lines(frame)
        have = -1.0 if court.hidden else _score(court, lines, shape)
        if self._base < 0.3:                        # lines hardly visible to begin with: features must do
            if moved is not None and n_in >= 120:
                self._ref = (pts, desc, moved)
                return moved
            return "same"
        if moved is not None:
            mask = line_mask(frame, colored=True)
            cand = [(_score(c, lines, shape), k, c) for k, c in enumerate((moved, _refine(moved, mask, max_pts=500)))]
            fit, _, best = max(cand, key=lambda t: t[:2])
            if fit >= 0.7 * self._base and fit > have + 0.02 and _plausible(best, *shape):
                self._ref, self._misses = (pts, desc, best), 0
                return best
        if court.hidden or have >= 0.45 * self._base:
            self._misses = 0
            return "same"
        self._misses += 1                           # one bad picture may be someone walking past the lens
        return "lost" if self._misses >= 3 else "same"


SCENE_SPANS = (6, 30, 60, 150)     # frames into a new scene after which its court is looked for (again)


def scene_frames(span, count=5):
    """Offsets into a scene (first frame = 0) of the frames used for the attempt at `span`."""
    return sorted({1 + int(round(i * (span - 1) / (count - 1))) for i in range(count)})


def scene_court(current, frames_bgr, base_fit=None, min_fit=0.9, fast=False):
    """After a cut: does `current` still describe the court in these frames of the new scene?
    -> (None, fit of current) if it does, (new Court, its fit) if the camera shows the court
    elsewhere and it was found, (None, None) if the picture fits neither (a close-up, or lines
    hidden by players: keep `current` and try again with later frames).
    base_fit: how well `current` fitted its own scene - a hand-calibrated court on faint lines
    never reaches min_fit, and must not be given up for that reason alone."""
    have = current.fit(frames_bgr)
    if have >= min(min_fit, 0.85 * base_fit if base_fit else min_fit):
        return None, have
    try:
        found, fit, _, _ = detect_court(frames_bgr, fast=fast)
    except RuntimeError:
        return None, None
    # lines that never fit perfectly (faint, partly hidden) need not do so in the new scene either
    need = min(min_fit, max(0.8, base_fit - 0.05)) if base_fit else min_fit
    if fit >= need and fit > have + 0.05:
        return found, float(fit)
    return None, None
