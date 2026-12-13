"""Challenge: where did the shuttle land, was it in or out, and a picture + slow-motion clip to show it.

Landing : after a hit, the first frame where a fast-moving shuttle stops abruptly (two frames later
          it has covered less than a third of what it did before - one-frame stalls are common in
          footage with repeated frames), or bounces where no player can reach it, and then for
          two seconds stays slow and close by, never rising far and never sinking below the contact
          point unless a player is there to move it. That is the touchdown itself, even if a
          player drags the shuttle away with the racket. A shuttle at the top of a high lift seen
          along the camera axis can hang almost still for a full second, but then it falls on; this
          is why the wait is two seconds. The call is therefore reported 2 s after the touchdown
          (sooner when a scene cut or the end of the stream comes first; such a shortened wait must
          still show the shuttle down for 0.2 s). Hits "detected" while the shuttle lies on the
          floor are withdrawn.
          A shuttle that hits the floor at speed often does not stay put: it skids or tumbles on,
          sometimes metres, and out of the court. The landing is the FIRST contact, so a third
          sign counts too (`kind: "skid"`): out of every player's reach the shuttle loses more
          than half its speed within a frame and from then on only slows down - never speeding
          up again, never rising, and no hit following. The shuttle is then on the court plane, so the floor homography gives its court
          position directly.
          Fallback when the track ends and stays lost (0.8 s, or until a cut / the end) without
          any of that: a bounce seen on the way down is the landing (`kind: "bounce"`); failing
          that the last seen point, flagged `estimated` (`kind: "lost"`: it may have been hidden
          before touching down, or the rally may have been cut short in mid-flight). Only this
          last kind, and calls closer to the line than their uncertainty, carry a question mark.
          A touchdown inside a player's silhouette is flagged `on_player` (it may be a catch).
          After a landing the next hit starts a new rally.
Phantom : a "hit" followed within 0.5 s by a touchdown on the hitter's own side was the shuttle
          passing that player on its way to the floor, not a hit: it is withdrawn and the landing
          is judged for the previous hitter. So is a "hit" that is merely the shuttle starting to
          drop: it hung almost still (top of its flight, or on the net tape) and then fell straight
          down to where it landed - gravity, not a racket.
Call    : the landing point against the boundary of the half opposite the hitter (singles or
          doubles side lines, lines count as in). `margin_m` is the distance to the nearest boundary
          line (+ inside, - outside). |margin| < `uncertainty_m` -> `confident` is False ("too
          close to call"). Service-court rules are not applied.
Accuracy: TrackNet works on a 512x288 image, so its position is only good to one of its pixels
          (2.5 px of a 720p frame, 3.75 px at 1080p). Whenever the frames are at hand (evidence is
          being made), the touchdown is re-measured on the full-resolution frame (`refined`): the
          shuttle is separated from the floor by background subtraction and its lower edge - the
          part on the floor, and the end of the motion-blur streak - is located to a fraction of a
          pixel. Then the distance is measured IN THE IMAGE to the painted line itself
          (`method: "line"`): the line's centre is fitted to sub-pixel precision from dozens of
          cross-sections of the empty-floor image next to the landing spot, so the court
          calibration (and lens distortion) no longer enters - only the local scale does, and
          only as a factor on a small distance. `margin_px` / `uncertainty_px` are that
          measurement in source pixels.
          `uncertainty_m`: method "line" -> pixel error (0.5 px for the shuttle edge, plus the
          line fit's own error) across the line, combined with 1.3 cm for the cork radius (which
          part of the shuttle base touched cannot be resolved). When the shuttle's image touches
          the line's image (`on_line`), white lies on white and the edge cannot be separated:
          the pixel error is then taken as 1.5 px. Otherwise 1 TrackNet pixel
          (coarse) or 1.5 source px (refined, model line) plus 2 cm for court calibration.

This is a single-camera estimate, not a multi-camera line-calling system: far-baseline calls are
typically only good to +-20-30 cm at 1080p.
"""
from __future__ import annotations

import os
import threading
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .court import LINES, NET_Y, SINGLES, L, W
from .events import SPEED_KEYS, reach_dist, set_flight
from .render import _font
from .shuttle import NET_W

LINE_HALF = 0.02        # lines are 40 mm wide and belong to the court
BASE_ERR = 0.02         # court calibration + cork size, metres
REFINED_PX = 1.5        # full-resolution edge localisation + calibration, source pixels
EDGE_PX = 0.5           # shuttle lower-edge localisation alone, source pixels
ON_LINE_PX = 1.5        # ...when the white shuttle overlaps the white line in the image
SKIRT_R = 0.03          # half the width of the shuttle's feather skirt, metres
CORK_R = 0.013          # radius of the shuttle base, metres
LINE_W = 0.04           # painted line width, metres
REST_S = 2.0            # shuttle must stay slow and near this long to count as landed
LOST_S = 0.8            # track gone this long after a falling shuttle -> estimated landing
GREEN, RED, AMBER = (60, 200, 110), (60, 60, 235), (40, 180, 255)       # BGR


def judge(court_xy, hitter_side, n_players):
    """hitter_side: 0 = near half (y > net), 1 = far half. -> call, margin_m, line."""
    x, y = court_xy
    x0, x1 = (SINGLES, W - SINGLES) if n_players == 2 else (0.0, W)
    y0, y1 = (0.0, NET_Y) if hitter_side == 0 else (NET_Y, L)       # the opponent's half
    edges = {"sideline": min(x - x0, x1 - x), "baseline": (y - y0) if hitter_side == 0 else (y1 - y),
             "net": (y1 - y) if hitter_side == 0 else (y - y0)}
    line = min(edges, key=edges.get)
    margin = edges[line] + LINE_HALF
    return dict(call="in" if margin >= 0 else "out", margin_m=round(float(margin), 3), line=line)


def floor_uncertainty(court, xy, px, line):
    """Metres the landing point moves across `line` when the image point is off by `px` pixels."""
    pts = court.to_court([xy, [xy[0] + px, xy[1]], [xy[0] - px, xy[1]], [xy[0], xy[1] + px], [xy[0], xy[1] - px]])
    across = np.abs(pts[1:] - pts[0])[:, 0 if line == "sideline" else 1].max()
    return float(np.hypot(across, BASE_ERR))


def call_for(court, xy, hitter_side, n_players, px):
    """Everything that follows from the image point: court position, call, margin, uncertainty."""
    cxy = court.to_court([xy])[0]
    j = judge(cxy, hitter_side, n_players)
    unc = floor_uncertainty(court, xy, px, j["line"])
    return dict(court_xy=[round(float(v), 3) for v in cxy], shuttle_xy=[round(float(v), 2) for v in xy],
                uncertainty_m=round(unc, 3), confident=bool(abs(j["margin_m"]) >= unc), **j)


def refine_touchdown(frames, index, xy, with_followers=False):
    """Re-measure the touchdown on full-resolution frames. frames: consecutive BGR frames, `index`
    the touchdown frame, xy the coarse point. -> (x, y) of the shuttle's lower edge (sub-pixel),
    or None when the shuttle cannot be isolated (then keep the coarse point).
    The contact is what the touchdown frame shows: afterwards the shuttle may bounce, or slide on
    and come to rest somewhere else (a clear landing long typically touches down and then skids
    half a metre further out). The floor image it is compared with is the median of the 1.5 s
    before, so that a leg passing through does not leave a false bright patch behind.
    with_followers: -> (point, [the same measurement on the touchdown frame and the next two]);
    how far those disagree shows how well the moment and place of contact are really known."""
    h, w = frames[0].shape[:2]
    half = int(max(24, 0.035 * w))
    x0, y0 = int(np.clip(xy[0] - half, 0, w - 2 * half)), int(np.clip(xy[1] - half, 0, h - 2 * half))
    crop = lambda f: f[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.float32)
    before = [crop(f) for f in frames[max(0, index - 45):max(0, index - 3)]]
    if len(before) < 3:
        return (None, []) if with_followers else None
    bg = np.median(np.stack(before), axis=0)                 # the floor without the shuttle (or a passing leg)
    reach = max(10.0, 3.0 * w / NET_W)                       # how far the coarse point may be off
    yy, xx = np.mgrid[0:2 * half, 0:2 * half]
    near = np.hypot(xx - (xy[0] - x0), yy - (xy[1] - y0)) <= reach

    target = np.array([xy[0] - x0, xy[1] - y0])

    def locate(frame):
        # the shuttle is brighter than the floor; its shadow and a passing leg are darker and are ignored
        d = cv2.GaussianBlur(np.clip(crop(frame) - bg, 0, None).max(axis=2), (0, 0), 0.8)
        peak = float((d * near).max())
        if peak < 25:
            return None
        # several bright things may have appeared (floor print uncovered by a moving leg, a racket):
        # take the one whose centre is nearest to where the tracker saw the shuttle
        n, labels = cv2.connectedComponents((d >= max(25.0, 0.35 * peak)).astype(np.uint8))
        best = None
        for lab in np.unique(labels[near & (labels > 0)]):
            ys, xs = np.nonzero(labels == lab)
            wgt = d[ys, xs]
            dist = np.hypot((xs * wgt).sum() / wgt.sum() - target[0], (ys * wgt).sum() / wgt.sum() - target[1])
            if best is None or dist < best[0]:
                best = (dist, lab)
        if best is None:
            return None
        own = np.where(labels == best[1], d, 0)
        py, px = np.unravel_index(np.argmax(own), d.shape)
        thr = 0.5 * float(own.max())
        n, labels = cv2.connectedComponents((d >= thr).astype(np.uint8))
        ys, xs = np.nonzero(labels == labels[py, px])
        if np.ptp(xs) > max(10, 0.014 * w) or np.ptp(ys) > max(16, 0.025 * w) or ys.max() >= 2 * half - 1:
            return None                                      # merged with a shoe or racket
        lo, hi = np.percentile(xs, [20, 80])
        bottoms = []
        for cx in range(int(np.ceil(lo)), int(np.floor(hi)) + 1):
            yb = ys[xs == cx].max()
            v1, v2 = d[yb, cx], d[yb + 1, cx]                # v1 >= thr > v2: where does it cross?
            bottoms.append(yb + (v1 - thr) / max(v1 - v2, 1e-6))
        if not bottoms:
            return None
        yb = float(np.median(bottoms))
        rows = ys >= yb - 3
        xc = float(np.average(xs[rows], weights=d[ys[rows], xs[rows]]))
        return np.array([x0 + xc, y0 + yb]), float(own.max())

    found = [locate(f) for f in frames[index:index + 3]]
    if found[0] is None:
        return (None, []) if with_followers else None
    first = found[0][0]
    later = [r[0] for r in found[1:] if r is not None]
    same = [p for p in later if np.linalg.norm(p - first) <= 1.5]
    point = np.mean([first] + same, axis=0)                 # later frames count only if it has not moved
    return (point, [first] + later) if with_followers else point


def _line_geometry(court, xy, line, hitter_side, n_players):
    """The deciding model line near image point xy -> (foot point on it, unit direction along it,
    unit normal pointing into the court, metres per pixel across it, usable length in px towards
    -direction and +direction before the line ends at a corner)."""
    cx, cy = court.to_court([xy])[0]
    if line == "sideline":
        x0, x1 = (SINGLES, W - SINGLES) if n_players == 2 else (0.0, W)
        xl = x0 if cx - x0 < x1 - cx else x1
        foot_c, along, inward = np.array([xl, cy]), np.array([0.0, 1.0]), np.array([1.0 if xl == x0 else -1.0, 0.0])
        room = (cy, L - cy)                                   # metres to the corner each way
    elif line == "baseline":
        yl = 0.0 if hitter_side == 0 else L
        foot_c, along, inward = np.array([cx, yl]), np.array([1.0, 0.0]), np.array([0.0, 1.0 if yl == 0 else -1.0])
        room = (cx, W - cx)
    else:
        return None
    foot = court.to_image([foot_c])[0]
    d = court.to_image([foot_c + 0.5 * along])[0] - court.to_image([foot_c - 0.5 * along])[0]
    px_per_m_along = np.linalg.norm(d)
    d /= px_per_m_along
    n = np.array([-d[1], d[0]])
    if (court.to_image([foot_c + 0.2 * inward])[0] - foot) @ n < 0:
        n = -n
    m_per_px = abs((court.to_court([foot + n])[0] - foot_c) @ inward)
    return foot, d, n, float(m_per_px), tuple(float(max(r, 0.0) * px_per_m_along) for r in room)


def measure_to_line(frames, index, xy, court, line, hitter_side, n_players):
    """Distance from image point xy (the shuttle's lower edge) to the painted line, in the image.
    -> dict(margin_m, margin_px, uncertainty_px, line_fit_px, line_width_px, m_per_px) or None
    when the line cannot be seen clearly next to the landing spot. margin is to the line's outer
    edge, + inside the court."""
    geo = _line_geometry(court, xy, line, hitter_side, n_players)
    before = frames[max(0, index - 14):max(0, index - 3)]
    if geo is None or len(before) < 3:
        return None
    foot, d, n, m_per_px, room = geo
    h, w = frames[0].shape[:2]
    w_px = LINE_W / m_per_px                                  # expected line width in pixels
    reach = 0.045 * w                                         # along the line, each way...
    lo, hi = -min(reach, room[0] - 1.5 * w_px - 2), min(reach, room[1] - 1.5 * w_px - 2)   # ...but clear of the corners
    T = max(6.0, 2.5 * w_px)
    if abs((np.asarray(xy) - foot) @ n) > 0.12 * w or hi - lo < 24:
        return None                                           # far from the line: nothing to gain
    half = int(reach + T + 4)
    x0, y0 = int(np.clip(foot[0] - half, 0, max(0, w - 2 * half))), int(np.clip(foot[1] - half, 0, max(0, h - 2 * half)))
    roi = np.stack([f[y0:y0 + 2 * half, x0:x0 + 2 * half] for f in before]).astype(np.float32)
    bg = cv2.cvtColor(np.median(roi, axis=0), cv2.COLOR_BGR2GRAY)   # floor and lines, no shuttle, little noise

    ss = np.arange(lo, hi + 0.01, 2.0)
    ts = np.arange(-T, T + 0.01, 0.25)
    px = foot[0] + ss[:, None] * d[0] + ts[None, :] * n[0] - x0
    py = foot[1] + ss[:, None] * d[1] + ts[None, :] * n[1] - y0
    prof = cv2.remap(bg, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderValue=-1)
    centres, widths, keep = [], [], []
    for k, g in enumerate(prof):
        if g.min() < 0:
            continue                                          # ran out of the image
        floor, peak = np.median(np.sort(g)[:int(0.4 * len(g))]), g.max()
        tp = ts[np.argmax(g)]
        if peak - floor < 25 or abs(tp) > w_px + 2.5:
            continue                                          # no clear line here, or a different one
        wgt = np.clip(g - floor - 0.25 * (peak - floor), 0, None) * (np.abs(ts - tp) <= w_px / 2 + 2)
        above = ts[(g >= floor + 0.5 * (peak - floor)) & (np.abs(ts - tp) <= w_px / 2 + 2)]
        centres.append(float((wgt * ts).sum() / wgt.sum()))
        widths.append(float(above.max() - above.min() + 0.25))
        keep.append(ss[k])
    if len(keep) < 8:
        return None
    S_, C_, Wd = np.array(keep), np.array(centres), np.array(widths)
    ok = Wd <= 1.8 * np.median(Wd) + 0.5                      # crossings with other lines are wider
    for _ in range(3):
        if ok.sum() < 8:
            return None
        coef = np.polyfit(S_[ok], C_[ok], 1)
        res = C_ - np.polyval(coef, S_)
        sd = max(res[ok].std(), 0.05)
        ok = ok & (np.abs(res) <= 2.5 * sd)
    if ok.sum() < 8:
        return None
    rel = np.asarray(xy, np.float64) - foot
    s_p, t_p = rel @ d, rel @ n
    fit_err = float(sd * np.sqrt(1.0 / ok.sum() + (s_p - S_[ok].mean()) ** 2 / max(((S_[ok] - S_[ok].mean()) ** 2).sum(), 1e-6)))
    margin_px = t_p - np.polyval(coef, s_p) + w_px / 2        # to the outer edge: half a line beyond its centre
    skirt = SKIRT_R / m_per_px + 1.0
    on_line = bool(-skirt <= margin_px <= w_px + skirt)       # the shuttle's image touches the line's image
    return dict(margin_m=float(margin_px * m_per_px), margin_px=float(margin_px), on_line=on_line, normal=n,
                uncertainty_px=float(np.hypot(ON_LINE_PX if on_line else EDGE_PX, fit_err)), line_fit_px=fit_err,
                line_width_px=float(np.median(Wd[ok])), m_per_px=m_per_px)


def apply_refinement(landing, xy, court, n_players, measured=None, followers=(), extra_px=0.0):
    """Replace the landing's coarse point by the refined one and redo the call (in place).
    measured: result of measure_to_line for this point, when available. followers: the refined
    point on the touchdown frame and the next two (refine_touchdown(with_followers=True)); their
    disagreement across the deciding line (`spread_px`) widens the uncertainty by half its range.
    extra_px: further pixel uncertainty of the point itself (a contact placed between two frames)."""
    side = 0 if landing["slot"] < n_players // 2 else 1
    landing["coarse_shuttle_xy"] = landing["shuttle_xy"]
    pts = [np.asarray(p, np.float64) - np.asarray(xy, np.float64) for p in followers]
    spread = float(np.ptp([0.0] + [float(np.linalg.norm(p)) for p in pts])) if pts else 0.0
    landing.update(call_for(court, xy, side, n_players, float(np.hypot(np.hypot(REFINED_PX, spread / 2), extra_px))), refined=True,
                   method="model", spread_px=round(spread, 2))
    if measured is not None:
        spread = float(np.ptp([0.0] + [float(p @ measured["normal"]) for p in pts])) if pts else 0.0
        upx = float(np.hypot(np.hypot(measured["uncertainty_px"], spread / 2), extra_px))
        unc = float(np.hypot(upx * measured["m_per_px"], CORK_R))
        landing.update(method="line", margin_m=round(measured["margin_m"], 3), margin_px=round(measured["margin_px"], 2),
                       uncertainty_px=round(upx, 2), uncertainty_m=round(unc, 3), spread_px=round(spread, 2),
                       line_width_px=round(measured["line_width_px"], 2), on_line=measured["on_line"],
                       call="in" if measured["margin_m"] >= 0 else "out", confident=bool(abs(measured["margin_m"]) >= unc))
    if landing.get("on_player"):
        landing["confident"] = False
    return landing


class LandingDetector:
    """Finds landings in a shuttle track, one per hit at most. Works on whole clips and on a sliding
    window (repeated scans as frames become final; `base` = absolute frame of index 0)."""

    def __init__(self, court, n_players, names, fps, frame_wh):
        self.court, self.n_players, self.names, self.fps, self.wh = court, n_players, names, fps, frame_wh
        self.w = max(4, int(round(REST_S * fps)))
        self.r = 0.005 * frame_wh[1]                   # ~5 px at 1080p: TrackNet jitter on a still object
        self.lost = int(round(LOST_S * fps))
        self.min_rest = max(4, int(round(0.2 * fps)))  # a rest cut short (cut, end, pick-up) must last this long
        self.settle = int(round(0.4 * fps))            # bounce and skid are over by then
        self.min_flight = max(3, int(0.15 * fps))
        self.phantom = int(round(0.5 * fps))
        self.landings = []
        self._judged = set()                           # hit ids that already have a landing
        self._next = 0                                 # first frame not yet examined for a touchdown
        self._ends = 0                                 # frames below this have had their fallback check

    def _vis(self, pts):
        return [p for p in pts if not np.isnan(p[0])]

    def _bounce(self, sh, i, players):
        """True if index i is the lowest image point of a descent that turns upward where no player
        can reach it: only the floor does that to a shuttle."""
        before, after = self._vis(sh[max(0, i - 3):i]), self._vis(sh[i + 1:i + 6])
        if np.isnan(sh[i, 0]) or not before or not after or np.isnan(sh[i + 1:i + 3, 0]).all():
            return False
        y = sh[i, 1]
        return bool(y - before[0][1] >= self.r and y >= before[-1][1] and y > after[0][1]
                    and y - min(p[1] for p in after) >= self.r
                    and reach_dist(sh, players, i, range(len(players))) is None)

    def _touchdown(self, sh, i, end, players):
        """(frames to add to i, image point, kind, extra pixel uncertainty) if the shuttle comes
        down at index i and stays down until index `end`, else None. Kinds: "rest" (it stops and
        stays within a few pixels), "bounce" (see _bounce), "skid" (it hits the floor and slides
        on: the contact is placed between two frames from how far the shuttle got in the frame of
        the impact)."""
        found = self._settles(sh, i, end, players)
        if found is not None:
            return found
        seg = sh[i:end + 1]
        if len(seg) <= max(self.min_rest, 6) or np.isnan(seg[:6, 0]).any():
            return None
        v_in = max((np.linalg.norm(sh[i] - sh[j]) / (i - j) for j in (i - 2, i - 3, i - 4)
                    if j >= 0 and not np.isnan(sh[j, 0])), default=0.0)
        if (v_in < 3 * self.r or np.linalg.norm(seg[3] - seg[0]) / 3 > 0.45 * v_in
                or reach_dist(sh, players, i, range(len(players))) is not None):
            return None
        for j in range(1, 5):                          # a proper stop or bounce right after is the better evidence
            found = self._settles(sh, i + j, end, players)
            if found is not None:
                return (j + found[0],) + found[1:]
        idx = np.where(~np.isnan(seg[:, 0]))[0]
        vis = seg[idx]
        speed = np.linalg.norm(np.diff(vis, axis=0), axis=1) / np.diff(idx)
        half = len(speed) // 2
        if (len(speed) < 6 or seg[0, 1] - vis[:, 1].min() > 5 * self.r
                or np.convolve(speed, np.ones(3) / 3, mode="valid").max() > 0.6 * v_in
                or speed[half:].mean() > 1.1 * speed[:half].mean()):
            return None                                # rose, or picked up speed again: still flying, or hit
        if any(self._bounce(sh, i + j, players) for j in range(1, len(seg) - 5)):
            return None                                # it bounces later: that is the contact, this was the air
        # sub-frame contact: m = last sample still flying; in the next frame it flew for a fraction t,
        # then slid. t follows from how far it got: step = t * flying speed + (1 - t) * sliding speed.
        steps = np.linalg.norm(np.diff(seg[:6], axis=0), axis=1)
        fast = [j for j in range(4) if steps[j] >= 0.5 * v_in]
        m = fast[-1] + 1 if fast else 0
        v_pre = seg[m] - seg[m - 1] if fast else (sh[i] - sh[i - 1] if i >= 1 and not np.isnan(sh[i - 1, 0]) else np.zeros(2))
        slide = float(steps[m + 1:m + 3].mean()) if m + 3 <= len(steps) else float(steps[-1])
        flying = float(np.linalg.norm(v_pre))
        t = float(np.clip((steps[m] - slide) / max(flying - slide, 1e-6), 0.0, 1.0)) if flying > slide else 0.0
        return m, seg[m] + t * v_pre, "skid", float(steps[m]) / 2

    def _settles(self, sh, i, end, players):
        """The "rest" and "bounce" ways of coming down, see _touchdown."""
        seg = sh[i:end + 1]
        if len(seg) <= self.min_rest or np.isnan(seg[0, 0]) or np.isnan(seg[:self.min_rest + 1, 0]).sum() > 2:
            return None
        if len(seg) > self.w and (np.isnan(seg[:, 0]).mean() > 0.4 or np.isnan(seg[-self.w // 4:, 0]).all()):
            return None                                # a full wait must actually show it lying there
        v_in = max((np.linalg.norm(sh[i] - sh[j]) / (i - j) for j in (i - 2, i - 3, i - 4)
                    if j >= 0 and not np.isnan(sh[j, 0])), default=0.0)
        if v_in < 1.5 * self.r:
            return None
        near = self._vis(seg[1:4])
        stopped = len(near) >= 2 and all(np.linalg.norm(p - seg[0]) <= 3 * self.r for p in near)
        mode = "rest" if stopped else "bounce" if self._bounce(sh, i, players) else None
        if mode is None:
            return None
        idx = np.where(~np.isnan(seg[:, 0]))[0]
        vis = seg[idx]
        if np.linalg.norm(vis - seg[0], axis=1).max() > 10 * self.r or seg[0, 1] - vis[:, 1].min() > 5 * self.r:
            return None                                # wandered off, or rose again: it was not on the floor
        if np.linalg.norm(np.diff(vis, axis=0), axis=1).sum() / max(idx[-1], 1) > self.r:
            return None
        for j in idx[idx >= self.settle]:              # once settled, the contact point is the lowest it gets
            if seg[j, 1] - seg[0, 1] > 3 * self.r and not self._by_player(seg[j], players, i + j):
                return None                            # sank further with nobody near: it was still in the air
        k = int(np.nanargmax(seg[:3, 1]))              # the contact is the lowest of the first frames down
        return k, seg[k].copy(), mode, 0.0

    def _drop_start(self, sh, j, i, landing_xy):
        """Was the "hit" at index j just the shuttle starting to drop to its landing at index i?
        It was hanging (hardly moving in the three frames before) and from there went straight
        down the picture to the landing point without ever rising."""
        if j < 3 or np.isnan(sh[j, 0]) or np.isnan(sh[j - 3, 0]):
            return False
        d = np.asarray(landing_xy) - sh[j]
        way = sh[j:i + 1, 1]
        return bool(np.linalg.norm(sh[j] - sh[j - 3]) / 3 < self.r and d[1] > 4 * self.r and abs(d[0]) < 0.3 * d[1]
                    and sh[j, 1] - np.nanmin(way) <= 2 * self.r)

    def _by_player(self, p, players, i):
        """Is a player close enough to have moved a shuttle lying at p (within 0.8 body heights)?"""
        for pl in players:
            if pl["valid"][i]:
                x1, y1, x2, y2 = pl["box"][i]
                gap = np.hypot(max(x1 - p[0], 0, p[0] - x2), max(y1 - p[1], 0, p[1] - y2))
                if gap <= 0.8 * (y2 - y1):
                    return True
        return False

    def _on_player(self, p, players, i):
        for pl in players:
            if pl["valid"][i]:
                x1, y1, x2, y2 = pl["box"][i]
                if x1 <= p[0] <= x2 and y1 <= p[1] <= y2 - 0.15 * (y2 - y1):
                    return True
        return False

    def _side(self, hit):
        return 0 if hit["slot"] < self.n_players // 2 else 1

    def _add(self, hit, frame, xy, estimated, on_player=False, rest_end=None, kind=None):
        court = self.court.at(frame)
        cxy = court.to_court([xy])[0]
        if not (-3 <= cxy[0] <= W + 3 and -4 <= cxy[1] <= L + 4):         # nowhere near the court floor
            return None
        px = self.wh[0] / NET_W * (3.0 if estimated else 1.0)             # one TrackNet pixel
        d = dict(id=len(self.landings), frame=int(frame), time_s=round(frame / self.fps, 2), hit_id=hit["id"],
                 slot=hit["slot"], player=self.names[hit["slot"]], rally=hit["rally"],
                 estimated=estimated, kind=kind or ("lost" if estimated else "rest"), on_player=bool(on_player),
                 refined=False, rest_end=int(frame if rest_end is None else rest_end),
                 **call_for(court, xy, self._side(hit), self.n_players, px))
        if on_player:
            d["confident"] = False
        self._judged.add(hit["id"])
        self.landings.append(d)
        return d

    def scan(self, sh, players, hits, lo, hi, base=0, cuts=(), final=False):
        """Frames below `hi` (absolute) are final. hits: the sequencer's hit list, in frame order
        (a phantom last hit is removed from it). cuts: absolute frames where a new scene starts.
        final: the stream has ended at `hi`. A touchdown is decided once its rest window - one
        second, or up to the next cut / the end - is final.
        -> events in order: ("hit_removed", hit) and ("landing", landing)."""
        events = []
        cuts = sorted(cuts)
        scene = lambda f: max((c for c in cuts if c <= f), default=0)          # first frame of f's scene
        f = max(self._next, base + 4)
        while f < hi:
            nxt_cut = next((c for c in cuts if c > f), None)
            end = f + self.w
            closed = False
            if nxt_cut is not None and nxt_cut - 1 < end:
                end, closed = nxt_cut - 1, nxt_cut <= hi
            if final and hi - 1 < end:
                end, closed = hi - 1, True
            if end >= hi and not closed:
                break                                       # its window is not final yet: come back later
            i = f - base
            f += 1
            hit = next((h for h in reversed(hits) if h["frame"] < f - 1), None)
            if hit is None or hit["id"] in self._judged or hit["frame"] < scene(f - 1):
                continue
            found = self._touchdown(sh, i, end - base, players)
            if found is None:
                continue
            i, c, mode, extra_px = i + found[0], found[1], found[2], found[3]
            at = base + i                                   # the touchdown frame
            if mode == "skid" and hits and hits[-1]["frame"] > at:
                continue                                    # someone played it afterwards: not a landing
            while hits and hits[-1]["frame"] > at:          # "hits" while it lay on the floor: tracking glitches
                events.append(("hit_removed", hits.pop()))
            hit = next((h for h in reversed(hits) if h["frame"] < at), None)
            if hit is None or hit["id"] in self._judged or hit["frame"] < scene(at):
                continue
            while (hit is hits[-1] and len(hits) > 1 and hits[-2]["rally"] == hit["rally"]
                   and hits[-2]["id"] not in self._judged and self._drop_start(sh, hit["frame"] - base, i, c)):
                events.append(("hit_removed", hits.pop()))  # the shuttle began to fall there: nobody hit it
                hit = hits[-1]
            if (at - hit["frame"] <= self.phantom and hit is hits[-1] and len(hits) > 1
                    and hits[-2]["rally"] == hit["rally"] and hits[-2]["id"] not in self._judged
                    and judge(self.court.at(at).to_court([c])[0], self._side(hit), self.n_players)["line"] == "net"):
                events.append(("hit_removed", hits.pop()))
                hit = hits[-1]
            if any(kind == "hit_removed" for kind, _ in events) and any(k in hit for k in SPEED_KEYS):
                for k in SPEED_KEYS:                        # its speed was measured to a hit that never was
                    hit.pop(k, None)
                events.append(("hit_update", hit))
            if at - hit["frame"] < self.min_flight:
                continue
            d = self._add(hit, at, c, False, self._on_player(c, players, i), end, kind=mode)
            if d and extra_px:
                d["contact_px"] = round(extra_px, 2)       # the contact fell between two frames: +- this much
            if d and "court_xy" in hit:                     # the rally's last shot: it flew to the floor
                set_flight(hit, d["court_xy"], 0.0, (at - hit["frame"]) / self.fps)
                events.append(("hit_update", hit))
            if d:
                events.append(("landing", d))
        self._next = f
        # fallback: a rally's last hit whose shuttle was lost while falling and never settled in view
        ends = [c for c in cuts if self._ends < c <= hi] + [hi]
        for E in ends:
            hit = next((h for h in reversed(hits) if h["frame"] < E), None)
            closed = E in cuts or final
            if hit is None or hit["id"] in self._judged or hit["frame"] < scene(E - 1):
                continue
            a = max(0, hit["frame"] - base + self.min_flight)
            vis = np.where(~np.isnan(sh[a:E - base, 0]))[0]
            if len(vis) < 3:
                continue
            p = a + vis[-1]
            if self._next <= base + p:
                continue                                    # a proper touchdown there is still undecided
            gone = E - 1 - (base + p)
            if not (gone >= self.lost or (closed and gone >= 2)):
                continue
            # where did it come down? a bounce seen on the way beats the last point before it vanished
            j = next((a + k for k in vis if self._bounce(sh, a + k, players)), None)
            if j is not None:
                # the bounce itself was seen, so the place is known: only a vanished shuttle is a guess
                d = self._add(hit, base + j, sh[j], False, rest_end=base + p, kind="bounce")
                if d:
                    events.append(("landing", d))
                else:
                    self._judged.add(hit["id"])
                continue
            falling = sh[p, 1] - sh[a + vis[-3], 1] > 0
            if falling and not self._on_player(sh[p], players, p):
                d = self._add(hit, base + p, sh[p], True)
                if d:
                    events.append(("landing", d))
                else:
                    self._judged.add(hit["id"])
        self._ends = hi
        return events


def sequence_events(seq, landings, score, candidates, sh, players, lo, hi, base=0, cuts=(), final=False):
    """Walk frames lo..hi-1 in time order: confirm landings up to each hit candidate, then add the
    candidate. Whole clips and live windows both go through here, so they decide identically.
    candidates: local indices (frame - base) of hit candidates, sorted. cuts: absolute frames
    where a new scene starts. A landing or a cut makes the next hit start a new rally.
    -> events in order: ("hit" | "hit_update" | "hit_removed", hit) and ("landing", landing)."""
    events, cur = [], lo
    marks = sorted([(base + i, 1, i) for i in candidates if lo <= base + i < hi] + [(c, 0, None) for c in cuts if lo <= c < hi])

    def confirm(upto, last=False):
        found = landings.scan(sh, players, seq.hits, cur, upto, base, cuts, final and last)
        if any(kind == "landing" for kind, _ in found):
            seq.new_rally()
        return found

    for frame, is_hit, i in marks:
        events += confirm(frame)
        if is_hit:
            events += seq.add(i, score[i], sh, players, base)
        else:
            seq.new_rally()
        cur = frame
    return events + confirm(hi, last=True)


# ---------------------------------------------------------------------------------------------- evidence
def describe(landing):
    """-> (headline, detail line, BGR colour) in Vietnamese."""
    line = {"sideline": "vạch biên dọc", "baseline": "vạch cuối sân", "net": "lưới"}[landing["line"]]
    cm = abs(landing["margin_m"]) * 100
    head = "IN" if landing["call"] == "in" else "OUT"
    where = "trong" if landing["call"] == "in" else "ngoài"
    detail = f"{where} {line} {cm:.1f} cm (sai số ±{landing['uncertainty_m'] * 100:.1f} cm)"
    if landing.get("method") == "line":
        detail += f" · đo trên ảnh: {abs(landing['margin_px']):.1f} px ±{landing['uncertainty_px']:.1f}"
    if landing.get("kind") == "skid":
        detail += " · điểm chạm sân đầu tiên, sau đó cầu trượt tiếp"
    if landing.get("kind") == "bounce":
        detail += " · điểm cầu nảy trên sân"
    if landing["line"] == "net":
        unc = f"(sai số ±{landing['uncertainty_m'] * 100:.1f} cm)"
        detail = (f"qua lưới {cm:.1f} cm {unc} · rơi trong sân đối phương" if landing["call"] == "in" else
                  f"cầu không qua lưới, rơi bên sân người đánh · cách lưới {cm:.1f} cm {unc}")
    colour = GREEN if landing["call"] == "in" else RED
    if not landing["confident"] or landing["estimated"]:
        head += " ?"
        colour = AMBER
        detail += (
                   " · điểm rơi ước lượng (mất dấu cầu)" if landing["estimated"] else
                   " · trùng vị trí người chơi, có thể là bắt cầu" if landing.get("on_player") else
                   " · cầu đè lên vạch trên ảnh, không tách được" if landing.get("on_line") else
                   " · điểm chạm sân không ổn định giữa các khung hình" if (landing.get("spread_px") or 0) > 2 else
                   " · sát vạch, chưa chắc chắn")
    return head, detail, colour


def _texts(img, items):
    """items: (xy, text, font, rgb, anchor) drawn with PIL (Vietnamese diacritics)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, t, f, rgb, anchor in items:
        d.text(xy, t, font=f, fill=rgb, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _draw_scene(frame, court, trail, mark=None, colour=GREEN):
    """Court model (thin), shuttle trail, and the landing mark on a full frame (in place)."""
    court.draw(frame, (255, 255, 255), 1)
    pts = [None if p is None else (int(p[0]), int(p[1])) for p in trail]
    for a, b in zip(pts[:-1], pts[1:]):
        if a and b:
            cv2.line(frame, a, b, (40, 230, 255), 2, cv2.LINE_AA)
    if pts and pts[-1]:
        cv2.circle(frame, pts[-1], 6, (40, 230, 255), -1, cv2.LINE_AA)
    if mark is not None:
        m = (int(mark[0]), int(mark[1]))
        cv2.circle(frame, m, 16, colour, 3, cv2.LINE_AA)
        cv2.drawMarker(frame, m, (255, 255, 255), cv2.MARKER_CROSS, 44, 1, cv2.LINE_AA)
    return frame


def _zoom(frame, centre, out=360, src=120, mark=None, colour=None, radius=0):
    """Square crop of `src` px around centre, enlarged to `out` px, with a border. mark: a source
    point to ring (the crop is clamped at the frame edge, so it is not always the middle)."""
    h, w = frame.shape[:2]
    x = int(np.clip(centre[0] - src / 2, 0, w - src))
    y = int(np.clip(centre[1] - src / 2, 0, h - src))
    z = cv2.resize(frame[y:y + src, x:x + src], (out, out), interpolation=cv2.INTER_CUBIC)
    if mark is not None:
        k = out / src
        cv2.circle(z, (int((mark[0] - x + 0.5) * k), int((mark[1] - y + 0.5) * k)), radius, colour, 2, cv2.LINE_AA)
    cv2.rectangle(z, (0, 0), (out - 1, out - 1), (255, 255, 255), 2)
    return z


def _top_down(landing, n_players, size=360, span=3.0):
    """Plan view of the `span` metres around the landing point, lines at true width."""
    img = np.full((size, size, 3), (74, 107, 29), np.uint8)
    cx, cy = landing["court_xy"]
    k = size / span
    P = lambda p: (int(round((p[0] - cx) * k + size / 2)), int(round((p[1] - cy) * k + size / 2)))
    for a, b in LINES:
        cv2.line(img, P(a), P(b), (235, 235, 235), max(1, int(round(0.04 * k))), cv2.LINE_AA)
    cv2.line(img, P((-0.3, NET_Y)), P((W + 0.3, NET_Y)), (255, 255, 255), 2, cv2.LINE_AA)
    colour = describe(landing)[2]
    cv2.circle(img, (size // 2, size // 2), max(4, int(landing["uncertainty_m"] * k)), colour, 1, cv2.LINE_AA)
    cv2.circle(img, (size // 2, size // 2), 5, colour, -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (255, 255, 255), 2)
    return img


def _compose(frame, court, landing, n_players, trail, number):
    """The evidence still: landing frame + zoom + plan view + verdict."""
    head, detail, colour = describe(landing)
    clean = frame.copy()
    img = _draw_scene(frame.copy(), court, trail, landing["shuttle_xy"], colour)
    h, w = img.shape[:2]
    s = w / 1920.0
    S = lambda v: int(round(v * s))
    box = S(360)
    zoom = _zoom(_draw_scene(clean, court, [], None), landing["shuttle_xy"], box, max(60, S(120)),
                 landing["shuttle_xy"], colour, S(26))
    plan = _top_down(landing, n_players, box)
    x0, y0 = w - box - S(24), S(24)
    img[y0:y0 + box, x0:x0 + box] = zoom
    img[y0 + box + S(44):y0 + 2 * box + S(44), x0:x0 + box] = plan
    main, _, extra = detail.partition(" · ")                # the call on one line, how it was measured below
    cv2.rectangle(img, (S(24), S(24)), (S(24) + S(1180), S(24) + S(186)), (30, 22, 14), -1)
    cv2.rectangle(img, (S(24), S(24)), (S(24) + S(14), S(24) + S(186)), colour, -1)
    f_big, f_mid, f_small = _font("Bold", S(76)), _font("SemiBold", S(26)), _font("SemiBold", S(20))
    rgb = colour[::-1]
    return _texts(img, [
        ((S(60), S(34)), head, f_big, rgb, "la"),
        ((S(250), S(46)), f"CHALLENGE #{number} · {int(landing['time_s'] // 60):02d}:{landing['time_s'] % 60:04.1f}"
                          f" · cú đánh của {landing['player']}", f_small, (200, 215, 235), "la"),
        ((S(250), S(84)), main, f_mid, (255, 255, 255), "la"),
        ((S(250), S(126)), extra, f_small, (225, 232, 245), "la"),
        ((S(250), S(162)), "Ước lượng từ một camera – chỉ mang tính tham khảo", f_small, (160, 175, 195), "la"),
        ((x0 + S(6), y0 + box + S(6)), "Phóng to điểm rơi", f_small, (255, 255, 255), "la"),
        ((x0 + S(6), y0 + 2 * box + S(50)), "Nhìn từ trên xuống · 3 × 3 m", f_small, (255, 255, 255), "la"),
    ])


def render_evidence(frames, shuttle, landing_index, landing, court, n_players, out_base, fps, number=None,
                    slow=3, video_width=1280):
    """frames: consecutive BGR frames around the landing; shuttle: their shuttle positions
    ([x, y] or None); landing_index: which of them is the landing frame.
    First re-measures the touchdown at full resolution (updates `landing` in place, see
    refine_touchdown), then writes <out_base>.jpg (annotated still) and <out_base>.mp4 (slow
    motion, then the still).
    -> dict(image=path, video=path)."""
    from .pipeline import finish_video
    number = landing["id"] + 1 if number is None else number
    if not landing["estimated"] and not landing.get("refined"):
        if landing.get("kind") == "skid":           # the contact lies between two frames: no single frame shows it
            fine, followers = np.asarray(landing["shuttle_xy"], np.float64), []
        else:
            fine, followers = refine_touchdown(frames, landing_index, landing["shuttle_xy"], with_followers=True)
        if fine is not None:
            side = 0 if landing["slot"] < n_players // 2 else 1
            line = judge(court.to_court([fine])[0], side, n_players)["line"]
            apply_refinement(landing, fine, court, n_players,
                             measure_to_line(frames, landing_index, fine, court, line, side, n_players), followers,
                             landing.get("contact_px", 0.0))
    colour = describe(landing)[2]
    track = [None if p is None or np.isnan(p[0]) else p for p in shuttle]
    still = _compose(frames[landing_index], court, landing, n_players, track[max(0, landing_index - 20):landing_index + 1], number)
    cv2.imwrite(out_base + ".jpg", still, [cv2.IMWRITE_JPEG_QUALITY, 92])

    h, w = frames[0].shape[:2]
    vw_, vh_ = video_width, int(round(h * video_width / w / 2)) * 2
    box = int(vh_ * 0.42)
    tmp = out_base + "_tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw_, vh_))
    for i, fr in enumerate(frames):
        landed = i >= landing_index
        img = _draw_scene(fr.copy(), court, track[max(0, i - 12):i + 1] if not landed else track[max(0, landing_index - 12):landing_index + 1],
                          landing["shuttle_xy"] if landed else None, colour)
        zoom = _zoom(img, landing["shuttle_xy"], box, max(60, int(120 * w / 1920)))
        img = cv2.resize(img, (vw_, vh_), interpolation=cv2.INTER_AREA)
        img[16:16 + box, vw_ - box - 16:vw_ - 16] = zoom
        for _ in range(slow):
            vw.write(img)
    small = cv2.resize(still, (vw_, vh_), interpolation=cv2.INTER_AREA)
    for _ in range(int(2.5 * fps)):
        vw.write(small)
    vw.release()
    finish_video(tmp, out_base + ".mp4", log=lambda m: None, threads=2)
    return dict(image=out_base + ".jpg", video=out_base + ".mp4")


def write_challenges(video, landings, sh_xy, court, n_players, out_dir, fps, f0=0, pre_s=1.5, post_s=0.8):
    """Offline: cut the evidence for every landing out of the video file. -> landings with paths added."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    pre, post = int(pre_s * fps), int(post_s * fps)
    for ld in landings:
        a, b = max(0, ld["frame"] - pre), min(len(sh_xy) - 1, ld["frame"] + post)
        if ld["rest_end"] - ld["frame"] < post and not ld["estimated"]:
            b = max(ld["frame"] + 1, ld["rest_end"])        # a cut follows: stay in this scene
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + a)
        frames = []
        for _ in range(a, b + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        if len(frames) <= ld["frame"] - a:
            continue
        paths = render_evidence(frames, list(sh_xy[a:a + len(frames)]), ld["frame"] - a, ld, court.at(ld["frame"]), n_players,
                                os.path.join(out_dir, f"challenge_{ld['id'] + 1:02d}"), fps)
        ld.update(image=paths["image"], video=paths["video"])
    cap.release()
    return landings


class ChallengeRecorder:
    """Live: keeps the last few seconds of frames and writes evidence when a landing is reported.

        rec = ChallengeRecorder(live, "challenges/", on_ready=lambda landing: notify(landing))
        update = live.push(frame, tag=frame)
        if update: rec.feed(update.tag, update)        # the frame that update belongs to

    Frames are held JPEG-compressed (~50 MB for 1080p). Rendering runs in a background thread;
    on_ready(landing) is called from it with `image` and `video` paths added.
    """

    def __init__(self, analyzer, out_dir, on_ready=None, pre_s=1.5, post_s=0.8, jpeg_quality=90):
        self.court, self.n_players, self.fps = analyzer.court, analyzer.n_players, analyzer.fps
        self.out_dir, self.on_ready, self.quality = out_dir, on_ready, jpeg_quality
        os.makedirs(out_dir, exist_ok=True)
        self.pre, self.post = int(pre_s * self.fps), int(post_s * self.fps)
        self.buf = deque(maxlen=self.pre + self.post + int(3.0 * self.fps))     # (frame index, jpeg, shuttle)
        self.pending = []
        self.threads = []

    def feed(self, frame_bgr, update):
        self.feed_encoded(cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1], update)

    def feed_encoded(self, jpeg, update):
        """Same as feed() when the frame is already JPEG-encoded (bytes or uint8 array)."""
        self.buf.append((update.frame_index, jpeg, update.shuttle_xy))
        self.pending += [ev for ev in update.events if ev["type"] == "landing"]
        for ld in [p for p in self.pending if update.frame_index >= p["frame"] + self.post]:
            self.pending.remove(ld)
            self._start(ld)

    def close(self):
        """End of stream: write what is still pending and wait for the renders."""
        for ld in self.pending:
            self._start(ld)
        self.pending = []
        for t in self.threads:
            t.join()

    def _start(self, ld):
        last = ld["frame"] + self.post
        if ld["rest_end"] - ld["frame"] < self.post and not ld["estimated"]:
            last = max(ld["frame"] + 1, ld["rest_end"])     # a cut follows: stay in this scene
        items = [it for it in self.buf if ld["frame"] - self.pre <= it[0] <= last]
        idx = next((i for i, it in enumerate(items) if it[0] == ld["frame"]), None)
        if idx is None:
            return                                   # reported too late: the frames are gone
        t = threading.Thread(target=self._render, args=(dict(ld), items, idx), daemon=True)
        self.threads = [x for x in self.threads if x.is_alive()] + [t]
        t.start()

    def _render(self, ld, items, idx):
        frames = [cv2.imdecode(np.frombuffer(bytes(it[1]), np.uint8), cv2.IMREAD_COLOR) for it in items]
        shuttle = [None if it[2] is None else np.float32(it[2]) for it in items]
        paths = render_evidence(frames, shuttle, idx, ld, self.court.at(ld["frame"]), self.n_players,
                                os.path.join(self.out_dir, f"challenge_{ld['id'] + 1:02d}"), self.fps)
        ld.update(image=paths["image"], video=paths["video"])
        if self.on_ready:
            self.on_ready(ld)
