"""Hit detection and shuttle speed estimation.

Hits  : candidate = sharp change of the shuttle's image velocity (direction change or sudden
        acceleration from rest), the shuttle must be within racket reach of a player, and
        consecutive hits in a rally must alternate court sides (badminton rule: one hit per side).
Speed : the shuttle is in the air, so a floor homography cannot give its 3D position directly.
        We use the hit points (hitter position on court + contact height from the image) of two
        consecutive hits, and a quadratic-drag flight model (gravity neglected):
            dv/dt = -k v^2,  k = g / v_t^2   ->   s(T) = ln(1 + k v0 T) / k
            v0 = (exp(k s) - 1) / (k T)
        v_t = 6.70 m/s (shuttle terminal velocity, as used in arXiv:2611.00031).
        Good for flat/fast shots (smash, drive, push); it under-estimates high clears/lifts.

The work is split so that the same code serves whole clips and live streams:
  hit_scores + hit_candidates  look a fraction of a second around each frame (windowed),
  HitSequencer                 walks the candidates in time order and keeps the rally state.
"""
from __future__ import annotations

import numpy as np

W_, L_ = 6.10, 13.40    # court size, metres (court.W, court.L)
NET_Y_ = 6.70          # the net, metres from either back line (court.NET_Y)

G, VT = 9.81, 6.70
K = G / VT ** 2
PLAYER_H = 1.75   # metres – used to turn the shuttle's image height into a contact height
MIN_GAP_S = 0.28  # two hits cannot be closer than this
RALLY_GAP_S = 1.0  # shuttle unseen for longer than this between two hits -> new rally
INFERRED_MIN_FLIGHT_S = 0.3  # a flight to or from an inferred hit is timed only if at least this long
SPEED_KEYS = ("speed_kmh", "avg_kmh", "dist_m", "flight_s")
SHOTS = ("serve", "smash", "clear", "drop", "drive", "net", "lift")
SHOT_LABELS = dict(serve="GIAO CẦU", smash="SMASH", clear="PHÔNG CẦU", drop="BỎ NHỎ", drive="TẠT CẦU", net="LƯỚI",
                   lift="ĐẨY CAO")


def _vel(xy, i, k):
    a, b = i - k, i + k
    if a < 0 or b >= len(xy) or np.isnan(xy[[a, i, b], 0]).any():
        return None, None
    return xy[i] - xy[a], xy[b] - xy[i]


def hit_reach(fps) -> int:
    """Frames on each side of a frame that its hit score looks at."""
    return max(2, int(round(fps / 12)))  # ~80 ms


def teleports(sh_xy, frame_h, ratio=5.0, min_pace=0.03):
    """Frames where the track jumps from one thing to another rather than following one shuttle:
    a step much faster than the steps on both sides of it. The tracker hops between shuttles (one
    lying on the floor, one in a player's hand, the next court's), and seen as one track that hop
    is a burst out of rest - a "hit" with an absurd speed. A real contact is no such step: whatever
    the shuttle does at the racket, it keeps that pace for the next frames (a serve starts from rest
    but goes on as fast), or it came in that fast.
    -> bool array, True at the frame that starts the jump (index of the earlier detection)."""
    vis = np.flatnonzero(~np.isnan(sh_xy[:, 0]))
    out = np.zeros(len(sh_xy), bool)
    if len(vis) < 3:
        return out
    pace = np.linalg.norm(np.diff(sh_xy[vis], axis=0), axis=1) / np.diff(vis)
    pts = sh_xy[vis]
    big = pace >= min_pace * frame_h
    stray = np.zeros(len(pace), bool)   # out to something else for a few detections and back again:
    for s in np.flatnonzero(big):       # the track itself goes on, nothing hopped
        for t in range(s + 1, min(len(pace), s + 4)):
            if big[t] and np.linalg.norm(pts[t + 1] - pts[s]) < min_pace * frame_h * (vis[t + 1] - vis[s]):
                stray[s:t + 1] = True
                break
    for s in range(len(pace)):
        if not big[s] or stray[s]:
            continue
        before, after = pace[max(0, s - 3):s], pace[s + 1:s + 4]
        mb, ma = (np.median(before) if len(before) else 0.0), (np.median(after) if len(after) else 0.0)
        if pace[s] > ratio * max(mb, ma):
            out[vis[s]] = True
    return out


def hit_scores(sh_xy, fps, frame_h, breaks=()):
    """breaks: indices where a new scene starts; velocities are never taken across one."""
    breaks = sorted(b for b in breaks if 0 < b < len(sh_xy))
    if breaks:
        return np.concatenate([hit_scores(sh_xy[a:b], fps, frame_h) for a, b in zip([0] + breaks, breaks + [len(sh_xy)])])
    n = len(sh_xy)
    k = hit_reach(fps)
    score = np.zeros(n)
    for i in range(n):
        vin, vout = _vel(sh_xy, i, k)
        if vin is None:
            continue
        nin, nout = np.linalg.norm(vin), np.linalg.norm(vout)
        if nout < 0.004 * frame_h * k:            # shuttle (almost) not moving after the event
            continue
        cos = vin @ vout / (nin * nout + 1e-9) if nin > 0.003 * frame_h * k else 1.0
        accel = np.log((nout + 1e-3) / (nin + 0.003 * frame_h * k))
        score[i] = (1 - cos) + max(0.0, accel)
    return score


def reach_dist(sh_xy, players, i, slots):
    """(normalised distance shuttle -> racket zone, slot) of the closest player in reach, else None."""
    best = None
    p = sh_xy[i]
    if np.isnan(p[0]):
        return None
    for s in slots:
        pl = players[s]
        if not pl["valid"][i]:
            continue
        x1, y1, x2, y2 = pl["box"][i]
        bh = y2 - y1
        if x1 - 0.7 * bh <= p[0] <= x2 + 0.7 * bh and y1 - 0.6 * bh <= p[1] <= y2:
            d = np.linalg.norm(p - np.array([(x1 + x2) / 2, y1 + 0.25 * bh])) / bh
            if best is None or d < best[0]:
                best = (d, s)
    return best


def hit_candidates(score, sh_xy, players, fps, min_gap_s=MIN_GAP_S):
    """Local score maxima within reach of a player, strongest first, at least min_gap apart."""
    n = len(score)
    cands = [i for i in range(1, n - 1) if score[i] > 0.6 and score[i] >= score[i - 1] and score[i] >= score[i + 1]]
    min_gap = int(min_gap_s * fps)
    all_slots = list(range(len(players)))
    kept = []
    for i in sorted(cands, key=lambda j: -score[j]):
        if reach_dist(sh_xy, players, i, all_slots) is None:
            continue
        if any(abs(i - k) < min_gap for k in kept):
            continue
        kept.append(i)
    return sorted(kept)


def classify_shot(xy, height, dest_xy, dest_height, flight_s, first=False, timed=True):
    """Name a shot from where it was hit, where it went and how long it took (court metres).
    A rule of thumb on the same coarse 3D estimates as the speed, not a trained classifier:
      serve  first hit of a rally, struck low
      net    from the forecourt to the forecourt          lift   from the forecourt to the back
      smash  struck overhead and fast (>= 70 km/h average) clear  to the back court, high and slow
      drop   from mid/back court to the forecourt         drive  anything else that is fast and flat
    timed: False when the flight time is not to be trusted (see HitSequencer._followed): then only
    serve, net and lift are told, and anything else is None.
    """
    da, db = abs(xy[1] - NET_Y_), abs(dest_xy[1] - NET_Y_)                # distance of each end from the net
    dist = float(np.hypot(np.hypot(dest_xy[0] - xy[0], dest_xy[1] - xy[1]), height - dest_height))
    avg = dist / max(flight_s, 1e-3) * 3.6                               # km/h over the whole flight
    if first and height < 1.4:
        return "serve"
    if da <= 2.3 and db <= 2.6:
        return "net"
    if da <= 2.8 and db >= 3.8:
        return "lift"
    if not timed:                       # the flight time is not to be trusted: only what positions alone tell
        return None
    if height >= 1.9 and da >= 2.0 and avg >= 70:
        return "smash"
    if db >= 3.8 and (avg < 55 or flight_s >= 0.8):
        return "clear"
    if db <= 2.9:
        return "drop"
    return "drive"


def set_flight(hit, dest_xy, dest_height, flight_s, speed=True):
    """Fill in what follows from where the shuttle went next: speed fields and shot type."""
    for key in SPEED_KEYS + ("shot", "target_xy"):
        hit.pop(key, None)
    if flight_s <= 0.05:
        return
    # A player in the air (jump smash) has their feet higher in the picture, which the floor
    # homography reads as standing further away - up to a metre behind the back line. Nobody plays
    # from there, so for the distance flown both ends are held to the court plus a step.
    lo, hi = np.float64([-0.3, -0.3]), np.float64([W_ + 0.3, L_ + 0.3])
    s = float(np.linalg.norm(np.r_[np.clip(dest_xy, lo, hi), dest_height] - np.r_[np.clip(hit["court_xy"], lo, hi), hit["height_m"]]))
    if speed:
        v0 = (np.exp(K * s) - 1) / (K * flight_s)
        hit["dist_m"], hit["flight_s"] = s, flight_s
        hit["avg_kmh"] = s / flight_s * 3.6
        if v0 * 3.6 > 450.0:                # nobody hits that hard: a hit misplaced in time, not a speed to show
            for key in SPEED_KEYS:
                hit.pop(key, None)
        else:
            hit["speed_kmh"] = float(v0 * 3.6)
    shot = classify_shot(hit["court_xy"], hit["height_m"], dest_xy, dest_height, flight_s, hit.get("first", False), timed=speed)
    if shot is not None:
        hit["shot"] = shot
    hit["target_xy"] = [float(v) for v in dest_xy]


def contact_height(sh_xy_i, box):
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1)
    return float(np.clip(PLAYER_H * (y2 - sh_xy_i[1]) / bh, 0.3, 3.0))


class HitSequencer:
    """Turns time-ordered hit candidates into hits: hitter, rally number, alternation rule
    (a missed opponent hit is inferred), and the speed of each hit once the next one is known.

    Arrays passed to add() may be a sliding window of the stream: `base` is the absolute frame
    number of their first element. Hits keep everything later steps need (court position, contact
    height), so nothing older than the window is ever read.
    """

    def __init__(self, n_players, fps, min_gap_s=MIN_GAP_S, rally_gap_s=RALLY_GAP_S, frame_h=None):
        """frame_h: picture height in pixels; with it, a hit whose flight the track does not follow
        through (it jumps to another shuttle on the way) gets no speed. See teleports."""
        self.n_players, self.fps, self.frame_h = n_players, fps, frame_h
        self._sh, self._base = None, 0
        self.n_side = n_players // 2
        self.min_gap = int(min_gap_s * fps)
        self.rally_gap = rally_gap_s * fps
        self.hits = []
        self.rally = 0
        self._next_id = 0
        self._break = False

    def _side(self, slot):
        return 0 if slot < self.n_side else 1

    def fork(self):
        """A throw-away copy that continues from the current state (used to look ahead at
        candidates that are not final yet without touching the real sequence)."""
        other = HitSequencer(self.n_players, self.fps, frame_h=self.frame_h)
        other.min_gap, other.rally_gap = self.min_gap, self.rally_gap
        other.hits = [dict(h) for h in self.hits[-3:]]
        other.rally, other._next_id, other._break = self.rally, self._next_id, self._break
        return other

    def new_rally(self):
        """The next hit starts a new rally whatever came before (scene cut, shuttle landed)."""
        self._break = True

    def _make(self, i, slot, score, sh_xy, players, base, inferred=False, hit_id=None):
        pl = players[slot]
        if hit_id is None:
            hit_id, self._next_id = self._next_id, self._next_id + 1
        return dict(id=hit_id, frame=base + i, slot=slot, score=float(score), rally=self.rally, inferred=inferred,
                    court_xy=[float(v) for v in pl["xy"][i]], shuttle_xy=[float(v) for v in sh_xy[i]],
                    height_m=contact_height(sh_xy[i], pl["box"][i]))

    def _speed(self, a, b):
        """(Re)compute the speed and shot type of hit a from the following hit b."""
        for key in SPEED_KEYS + ("shot", "target_xy", "untimed"):
            a.pop(key, None)
        if a["rally"] != b["rally"]:
            return
        timed = self._followed(a, b)
        set_flight(a, b["court_xy"], b["height_m"], (b["frame"] - a["frame"]) / self.fps, speed=timed)
        if not timed:
            a["untimed"] = True             # final: this hit gets no speed (not one still to come)

    def _followed(self, a, b):
        """Whether the flight a -> b can be timed: no inferred hit at either end of a short flight
        (an inferred hit is a guess of when the missed hit was; next to the seen hit it was squeezed
        in by, a few frames off make an absurd speed), and the track one shuttle all the way
        between them - in a busy hall it hops to shuttles lying on the floor or flying on the next
        court, and those hops made most of the absurd speeds. Right around each contact the track
        may wobble (racket, hand, body) without that meaning anything, so that is not looked at."""
        if (a["inferred"] or b["inferred"]) and b["frame"] - a["frame"] < INFERRED_MIN_FLIGHT_S * self.fps:
            return False                    # squeezed in next to a seen hit: when it happened is a guess
        if self._sh is None or self.frame_h is None:
            return True
        lo, hi = max(0, a["frame"] - self._base), min(len(self._sh), b["frame"] - self._base + 1)
        return hi - lo < 3 or not teleports(self._sh[lo:hi], self.frame_h).any()

    def _infer_between(self, a_frame, i, opp_side, sh_xy, players, base):
        """Two consecutive hits on the same side => the opponent must have hit in between.
        Pick the frame where the shuttle is closest to an opponent's racket zone."""
        slots = [s for s in range(self.n_players) if self._side(s) == opp_side]
        best = None
        for j in range(max(0, a_frame - base + self.min_gap // 2), i - self.min_gap // 2):
            r = reach_dist(sh_xy, players, j, slots)
            if r is not None and (best is None or r[0] < best[0]):
                best = (r[0], j, r[1])
        return best

    def add(self, i, score, sh_xy, players, base=0):
        """Feed candidate at local index i (absolute frame base + i), in increasing frame order.
        -> list of (kind, hit): "hit" for a new hit, "hit_update" when an earlier hit got its speed
        or was replaced by a better candidate. Hit dicts are live objects from self.hits."""
        self._sh, self._base = sh_xy, base
        out = self.hits
        all_slots = list(range(self.n_players))
        if out and self._break:
            self.rally += 1
        elif out:
            a = out[-1]["frame"] - base
            if a < 0:                                   # previous hit is older than the window
                self.rally += 1
            else:
                longest = run = 0
                for v in ~np.isnan(sh_xy[a:i, 0]):
                    run = 0 if v else run + 1
                    longest = max(longest, run)
                if longest > self.rally_gap:
                    self.rally += 1
        self._break = False
        prev = out[-1] if out and out[-1]["rally"] == self.rally else None
        if prev is None:
            r = reach_dist(sh_xy, players, i, all_slots)
            out.append(self._make(i, r[1], score, sh_xy, players, base))
            out[-1]["first"] = True                    # opens a rally
            return [("hit", out[-1])]
        expected = 1 - self._side(prev["slot"])
        r_exp = reach_dist(sh_xy, players, i, [s for s in all_slots if self._side(s) == expected])
        if r_exp is not None:               # ambiguous geometry is resolved in favour of the rule
            out.append(self._make(i, r_exp[1], score, sh_xy, players, base))
            self._speed(prev, out[-1])
            return [("hit_update", prev), ("hit", out[-1])]
        # only the same side can reach it -> the opponent's hit in between was missed
        r_same = reach_dist(sh_xy, players, i, [s for s in all_slots if self._side(s) != expected])
        mid = self._infer_between(prev["frame"], i, expected, sh_xy, players, base)
        if mid is not None:
            m = self._make(mid[1], mid[2], 0.0, sh_xy, players, base, inferred=True)
            h = self._make(i, r_same[1], score, sh_xy, players, base)
            out += [m, h]
            self._speed(prev, m)
            self._speed(m, h)
            return [("hit_update", prev), ("hit", m), ("hit", h)]
        if score > prev["score"]:           # same player, stronger candidate: move the hit there
            out[-1] = self._make(i, r_same[1], score, sh_xy, players, base, hit_id=prev["id"])
            changed = [("hit_update", out[-1])]
            if len(out) > 1:
                self._speed(out[-2], out[-1])
                changed.insert(0, ("hit_update", out[-2]))
            return changed
        return []


def detect_hits(sh_xy, players, fps, frame_h, min_gap_s=MIN_GAP_S, rally_gap_s=RALLY_GAP_S):
    """Whole-clip hit detection -> list of hit dicts (frame, slot, rally, inferred, court_xy,
    shuttle_xy, height_m and, when a following hit exists, speed_kmh / avg_kmh / dist_m / flight_s)."""
    score = hit_scores(sh_xy, fps, frame_h)
    seq = HitSequencer(len(players), fps, min_gap_s, rally_gap_s, frame_h=frame_h)
    for i in hit_candidates(score, sh_xy, players, fps, min_gap_s):
        seq.add(i, score[i], sh_xy, players)
    return seq.hits
