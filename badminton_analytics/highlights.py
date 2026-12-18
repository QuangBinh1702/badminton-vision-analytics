"""Replay highlight and match summary: the "TV" moments on top of the analysis.

pick_highlights   which shots deserve a replay (fast, a smash, a rally winner)
highlight_frames  the replay itself: slow motion, a push-in on the hitter, spotlight, ring and
                  shock wave at contact, shuttle trail, big shot label with speed and name
render_highlight  writes that replay as <base>.mp4 plus a poster <base>.jpg
summary_card      end-of-match card: totals, most valuable player, three awards
HighlightRecorder live: keeps the last seconds of the stream and cuts a replay when a rally ends
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import threading
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .events import SHOT_LABELS
from .render import COLORS, _font, fit_name

ACCENT = (40, 200, 255)            # BGR amber: the highlight colour
MIN_TOUCH_SHOTS = 4                 # "softest hands" needs at least this many shots by the player
PRE_S, POST_S = 0.9, 1.1           # real time shown before / after the contact


def shot_score(hit, winners=()):
    """How replay-worthy a shot is: its speed, more for a smash, more if it won the rally."""
    if "speed_kmh" not in hit:
        return 0.0
    return float(hit["speed_kmh"]) * (1.3 if hit.get("shot") == "smash" else 1.0) * (1.15 if hit["id"] in winners else 1.0)


def pick_highlights(hits, landings=(), limit=3, min_gap_frames=90):
    """Best shots first, at most `limit`, not two from the same moment, never a serve, and nothing
    less than half as good as the best."""
    winners = {ld["hit_id"] for ld in landings if ld["call"] == "in"}
    chosen = []
    ranked = sorted((h for h in hits if h.get("shot") != "serve"), key=lambda h: -shot_score(h, winners))
    for h in ranked:
        if shot_score(h, winners) <= 0 or len(chosen) >= limit or shot_score(h, winners) < 0.5 * shot_score(ranked[0], winners):
            break
        if all(abs(h["frame"] - c["frame"]) >= min_gap_frames for c in chosen):
            chosen.append(h)
    return chosen


def best_of_rally(hits, landing=None):
    """The most replay-worthy shot of one rally (its hits, and the landing that ended it), or None.
    A rally earns a replay if it was a real exchange (4 shots or more) or its best shot is a smash."""
    winners = {landing["hit_id"]} if landing and landing["call"] == "in" else set()
    ranked = sorted((h for h in hits if h.get("shot") != "serve" and shot_score(h, winners) > 0),
                    key=lambda h: (-shot_score(h, winners), h["frame"]))
    if not ranked or (len(hits) < 4 and ranked[0].get("shot") != "smash"):
        return None
    return ranked[0]


def rally_highlights(hits, landings=()):
    """One highlight per rally, in order: the best shot over the WHOLE rally, however long it was."""
    ended = {ld["rally"]: ld for ld in landings}
    out = []
    for rally in sorted({h["rally"] for h in hits}):
        best = best_of_rally([h for h in hits if h["rally"] == rally], ended.get(rally))
        if best is not None:
            out.append(best)
    return out


def _ease(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3 - 2 * t)


def _text_layer(size, items, shear=0.0):
    """RGBA layer with texts (xy, text, font, rgb, anchor); shear slants it like a sports caption."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for xy, text, font, rgb, anchor in items:
        d.text(xy, text, font=font, fill=rgb + (255,), anchor=anchor, stroke_width=max(2, font.size // 14), stroke_fill=(0, 0, 0, 255))
    arr = np.array(layer)                               # a copy: callers draw on it
    if shear:
        m = np.float32([[1, -shear, shear * size[1]], [0, 1, 0]])
        arr = cv2.warpAffine(arr, m, size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    return arr


def _blend(img, layer):
    a = layer[..., 3:4].astype(np.float32) / 255.0
    img[:] = (img * (1 - a) + layer[..., 2::-1] * a).astype(np.uint8)


def _speed_lines(ow, oh, focus, rng, count=64):
    """Streaks converging on `focus` from beyond the frame edges (additive white layer, BGR)."""
    img = np.zeros((oh, ow), np.uint8)
    reach = float(np.hypot(ow, oh))
    for _ in range(count):
        a = rng.uniform(0, 2 * np.pi)
        tip, half = reach * rng.uniform(0.26, 0.42), rng.uniform(0.004, 0.013)
        pts = [(focus[0] + tip * np.cos(a), focus[1] + tip * np.sin(a)),
               (focus[0] + reach * np.cos(a - half), focus[1] + reach * np.sin(a - half)),
               (focus[0] + reach * np.cos(a + half), focus[1] + reach * np.sin(a + half))]
        cv2.fillConvexPoly(img, np.int32(pts), int(rng.uniform(110, 255)), cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.merge([img, img, img])


def _wipe(out, p, S):
    """Slanted amber bands crossing the frame, p = 0..1 (the cut into and out of the replay)."""
    oh, ow = out.shape[:2]
    x, lean = (-0.45 + 1.9 * p) * ow, 0.22 * oh
    for off, width, colour in ((0, 0.20, ACCENT), (0.22, 0.03, (20, 16, 10)), (0.27, 0.06, ACCENT)):
        x0, x1 = x - off * ow, x - (off + width) * ow
        cv2.fillConvexPoly(out, np.int32([(x0 + lean, 0), (x0 - lean, oh), (x1 - lean, oh), (x1 + lean, 0)]), colour, cv2.LINE_AA)


def _blend_band(img, layer, y0):
    """Alpha-blend an RGBA band onto the rows of img starting at y0."""
    part = img[y0:y0 + layer.shape[0]]
    a = layer[..., 3:4].astype(np.float32) / 255.0
    part[:] = (part * (1 - a) + layer[..., 2::-1] * a).astype(np.uint8)


def highlight_frames(frames, states, k, hit, name, out_wh, fps, slow=3, labels=None):
    """Yield the replay's output frames.
    frames: consecutive BGR frames around the shot; states: per frame dict(box=hitter box or None,
    shuttle=[x, y] or None); k: index of the contact frame; hit: public hit dict (shot, speed_kmh).

    What happens, in order: slanted bands wipe the replay in; slow motion with a push-in on the
    hitter under a spotlight, motes drifting, a lower third naming the moment and a progress line
    along the bottom; around the contact the hitter leaves a motion echo; at the contact the picture
    punches in and shakes, speed lines converge, two rings burst from the hitter and a shock wave
    from the shuttle, and the shot's name slams in with its speed; the bands wipe it out again."""
    h, w = frames[0].shape[:2]
    ow, oh = out_wh
    S = lambda v: max(1, int(round(v * ow / 1280)))
    label = (labels or SHOT_LABELS).get(hit.get("shot"), "PHA BÓNG HAY")
    speed = f"{hit['speed_kmh']:.0f} km/h" if "speed_kmh" in hit else ""
    band_h, base = S(230), oh - S(230)                                        # the lower third lives in this band
    f_big = _font("Bold", S(92))
    caption = _text_layer((ow, band_h), [
        ((S(54), band_h - S(96)), label, f_big, (255, 200, 40), "ls"),
        ((S(54) + int(f_big.getlength(label)) + S(34), band_h - S(100)), speed, _font("Bold", S(50)), (255, 255, 255), "ls"),
    ], shear=0.18)
    intro = _text_layer((ow, band_h), [((S(60), band_h - S(100)), "KHOẢNH KHẮC ĐẸP NHẤT", _font("SemiBold", S(26)), (235, 240, 250), "ls")])
    third = _text_layer((ow, band_h), [((S(96), band_h - S(34)), name, _font("Bold", S(34)), (255, 255, 255), "ls")])
    cv2.circle(third, (S(70), band_h - S(46)), S(11), COLORS[hit["slot"] % 4] + (255,), -1, cv2.LINE_AA)
    rule = np.zeros((band_h, ow, 4), np.uint8)                                # the double line the names sit on
    cv2.rectangle(rule, (S(54), band_h - S(84)), (int(ow * 0.62), band_h - S(80)), (255, 200, 40, 255), -1)
    cv2.rectangle(rule, (S(54), band_h - S(76)), (int(ow * 0.46), band_h - S(74)), (255, 200, 40, 200), -1)
    badge = np.zeros((S(60), ow, 4), np.uint8)                                # layers are RGBA
    cv2.rectangle(badge, (ow - S(214), S(6)), (ow - S(28), S(50)), (255, 200, 40, 255), -1)
    pil = Image.fromarray(badge)
    ImageDraw.Draw(pil).text((ow - S(121), S(28)), "◀◀ REPLAY", font=_font("Bold", S(24)), fill=(24, 18, 10, 255), anchor="mm")
    badge = np.asarray(pil)

    boxes = [s.get("box") for s in states]
    ref = next((b for b in [boxes[k]] + boxes[k::-1] + boxes[k:] if b is not None), None)
    centre = np.array([w / 2, h / 2]) if ref is None else np.array([(ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2])
    body = 0.2 * h if ref is None else float(ref[3] - ref[1])
    contact = np.asarray(hit["shuttle_xy"], np.float32) if "shuttle_xy" in hit else centre
    n = len(frames)
    reps = [slow * (2 if abs(i - k) <= 2 else 1) + (int(0.35 * fps) if i == k else 0) for i in range(n)]   # slower, then a beat, at contact
    total, t_contact = sum(reps), sum(reps[:k])
    rng = np.random.default_rng(int(hit.get("frame", 0)))

    def camera(i):
        """Crop of the source shown for frame i: pushes in on the hitter, out again at the end."""
        z = 1.0 + 0.6 * min(_ease(i / max(1, 0.5 * k)), _ease((n - 1 - i) / max(1, 0.25 * (n - k))))
        cw_, ch_ = w / z, h / z
        return float(np.clip(centre[0] - cw_ / 2, 0, w - cw_)), float(np.clip(centre[1] - ch_ / 2 - 0.1 * ch_, 0, h - ch_)), ow / cw_

    x0, y0, k_ = camera(k)
    focus = ((centre[0] - x0) * k_, (centre[1] - y0) * k_)                    # where the hitter is on screen at contact
    lines = [_speed_lines(ow, oh, focus, rng) for _ in range(3)]
    motes = rng.random((40, 4))                                               # x, y, drift, size
    gy, gx = np.mgrid[0:oh // 4, 0:ow // 4].astype(np.float32) * 4            # spotlight is computed at quarter size
    trail = deque(maxlen=12)
    out_i = shown = 0
    for i, frame in enumerate(frames):
        box = boxes[i] if boxes[i] is not None else ref
        c = centre if box is None else np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        if states[i].get("shuttle") is not None:
            p = np.asarray(states[i]["shuttle"], np.float32)
            if trail and np.hypot(*(p - trail[-1])) > 0.12 * np.hypot(*frame.shape[1::-1]):
                trail.clear()                                # the track hopped to another shuttle: no line across the hall
            trail.append(p)
        if i >= 2 and abs(i - k) <= 8:                       # motion echo: what moves leaves two fading copies behind
            frame = cv2.addWeighted(cv2.addWeighted(frame, 0.62, frames[i - 1], 0.38, 0), 0.8, frames[i - 2], 0.2, 0)
        x0, y0, k_ = camera(i)
        V = lambda p: (int((p[0] - x0) * k_), int((p[1] - y0) * k_))
        view = cv2.warpAffine(frame, np.float32([[k_, 0, -x0 * k_], [0, k_, -y0 * k_]]), (ow, oh), flags=cv2.INTER_LINEAR)
        # spotlight: away from the hitter the picture goes darker and greyer
        cv_, r = V(c), body * k_
        spot = np.exp(-(((gx - cv_[0]) / (1.6 * r)) ** 2 + ((gy - cv_[1]) / (1.4 * r)) ** 2))
        spot = cv2.resize(spot, (ow, oh), interpolation=cv2.INTER_LINEAR)[..., None]
        grey = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)[..., None]
        view = (view * (0.42 + 0.58 * spot) + grey * (0.16 * (1 - spot))).astype(np.uint8)
        cv2.ellipse(view, cv_, (int(0.62 * r), int(0.72 * r)), 0, 0, 360, ACCENT, max(2, S(4)), cv2.LINE_AA)
        pts = [V(p) for p in trail]
        for j in range(1, len(pts)):
            cv2.line(view, pts[j - 1], pts[j], (255, 255, 255), max(1, int(S(6) * j / len(pts))), cv2.LINE_AA)
        if pts:
            cv2.circle(view, pts[-1], S(7), (255, 255, 255), -1, cv2.LINE_AA)
        for _ in range(reps[i]):
            out = view.copy()
            age = out_i - t_contact                          # output frames since the contact
            if 0 <= age < 16:                                # punch in and shake, dying away
                kick = float(np.exp(-age / 4.5))
                sc, dx, dy = 1 + 0.11 * kick, rng.uniform(-1, 1) * S(9) * kick, rng.uniform(-1, 1) * S(7) * kick
                out = cv2.warpAffine(out, np.float32([[sc, 0, (1 - sc) * cv_[0] + dx], [0, sc, (1 - sc) * cv_[1] + dy]]),
                                     (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if 0 <= age < 24:                                # two rings burst from the hitter, a shock wave from the shuttle
                for delay, colour, width in ((0, ACCENT, 6), (5, (255, 255, 255), 3)):
                    g = 1 - (1 - np.clip((age - delay) / 16.0, 0, 1)) ** 3
                    if age >= delay and g < 1:
                        cv2.ellipse(out, cv_, (int(r * (0.62 + 1.9 * g)), int(r * (0.72 + 1.9 * g))), 0, 0, 360, colour,
                                    max(1, int(S(width) * (1 - g)) + 1), cv2.LINE_AA)
                if age < 14:
                    cv2.circle(out, V(contact), S(18 + 9 * age), (255, 255, 255), max(1, S(5) - age // 3), cv2.LINE_AA)
            if 0 <= age < 18:                                # speed lines rushing at the hitter
                out = cv2.addWeighted(out, 1.0, lines[age % 3], 0.8 * (1 - age / 18.0), 0)
            if 0 <= age < 3:
                out = cv2.addWeighted(out, 1.0, np.full_like(out, 255), 0.28 - 0.09 * age, 0)
            for mx, my, drift, size in motes:                # motes of light drifting up
                y = (my - out_i * (0.0012 + 0.002 * drift)) % 1.0
                cv2.circle(out, (int(mx * ow + 12 * np.sin(out_i * 0.05 + 6 * drift)), int(y * oh)), S(1 + 2 * size),
                           (190, 225, 255), -1, cv2.LINE_AA)
            cv2.rectangle(out, (0, 0), (ow, S(8)), (10, 8, 6), -1)
            cv2.rectangle(out, (0, oh - S(8)), (ow, oh), (10, 8, 6), -1)
            _blend_band(out, badge, S(20))
            draw = _ease(out_i / (0.4 * fps))                # the rule draws itself in from the left, then the name
            if draw < 1:
                part = rule.copy()
                part[:, int(S(54) + draw * ow * 0.62):] = 0
                _blend_band(out, part, base)
            else:
                _blend_band(out, rule, base)
                _blend_band(out, third, base)
            if i >= k - 4:                                   # the shot's name slams in just before contact
                slide = int((1 - _ease(shown / (0.2 * fps))) * S(420))
                layer = caption
                if slide > 0:
                    layer = np.roll(caption, -slide, axis=1)
                    layer[:, -slide:] = 0
                _blend_band(out, layer, base)
                shown += 1
            elif draw >= 1:
                _blend_band(out, intro, base)
            cv2.rectangle(out, (0, oh - S(8)), (int(ow * (out_i + 1) / total), oh - S(3)), ACCENT, -1)      # how far through
            sweep = int(0.3 * fps)
            if out_i < sweep:
                _wipe(out, out_i / sweep, S)
            elif out_i >= total - sweep:
                _wipe(out, (out_i - (total - sweep)) / sweep, S)
            out_i += 1
            yield out


def render_highlight(frames, states, k, hit, name, out_base, fps, width=1280, labels=None, threads=None):
    """Write <out_base>.mp4 (the replay) and <out_base>.jpg (its contact frame). -> dict(video, image)."""
    from .pipeline import finish_video
    h, w = frames[0].shape[:2]
    ow = min(width, w) // 2 * 2
    oh = int(round(h * ow / w / 2)) * 2
    tmp = out_base + "_tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    poster, count, at = None, 0, None
    for out in highlight_frames(frames, states, k, hit, name, (ow, oh), fps, labels=labels):
        vw.write(out)
        count += 1
        if poster is None and count > 3 * k + 8:
            poster = out
    vw.release()
    cv2.imwrite(out_base + ".jpg", poster if poster is not None else out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    finish_video(tmp, out_base + ".mp4", log=lambda m: None, threads=threads)
    return dict(video=out_base + ".mp4", image=out_base + ".jpg")


# ---------------------------------------------------------------------------------------------- summary
def awards(hits, players, names, landings=()):
    """Match awards from the analysis. hits: public hit dicts; players: per slot dict(distance_m);
    landings: the line calls, if any ("in": the hitter's point, "out": the other side's).
    Only what was seen counts: inferred hits are left out, and so are speeds still provisional.
    MVP: most points won (a doubles pair shares the points the other side gives away, each player
    keeps their own winners); without line calls, or on a tie, the player who did most - share of
    the shots, hardest shot, distance covered, each against the best of the match.
    -> dict(mvp=slot, wins, shots, fastest, touch, rows=[(title, name, value, slot)])."""
    n = len(names)
    side = lambda s: 0 if s < max(1, n // 2) else 1
    seen = [h for h in hits if not h.get("inferred")]
    shots = [sum(h["slot"] == s for h in seen) for s in range(n)]
    fastest = [max((float(h["speed_kmh"]) for h in seen if h["slot"] == s and "speed_kmh" in h
                    and not h.get("speed_provisional")), default=0.0) for s in range(n)]
    touch = [sum(h["slot"] == s and h.get("shot") in ("net", "drop") for h in seen) for s in range(n)]
    wins = [0] * n
    for ld in landings:
        if ld.get("call") == "in":
            wins[ld["slot"]] += 1
        elif ld.get("call") == "out":
            for s in range(n):
                if side(s) != side(ld["slot"]):
                    wins[s] += 1
    dist = [float(p["distance_m"]) for p in players]
    part = lambda v: [x / max(v) if max(v) > 0 else 0.0 for x in v]
    did = [a + b + c for a, b, c in zip(part(shots), part(fastest), part(dist))]
    mvp = int(np.argmax([10 * w + d for w, d in zip(wins, did)]))
    runner = int(np.argmax(dist))
    rows = [("CHẠY NHIỀU NHẤT", names[runner], f"{dist[runner]:.0f} m", runner)]
    if max(fastest) > 0:
        hitter = int(np.argmax(fastest))
        rows.append(("CÚ ĐÁNH MẠNH NHẤT", names[hitter], f"{fastest[hitter]:.0f} km/h", hitter))
    able = [s for s in range(n) if shots[s] >= MIN_TOUCH_SHOTS and touch[s] > 0]
    if able:                            # a ratio over two or three shots says nothing
        t = max(able, key=lambda s: (touch[s] / shots[s], touch[s]))
        rows.append(("KHÉO TAY NHẤT", names[t], f"{touch[t]}/{shots[t]} cú bỏ nhỏ", t))
    return dict(mvp=mvp, wins=wins, shots=shots, fastest=fastest, touch=touch, rows=rows)


def public_awards(hits, players, names, landings=()):
    """awards() for the stats file and the API: plain JSON, English keys, values with units."""
    a = awards(hits, players, names, landings)
    m = a["mvp"]
    out = dict(mvp=dict(slot=m, name=names[m], wins=a["wins"][m], shots=a["shots"][m],
                        fastest_kmh=round(a["fastest"][m], 1) or None,
                        distance_m=round(float(players[m]["distance_m"]), 1)))
    keys = {"CHẠY NHIỀU NHẤT": ("most_distance", "m"), "CÚ ĐÁNH MẠNH NHẤT": ("hardest_hit", "km/h"),
            "KHÉO TAY NHẤT": ("best_touch", "net/drop shots")}
    for title, name, value, slot in a["rows"]:
        key, unit = keys[title]
        number = (a["touch"][slot] if key == "best_touch" else
                  round(a["fastest"][slot], 1) if key == "hardest_hit" else round(float(players[slot]["distance_m"]), 1))
        out[key] = dict(slot=slot, name=name, value=number, unit=unit, label=title, text=value)
        if key == "best_touch":
            out[key]["shots"] = a["shots"][slot]
    return out


def summary_card(background, stats, names, thumbs=None):
    """End card on a blurred, darkened frame. stats: the analysis stats dict (hits, players,
    challenges, frames, fps). thumbs: per slot BGR crop of the player, or None."""
    h, w = background.shape[:2]
    S = lambda v: max(1, int(round(v * w / 1280)))
    img = cv2.GaussianBlur(background, (0, 0), S(14))
    img = (img * 0.28 + np.array([38, 26, 16]) * 0.72).astype(np.uint8)
    a = awards(stats["hits"], stats["players"], names, stats.get("challenges", ()))
    rallies = len({hh["rally"] for hh in stats["hits"]})
    texts = [((S(70), S(86)), "TỔNG KẾT", _font("Bold", S(46)), (255, 200, 40), "ls")]
    for i, (num, cap) in enumerate([(len(stats["hits"]), "CÚ ĐÁNH"), (rallies, "LOẠT ĐÁNH"), (f"{stats['frames'] / stats['fps']:.0f}", "GIÂY")]):
        x = S(70) + i * S(170)
        texts += [((x, S(160)), str(num), _font("Bold", S(52)), (255, 255, 255), "ls"),
                  ((x, S(190)), cap, _font("SemiBold", S(17)), (170, 200, 230), "ls")]
    m = a["mvp"]
    cv2.rectangle(img, (S(70), S(236)), (S(520), h - S(70)), (60, 44, 30), -1)
    cv2.rectangle(img, (S(70), S(236)), (S(78), h - S(70)), ACCENT, -1)
    if thumbs and thumbs[m] is not None:
        th = thumbs[m]
        k = min(S(200) / th.shape[1], (h - S(70) - S(236) - S(24)) / th.shape[0])
        k = min(S(150) / th.shape[1], (h - S(70) - S(450) - S(16)) / th.shape[0])
        th = cv2.resize(th, (max(1, int(th.shape[1] * k)), max(1, int(th.shape[0] * k))))
        y0 = h - S(70) - S(12) - th.shape[0]
        img[y0:y0 + th.shape[0], S(100):S(100) + th.shape[1]] = th
    texts += [((S(100), S(300)), "MVP", _font("Bold", S(64)), (255, 200, 40), "ls"),
              ((S(100), S(350)), fit_name(names[m], _font("Bold", S(36)), S(400)), _font("Bold", S(36)), (255, 255, 255), "ls"),
              ((S(100), S(392)), (f"{a['wins'][m]} điểm thắng · " if sum(a["wins"]) else "") + f"{a['shots'][m]} cú đánh", _font("SemiBold", S(19)), (200, 215, 235), "ls"),
              ((S(100), S(422)), f"nhanh nhất {a['fastest'][m]:.0f} km/h", _font("SemiBold", S(19)), (200, 215, 235), "ls")]
    for i, (title, who, value, slot) in enumerate(a["rows"]):
        y = S(236) + i * S(124)
        cv2.rectangle(img, (S(560), y), (w - S(70), y + S(104)), (60, 44, 30), -1)
        cv2.circle(img, (S(592), y + S(72)), S(8), COLORS[slot % 4][::-1], -1, cv2.LINE_AA)
        room = (w - S(96)) - _font("Bold", S(30)).getlength(value) - S(28) - S(612)
        texts += [((S(580), y + S(38)), title, _font("SemiBold", S(18)), (255, 200, 40), "ls"),
                  ((S(612), y + S(82)), fit_name(who, _font("Bold", S(30)), room), _font("Bold", S(30)), (255, 255, 255), "ls"),
                  ((w - S(96), y + S(78)), value, _font("Bold", S(30)), (255, 255, 255), "rs")]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, t, f, rgb, anchor in texts:
        d.text(xy, t, font=f, fill=rgb, anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class HighlightRecorder:
    """Live: cuts a replay of the best shot of every rally, chosen over the whole rally.

        rec = HighlightRecorder(live, "highlights/", on_ready=lambda h: notify(h))
        update = live.push(frame, tag=frame)
        if update: rec.feed(update.tag, update)

    A rally can last a minute; keeping all of it would cost about 8 MB per second of 1080p. So the
    recorder keeps only (a) a short ring of the latest frames, long enough for a shot's speed to
    become final, and (b) the two-second snippets around the best two shots of the rally so far.
    Each time a shot's speed is final it is compared with those: a better one takes its snippet
    out of the ring, a worse one is forgotten along with its frames. When the rally ends (a landing
    is reported, a new rally begins, or the stream ends) the best one is rendered. Memory therefore
    stays at about ten seconds of frames whatever the length of the rally.

    Rendering happens in one low-priority worker process at a time, so that replays never pile up
    on top of the live analysis."""

    def __init__(self, analyzer, out_dir, on_ready=None, ring_s=6.0, jpeg_quality=88):
        self.names, self.fps = analyzer.names, analyzer.fps
        self.out_dir, self.on_ready, self.quality = out_dir, on_ready, jpeg_quality
        os.makedirs(out_dir, exist_ok=True)
        self.pre, self.post = int(PRE_S * self.fps), int(POST_S * self.fps)
        self.ring = deque(maxlen=int(ring_s * self.fps))        # (frame index, jpeg, shuttle, boxes per slot)
        self.hits = {}                                          # this rally's shots, by id (latest version)
        self.kept = {}                                          # hit id -> (snippet items, contact index), at most 2
        self.waiting = []                                       # hit ids whose snippet still lacks its last frames
        self.rally, self.count = None, 0
        self.jobs, self.worker = deque(), None
        self.lock = threading.Lock()

    def feed(self, frame_bgr, update):
        self.feed_encoded(cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1], update)

    def feed_encoded(self, jpeg, update):
        self.ring.append((update.frame_index, jpeg, update.shuttle_xy, [p["box"] for p in update.players]))
        for ev in update.events:
            if ev["type"] in ("hit", "hit_update"):
                if self.rally is not None and ev["rally"] > self.rally and self.hits:
                    self._finish(None)                          # a new rally began without a landing being seen
                self.rally = ev["rally"] if self.rally is None else max(self.rally, ev["rally"])
                if ev["rally"] == self.rally:
                    self.hits[ev["id"]] = ev
                    self._consider(ev)
            elif ev["type"] == "hit_removed":
                self.hits.pop(ev["id"], None)
                self.kept.pop(ev["id"], None)
            elif ev["type"] == "landing":
                self._finish(ev)
        for hit_id in [i for i in self.waiting if i in self.hits and update.frame_index >= self.hits[i]["frame"] + self.post]:
            self.waiting.remove(hit_id)
            self._keep(hit_id)

    # ------------------------------------------------------------------ which frames to hold on to
    def _snippet(self, hit):
        items = [it for it in self.ring if hit["frame"] - self.pre <= it[0] <= hit["frame"] + self.post]
        k = next((i for i, it in enumerate(items) if it[0] == hit["frame"]), None)
        return None if k is None else (items, k)

    def _consider(self, hit):
        """A shot's speed has just become (or changed while) final: is it among the rally's best two?"""
        if hit.get("speed_provisional") or shot_score(hit) <= 0 or hit.get("shot") == "serve":
            self.kept.pop(hit["id"], None)                      # e.g. its speed was withdrawn
            return
        rivals = sorted((shot_score(self.hits[i]) for i in self.kept if i != hit["id"] and i in self.hits), reverse=True)
        if len(rivals) < 2 or shot_score(hit) > rivals[1]:
            if hit["id"] not in self.waiting and hit["id"] not in self.kept:
                self.waiting.append(hit["id"])

    def _keep(self, hit_id):
        snip = self._snippet(self.hits[hit_id])
        if snip is None:
            return
        self.kept[hit_id] = snip
        while len(self.kept) > 2:                               # drop the weakest: its frames are freed with it
            self.kept.pop(min(self.kept, key=lambda i: shot_score(self.hits[i]) if i in self.hits else -1.0))

    # ------------------------------------------------------------------ end of a rally
    def _finish(self, landing):
        hits = [h for h in self.hits.values() if not h.get("speed_provisional")]
        best = best_of_rally(hits, landing)
        if best is not None:
            snip = self.kept.get(best["id"]) or self._snippet(best)   # the last shots are still in the ring
            if snip is not None:
                self.count += 1
                with self.lock:
                    self.jobs.append((dict(best), snip[0], snip[1], self.count))
                    if self.worker is None or not self.worker.is_alive():
                        self.worker = threading.Thread(target=self._work, daemon=True)
                        self.worker.start()
        self.hits, self.kept, self.waiting = {}, {}, []
        if landing is not None:
            self.rally = landing["rally"] + 1 if self.rally is None else max(self.rally, landing["rally"]) + 1

    def _work(self):
        while True:
            with self.lock:
                if not self.jobs:
                    return
                job = self.jobs.popleft()
            self._render(*job)

    def _render(self, hit, items, k, number):
        """Render in a separate process: the effects are a few seconds of pure CPU work, which
        inside this process would slow the live analysis down."""
        base = os.path.join(self.out_dir, f"highlight_{number:02d}")
        job = base + ".job"
        with open(job, "wb") as f:
            pickle.dump(dict(jpegs=[bytes(it[1]) for it in items],
                             states=[dict(box=it[3][hit["slot"]], shuttle=it[2]) for it in items],
                             k=k, hit=hit, name=self.names[hit["slot"]], base=base, fps=self.fps), f)
        done = subprocess.run([sys.executable, "-m", "badminton_analytics.highlights", job], capture_output=True,
                              preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None)   # the analysis comes first
        if os.path.exists(job):
            os.remove(job)
        if done.returncode != 0 or not os.path.exists(base + ".mp4"):
            return
        hit.update(number=number, image=base + ".jpg", video=base + ".mp4")
        if self.on_ready:
            self.on_ready(hit)

    def held_frames(self):
        """How many frames are being kept right now (ring plus snippets, shared ones counted once)."""
        return len({it[0] for it in self.ring} | {it[0] for items, _ in self.kept.values() for it in items})

    def close(self):
        """End of stream: a rally still open gets its replay too; wait for the renders."""
        if self.hits:
            for hit_id in list(self.waiting):
                self._keep(hit_id)
            self._finish(None)
        if self.worker is not None:
            self.worker.join()


if __name__ == "__main__":          # worker for HighlightRecorder: python -m badminton_analytics.highlights JOB
    with open(sys.argv[1], "rb") as _f:
        _job = pickle.load(_f)
    _frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in _job["jpegs"]]
    render_highlight(_frames, _job["states"], _job["k"], _job["hit"], _job["name"], _job["base"], _job["fps"], threads=2)
