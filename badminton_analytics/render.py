"""HUD overlay in the style of the reference clip: name tags, floor ellipses, stats bar,
distance bars and a court minimap.

HUD draws one frame from plain per-frame values; Overlay adds the little state a stream needs
(shuttle trail, hit flash, recent hit spots) and is fed either whole-clip arrays or live updates.
"""
from __future__ import annotations

import os
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .court import LINES, NET_Y, W, L

COLORS = [(231, 76, 60), (52, 152, 219), (155, 89, 182), (241, 196, 15)]  # RGB: red, blue, purple, yellow
COURT_COLOUR = (90, 255, 170)               # RGB of the court lines
FONT_DIR = "/usr/share/fonts/opentype/inter"
BUNDLED_FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "DejaVuSans-Bold.ttf")
LABELS = dict(time="THỜI GIAN", hits="SỐ CÚ ĐÁNH", speed="TỐC ĐỘ CẦU", shot="LOẠI CÚ ĐÁNH",
              distance="THỂ LỰC · QUÃNG ĐƯỜNG (m)", court="BẢN ĐỒ SÂN")


def _font(weight, size, font_path=None):
    """font_path / $BADMINTON_FONT, else Inter if installed, else the bundled DejaVu Sans Bold
    (covers Vietnamese)."""
    for p in [font_path, os.environ.get("BADMINTON_FONT"), os.path.join(FONT_DIR, f"Inter-{weight}.otf"), BUNDLED_FONT]:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _sprite(rgba):
    """RGBA uint8 -> (colour x alpha, 256 - alpha) as uint16: blending it is integer work on its
    own rectangle only, about ten times cheaper than float blending or a round trip through PIL."""
    a = (rgba[..., 3:4].astype(np.uint16) * 256 + 127) // 255
    return rgba[..., 2::-1].astype(np.uint16) * a, 256 - a


def _blit(img, sprite, x, y, alpha=1.0):
    """Blend a sprite onto img with its top-left corner at (x, y), clipped to the picture."""
    add, inv = sprite
    h, w = inv.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    add, inv = add[y0 - y:y1 - y, x0 - x:x1 - x], inv[y0 - y:y1 - y, x0 - x:x1 - x]
    if alpha < 0.996:
        a = int(max(0.0, alpha) * 256)
        add, inv = (add.astype(np.uint32) * a >> 8).astype(np.uint16), 256 - ((256 - inv) * a >> 8)
    roi = img[y0:y1, x0:x1]
    roi[:] = ((roi * inv + add) >> 8).astype(np.uint8)


def fit_name(name, font, max_w):
    """A player's name in at most max_w pixels of this font. Vietnamese names end in the given
    name, so the words before it shrink to initials first (Nguyễn Thị Phương Thảo -> N. T. Phương
    Thảo -> N. T. P. Thảo); only then is the end cut off with an ellipsis."""
    if font.getlength(name) <= max_w:
        return name
    words = name.split()
    for k in range(1, len(words)):
        short = " ".join([w[0] + "." for w in words[:k]] + words[k:])
        if font.getlength(short) <= max_w:
            return short
    if len(words) > 1 and font.getlength(words[-1]) <= max_w:
        return words[-1]                # the given name alone, as players call each other
    short = words[-1] if words else name
    while len(short) > 1 and font.getlength(short + "…") > max_w:
        short = short[:-1]
    return short.rstrip() + "…"


def speed_colour(kmh):
    """RGB accent for a shuttle speed: calm blue, then amber, then hot orange."""
    return (120, 200, 255) if kmh < 120 else (255, 200, 40) if kmh < 250 else (255, 120, 50)


class HUD:
    """wh: size of the frames drawn on. src_wh: size the analysis ran at (boxes, shuttle and court
    are in those pixels) when it differs, e.g. drawing on a downscaled preview.
    total_dist_max: full scale of the distance bars in metres; None grows it with the match.
    labels: override any of LABELS (panel captions)."""

    def __init__(self, wh, court, names, total_dist_max=None, src_wh=None, font_path=None, labels=None):
        self.w, self.h = wh
        self.s = self.w / 1920.0
        self.k = self.w / float((src_wh or wh)[0])   # source pixels -> drawn pixels
        self.court = court
        self.names = names
        self.auto_dmax = total_dist_max is None
        self.dmax = 20.0 if self.auto_dmax else max(total_dist_max, 1.0)
        self.labels = {**LABELS, **(labels or {})}
        _font_ = lambda weight, size: _font(weight, size, font_path)
        S = lambda v: max(1, int(round(v * self.s)))
        self.S = S
        self.f_lbl = _font_("SemiBold", S(17))
        self.f_val = _font_("Bold", S(40))
        self.f_tag = _font_("SemiBold", S(24))
        self.f_row = _font_("Medium", S(22))
        self.f_title = _font_("SemiBold", S(17))
        self.f_shot = _font_("Bold", S(30))
        self.f_num = _font_("Bold", S(36))
        self.f_unit = _font_("SemiBold", S(20))
        self._lines = None                      # the court's lines as pixels, see _court_lines
        self._words = {}                        # rendered effect words, by (text, height)
        self._sprites = {}                      # panels, texts and speed tags, drawn once and reused
        # floor ellipse polygons are recomputed per frame from the court position
        self.ell_pts = np.stack([np.cos(np.linspace(0, 2 * np.pi, 40)), np.sin(np.linspace(0, 2 * np.pi, 40))], 1)

    # -------------------------------------------------------------- primitives
    def _cached(self, key, make):
        sp = self._sprites.get(key)
        if sp is None:
            if len(self._sprites) > 1500:       # clock and distance texts come and go: start over now and then
                self._sprites.clear()
            sp = self._sprites[key] = make()
        return sp

    def _panel_rgba(self, w, h, alpha, radius):
        """A translucent dark rounded panel with a thin light border, as RGBA."""
        r = min(self.S(radius), w // 2, h // 2)
        mask = np.zeros((h, w), np.uint8)
        cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
        cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
        for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        rgba = np.zeros((h + 1, w + 1, 4), np.uint8)
        rgba[:h, :w, :3] = (18, 28, 40)                                    # dark navy
        rgba[:h, :w, 3] = (mask * alpha).astype(np.uint8)
        edge = (110, 150, 180, 255)
        for p, q in [((r, 0), (w - r, 0)), ((r, h), (w - r, h)), ((0, r), (0, h - r)), ((w, r), (w, h - r))]:
            cv2.line(rgba, p, q, edge, 1, cv2.LINE_AA)
        for (cx, cy), st in [((r, r), 180), ((w - r, r), 270), ((w - r, h - r), 0), ((r, h - r), 90)]:
            cv2.ellipse(rgba, (cx, cy), (r, r), st, 0, 90, edge, 1, cv2.LINE_AA)
        return rgba

    def _panel(self, img, x1, y1, x2, y2, alpha=0.62, radius=14, fade=1.0):
        w, h = x2 - x1, y2 - y1
        if w > 2 and h > 2:
            _blit(img, self._cached(("panel", w, h, alpha, radius), lambda: _sprite(self._panel_rgba(w, h, alpha, radius))), x1, y1, fade)

    def _text(self, img, xy, text, font, rgb, anchor="la", fade=1.0):
        """Draw text through a cached sprite (PIL rendering, so Vietnamese diacritics are right)."""
        if not text:
            return
        key = ("text", text, id(font), rgb, anchor)
        hit = self._sprites.get(key)
        if hit is None:
            x0, y0, x1, y1 = font.getbbox(text, anchor=anchor)
            x0, y0, x1, y1 = int(np.floor(x0)) - 1, int(np.floor(y0)) - 1, int(np.ceil(x1)) + 1, int(np.ceil(y1)) + 1
            m = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
            ImageDraw.Draw(m).text((-x0, -y0), text, font=font, fill=255, anchor=anchor)
            a = (np.asarray(m, np.uint16)[..., None] * 256 + 127) // 255
            hit = self._cached(key, lambda: ((np.uint16(rgb[::-1]) * a, 256 - a), x0, y0))
        sp, x0, y0 = hit
        _blit(img, sp, int(xy[0]) + x0, int(xy[1]) + y0, fade)

    def _speed_tag(self, img, shuttle, anchor, kmh, fade, avoid=()):
        """The shot's speed riding along with the shuttle: a small pill joined to it by a hair
        line. shuttle / anchor: the shuttle and the pill's centre, in drawn pixels. avoid: boxes
        (x1, y1, x2, y2) it must not cover - the name tags; it slips under or over them."""
        S = self.S
        value, colour = f"{kmh:.0f}", speed_colour(kmh)
        key = ("speed", value, colour)

        def make():
            wn, wu = int(self.f_num.getlength(value)), int(self.f_unit.getlength("km/h"))
            w, h = S(20) + wn + S(8) + wu + S(18), S(52)
            rgba = self._panel_rgba(w, h, 0.88, 26)
            cv2.rectangle(rgba, (S(8), S(13)), (S(12), h - S(13)), colour + (255,), -1)           # accent bar
            pil = Image.fromarray(rgba)
            d = ImageDraw.Draw(pil)
            d.text((S(20), h // 2 - S(1)), value, font=self.f_num, fill=(255, 255, 255, 255), anchor="lm")
            d.text((S(20) + wn + S(8), h // 2 + S(4)), "km/h", font=self.f_unit, fill=colour + (255,), anchor="lm")
            return _sprite(np.asarray(pil))

        sp = self._cached(key, make)
        h, w = sp[1].shape[:2]
        x, y = int(anchor[0] - w / 2), int(anchor[1] - h / 2)
        for ax1, ay1, ax2, ay2 in avoid:
            if x < ax2 and x + w > ax1 and y < ay2 + S(4) and y + h > ay1 - S(4):
                y = ay2 + S(8) if ay2 + S(8) + h < self.h else ay1 - S(8) - h
        x, y = min(max(x, S(6)), self.w - w - S(6)), min(max(y, S(6)), self.h - h - S(6))
        # hair line from the shuttle to the nearest point of the pill
        near = (min(max(int(shuttle[0]), x + S(10)), x + w - S(10)), y + h if shuttle[1] > y + h else y if shuttle[1] < y else y + h // 2)
        if fade > 0.5 and np.hypot(near[0] - shuttle[0], near[1] - shuttle[1]) > S(14):
            cv2.line(img, (int(shuttle[0]), int(shuttle[1])), near, colour[::-1], max(1, S(2)), cv2.LINE_AA)
        _blit(img, sp, x, y, fade)

    def _burst(self, img, cxy, box, text, t):
        """One frame of a shot effect, t = 0..1 through its life. Everything on the floor is drawn in
        court metres and projected, so it lies on the court like the players' rings."""
        S, k = self.S, self.k
        grow = 1 - (1 - min(1.0, t / 0.55)) ** 3                 # fast out, then settling
        fade = 1.0 if t < 0.6 else max(0.0, (1 - t) / 0.4)
        amber = (40, 190, 255)
        reach = (self.court.to_image(cxy + 2.3 * self.ell_pts) * k).astype(np.int32)        # everything stays inside this
        x0, y0 = np.maximum(reach.min(0) - S(8), 0)
        x1_, y1_ = np.minimum(reach.max(0) + S(8), [self.w, self.h])
        if x1_ <= x0 or y1_ <= y0:
            return
        P = lambda pts: (self.court.to_image(pts) * k).astype(np.int32) - [x0, y0]
        img_all, img = img, img[y0:y1_, x0:x1_]                 # floor effects are blended on their rectangle only
        layer = img.copy()
        cv2.polylines(layer, [P(cxy + 0.5 * self.ell_pts)], True, amber, S(5), cv2.LINE_AA)       # the hitter's own ring
        for delay, width in ((0.0, 5), (0.18, 3)):                                               # two rings spreading out
            g = 1 - (1 - np.clip((t - delay) / 0.55, 0, 1)) ** 3
            if g > 0:
                cv2.polylines(layer, [P(cxy + (0.5 + 1.5 * g) * self.ell_pts)], True, amber if delay == 0 else (255, 255, 255), S(width), cv2.LINE_AA)
        for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):                                  # rays along the floor
            d = np.array([np.cos(a), np.sin(a)])
            p = P([cxy + (0.65 + 0.9 * grow) * d, cxy + (0.65 + 0.9 * grow + 0.45 * (1 - grow) + 0.12) * d])
            cv2.line(layer, tuple(p[0]), tuple(p[1]), (255, 255, 255), S(3), cv2.LINE_AA)
        cv2.addWeighted(layer, 0.9 * fade, img, 1 - 0.9 * fade, 0, dst=img)
        img = img_all
        # the word, popping up at the feet: big at first, then settling
        x1, y1, x2, y2 = np.asarray(box, np.float64) * k
        height = max(S(34), int(0.42 * (y2 - y1)))
        key = (text, height)
        if key not in self._words:
            font = _font("Bold", height)
            wdt = int(font.getlength(text)) + height
            pil = Image.new("RGBA", (wdt, int(height * 1.5)), (0, 0, 0, 0))
            ImageDraw.Draw(pil).text((wdt // 2, int(height * 0.75)), text, font=font, fill=(255, 200, 40, 255), anchor="mm",
                                     stroke_width=max(2, height // 10), stroke_fill=(20, 14, 6, 255))
            arr = np.asarray(pil)
            self._words[key] = cv2.warpAffine(arr, np.float32([[1, -0.2, 0.2 * arr.shape[0]], [0, 1, 0]]), (wdt, arr.shape[0]),
                                              borderValue=(0, 0, 0, 0))
        word = self._words[key]
        pop = 1.0 + 0.3 * max(0.0, 1 - t / 0.18)
        word = cv2.resize(word, None, fx=pop, fy=pop, interpolation=cv2.INTER_LINEAR) if pop > 1.01 else word
        wh_, ww_ = word.shape[:2]
        cx, cy = int((x1 + x2) / 2), int(y2 + 0.35 * height)
        xa, ya = max(0, cx - ww_ // 2), max(0, cy - wh_ // 2)
        xb, yb = min(self.w, xa + ww_), min(self.h, ya + wh_)
        if xb > xa and yb > ya:
            part = word[:yb - ya, :xb - xa]
            a = part[..., 3:4].astype(np.float32) / 255.0 * fade
            img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - a) + part[..., 2::-1] * a).astype(np.uint8)

    def _behind(self, xs, ys, boxes):
        """Which of these points a player stands in front of (boxes a little narrowed: a body is)."""
        hidden = np.zeros(len(xs), bool)
        for x1, y1, x2, y2 in boxes:
            m = 0.15 * (x2 - x1)
            hidden |= (xs > x1 + m) & (xs < x2 - m) & (ys > y1) & (ys < y2)
        return hidden

    def _court_lines(self, img, boxes):
        """The court as the analysis sees it, drawn over its painted lines (behind the players). The
        pixels are worked out once per court, then only those few thousand are blended."""
        if self._lines is None or self._lines[0] is not self.court:
            mask = np.zeros((self.h, self.w), np.uint8)
            for a, b in LINES:
                p = np.clip(self.court.to_image([a, b]) * self.k, -20000, 20000).round().astype(int)
                cv2.line(mask, tuple(map(int, p[0])), tuple(map(int, p[1])), 255, self.S(3), cv2.LINE_AA)
            ys, xs = np.nonzero(mask)
            a = (mask[ys, xs].astype(np.uint16) * 170 // 255)[:, None]       # 2/3 opaque
            self._lines = (self.court, ys, xs, np.uint16(COURT_COLOUR[::-1]) * a, 256 - a)
        _, ys, xs, add, inv = self._lines
        keep = ~self._behind(xs, ys, boxes)
        ys, xs = ys[keep], xs[keep]
        img[ys, xs] = ((img[ys, xs] * inv[keep] + add[keep]) >> 8).astype(np.uint8)

    # -------------------------------------------------------------- frame
    def draw(self, frame, t_s, n_hits, speed_kmh, players, shuttle_trail=(), hit_flash=None, hit_spots=(),
             banner=None, shot=None, tag_note=None, effects=(), speed_tag=None):
        """players: one dict per slot with valid (bool), court_xy (metres), box (x1, y1, x2, y2 in
        source pixels) and distance_m (metres so far). shuttle_trail: recent positions (None = unseen),
        newest last. hit_flash: ((x, y), age in frames) or None. hit_spots: court positions.
        banner: (headline, detail, BGR colour, (x, y) to mark or None) shown under the stats panel.
        shot: label of the latest shot for the stats panel. tag_note: (slot, text) added to that
        player's name tag (the shot just played).
        effects: live shot effects in progress, dicts with slot, text, t (0..1 through their life):
        a burst on the floor under that player - rings and rays spreading over the court, the
        player's own ring and the shuttle trail turning amber, and the word popping up at the feet.
        speed_tag: (shuttle xy, tag centre xy, km/h, opacity 0..1) in source pixels - the shot's
        speed shown next to the shuttle - or None."""
        S, k = self.S, self.k
        img = frame
        texts = []  # (xy, text, font, rgb, anchor)
        shuttle_trail = [None if p is None else np.asarray(p, np.float64) * k for p in shuttle_trail]
        if self.auto_dmax and players:
            self.dmax = max(self.dmax, 1.15 * max(float(pl["distance_m"]) for pl in players))

        # --- court lines, floor ellipses + shuttle trail (OpenCV)
        boxes = [np.asarray(pl["box"], np.float64) * k if pl["valid"] else None for pl in players]
        if not getattr(self.court, "hidden", False):
            self._court_lines(img, [b for b in boxes if b is not None])
        for i, pl in enumerate(players):
            if not pl["valid"]:
                continue
            ring = (self.court.to_image(np.asarray(pl["court_xy"]) + 0.45 * self.ell_pts) * k).astype(np.int32)
            col = COLORS[i % 4][::-1]
            nearer = [b for j, b in enumerate(boxes) if j != i and b is not None and b[3] > boxes[i][3]]
            hidden = self._behind(ring[:, 0], ring[:, 1], nearer)
            if not hidden.any():
                cv2.polylines(img, [ring], True, col, S(3), cv2.LINE_AA)
            else:                                           # a player closer to the camera stands in front of it
                for a in np.nonzero(~hidden & ~np.roll(hidden, -1))[0]:
                    b = (a + 1) % len(ring)
                    cv2.line(img, tuple(map(int, ring[a])), tuple(map(int, ring[b])), col, S(3), cv2.LINE_AA)
        hot = False
        for fx in effects:
            pl = players[fx["slot"]] if fx["slot"] < len(players) else None
            if pl is None or not pl["valid"]:
                continue
            self._burst(img, np.asarray(pl["court_xy"], np.float64), pl["box"], fx["text"], fx["t"])
            hot = hot or fx["t"] < 0.6
        trail_col = (40, 190, 255) if hot else (40, 230, 255)
        if len(shuttle_trail) > 1:
            for j in range(1, len(shuttle_trail)):
                a, b = shuttle_trail[j - 1], shuttle_trail[j]
                if a is None or b is None or np.hypot(*(b - a)) > 0.12 * np.hypot(self.w, self.h):
                    continue                                # unseen, or the track hopped to another shuttle
                th = max(1, int(S(5) * j / len(shuttle_trail)))
                if hot:                                     # a struck-hard trail: wide amber glow under a white core
                    cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), trail_col, th + S(6), cv2.LINE_AA)
                    cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 255), max(1, th // 2), cv2.LINE_AA)
                    continue
                cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (40, 230, 255), th, cv2.LINE_AA)
        if shuttle_trail and shuttle_trail[-1] is not None:
            cv2.circle(img, tuple(np.int32(shuttle_trail[-1])), S(7), (40, 230, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.int32(shuttle_trail[-1])), S(9), (255, 255, 255), S(2), cv2.LINE_AA)
        if hit_flash is not None:
            (hx, hy), age = hit_flash
            rr = S(14 + 5 * age)
            cv2.circle(img, (int(hx * k), int(hy * k)), rr, (255, 255, 255), S(3), cv2.LINE_AA)

        # --- name tags
        tag_boxes = []
        near_first = sorted((i for i in range(len(players)) if players[i]["valid"]), key=lambda i: -boxes[i][3])
        for i in near_first:                                # the nearest player's tag keeps its place
            x1, y1, x2, y2 = boxes[i]
            cx = (x1 + x2) / 2
            name = self.names[i] if i < len(self.names) else f"P{i + 1}"
            name = fit_name(name, self.f_tag, S(230))           # four long names stacked would cover the far court
            if tag_note is not None and tag_note[0] == i:
                name = f"{name} · {tag_note[1]}"
            tw = self.f_tag.getlength(name)
            bw, bh = int(tw + S(22)), S(38)
            tx1, ty1 = int(cx - bw / 2), int(y1 - S(18) - bh)
            for _ in range(len(tag_boxes)):                 # two tags never cover each other: the other one goes on top
                hit = next((b for b in tag_boxes if tx1 < b[2] + S(3) and tx1 + bw + S(3) > b[0]
                            and ty1 < b[3] + S(3) and ty1 + bh + S(3) > b[1]), None)
                if hit is None:
                    break
                ty1 = hit[1] - bh - S(5)
            ty1 = max(0, ty1)
            tag_boxes.append((tx1, ty1, tx1 + bw, ty1 + bh, i, name, (int(cx), int(y1))))
        for tx1, ty1, tx2, ty2, i, name, (cx, top) in tag_boxes:
            cv2.line(img, (cx, ty2), (cx, top - S(2)), (255, 255, 255), S(2), cv2.LINE_AA)
            self._panel(img, max(0, tx1), ty1, min(self.w - 1, tx2), ty2, alpha=0.78, radius=8)
            cv2.rectangle(img, (max(0, tx1) + S(4), ty2 - S(4)), (min(self.w - 1, tx2) - S(4), ty2 - S(2)), COLORS[i % 4][::-1], -1)
            texts.append(((cx, (ty1 + ty2) // 2 - S(1)), name, self.f_tag, (255, 255, 255), "mm"))

        if speed_tag is not None and speed_tag[3] > 0.02:                # above the name tags: it is the newest information
            self._speed_tag(img, np.asarray(speed_tag[0]) * k, np.asarray(speed_tag[1]) * k, speed_tag[2], speed_tag[3],
                            [b[:4] for b in tag_boxes])

        # --- top stats panel
        pw, ph = S(1080), S(108)
        px1, py1 = (self.w - pw) // 2, S(18)
        self._panel(img, px1, py1, px1 + pw, py1 + ph)
        cols = [(self.labels["time"], f"{int(t_s // 60):02d}:{t_s % 60:04.1f}"), (self.labels["hits"], str(n_hits)),
                (self.labels["shot"], shot or "—"),
                (self.labels["speed"], "—" if speed_kmh is None else f"{speed_kmh:.0f} km/h")]
        cw = pw // 4
        for i, (lbl, val) in enumerate(cols):
            x = px1 + i * cw + S(26)
            texts.append(((x, py1 + S(16)), lbl, self.f_lbl, (170, 200, 230), "la"))
            shot_col = lbl == self.labels["shot"] and val != "—"
            texts.append(((x, py1 + S(48 if shot_col else 42)), val, self.f_shot if shot_col else self.f_val,
                          (255, 200, 40) if shot_col else (255, 255, 255), "la"))
            if i:
                cv2.line(img, (px1 + i * cw, py1 + S(18)), (px1 + i * cw, py1 + ph - S(18)), (150, 120, 90), 1, cv2.LINE_AA)

        if banner is not None:
            head, detail, colour, mark = banner
            bw2 = int(max(self.f_tag.getlength(detail) + S(170), S(420)))
            qx, qy = (self.w - bw2) // 2, py1 + ph + S(12)
            self._panel(img, qx, qy, qx + bw2, qy + S(64), alpha=0.82)
            cv2.rectangle(img, (qx + S(6), qy + S(8)), (qx + S(12), qy + S(56)), colour, -1)
            texts.append(((qx + S(26), qy + S(32)), head, self.f_val, colour[::-1], "lm"))
            texts.append(((qx + S(150), qy + S(33)), detail, self.f_tag, (255, 255, 255), "lm"))
            if mark is not None:
                cv2.circle(img, (int(mark[0] * k), int(mark[1] * k)), S(18), colour, S(3), cv2.LINE_AA)

        # --- distance panel (bottom-left): the bars start after the longest name, which is shortened
        # if need be (see fit_name), and the panel widens up to a limit to give them room
        n = len(players)
        key = tuple(self.names)
        if getattr(self, "_row_names", (None,))[0] != key:
            shown = [fit_name(nm, self.f_row, S(300)) for nm in self.names]
            self._row_names = (key, shown, max([self.f_row.getlength(nm) for nm in shown] + [S(120)]))
        _, shown, name_w = self._row_names
        bar_x = S(46) + int(name_w) + S(16)
        bw_, bh_ = max(S(520), bar_x + S(130) + S(90)), S(70) + n * S(44)
        bx1, by1 = S(20), self.h - bh_ - S(20)
        self._panel(img, bx1, by1, bx1 + bw_, by1 + bh_)
        texts.append(((bx1 + S(20), by1 + S(16)), self.labels["distance"], self.f_title, (170, 200, 230), "la"))
        for i, pl in enumerate(players):
            y = by1 + S(58) + i * S(44)
            col = COLORS[i % 4]
            cv2.circle(img, (bx1 + S(28), y + S(12)), S(8), col[::-1], -1, cv2.LINE_AA)
            name = shown[i] if i < len(shown) else f"P{i + 1}"
            texts.append(((bx1 + S(46), y), name, self.f_row, (255, 255, 255), "la"))
            d = float(pl["distance_m"])
            x0, x1_ = bx1 + bar_x, bx1 + bw_ - S(90)
            cv2.rectangle(img, (x0, y + S(5)), (x1_, y + S(19)), (90, 70, 55), -1)
            fill = int(x0 + (x1_ - x0) * min(1.0, d / self.dmax))
            cv2.rectangle(img, (x0, y + S(5)), (max(x0 + 1, fill), y + S(19)), col[::-1], -1)
            texts.append(((bx1 + bw_ - S(20), y), f"{d:.1f}", self.f_row, (255, 255, 255), "ra"))

        # --- minimap (bottom-right), court drawn landscape: long axis horizontal
        mw, mh = S(430), S(250)
        mx1, my1 = self.w - mw - S(20), self.h - mh - S(20)
        self._panel(img, mx1, my1, mx1 + mw, my1 + mh)
        texts.append(((mx1 + S(20), my1 + S(14)), self.labels["court"], self.f_title, (170, 200, 230), "la"))
        cx0, cy0 = mx1 + S(28), my1 + S(52)
        cwid, chei = mw - S(56), mh - S(76)
        sc = min(cwid / L, chei / W)
        ox = cx0 + (cwid - L * sc) / 2
        oy = cy0 + (chei - W * sc) / 2
        m2p = lambda p: (int(ox + p[1] * sc), int(oy + p[0] * sc))   # court (x across, y along) -> map
        for a, b in LINES:
            cv2.line(img, m2p(a), m2p(b), (235, 235, 235), 1, cv2.LINE_AA)
        cv2.line(img, m2p((-0.3, NET_Y)), m2p((W + 0.3, NET_Y)), (255, 255, 255), S(3), cv2.LINE_AA)
        for hs in hit_spots:
            cv2.circle(img, m2p(hs), S(3), (40, 230, 255), -1, cv2.LINE_AA)
        for i, pl in enumerate(players):
            if not pl["valid"]:
                continue
            p = m2p(np.clip(pl["court_xy"], [-1, -1], [W + 1, L + 1]))
            cv2.circle(img, p, S(8), COLORS[i % 4][::-1], -1, cv2.LINE_AA)
            cv2.circle(img, p, S(8), (255, 255, 255), S(2), cv2.LINE_AA)

        # --- text pass (PIL-rendered sprites: Vietnamese diacritics are right, and nothing is rendered twice)
        for xy, t, f, rgb, anchor in texts:
            self._text(img, xy, t, f, rgb, anchor)
        return img


class Overlay:
    """Per-stream drawing state on top of a HUD. Call draw() once per frame, in order."""

    def __init__(self, hud: HUD, fps: float):
        self.hud = hud
        self.court = hud.court              # the first scene's court; later scenes hang off it (Court.at)
        self.trail = deque(maxlen=max(4, int(fps * 0.25)) + 1)
        self.spots = deque(maxlen=12)
        self.flash = None
        self.banner, self._banner_left = None, 0
        self.shot, self.note, self._note_left = None, None, 0
        self.fx = []                            # shot effects in progress: [slot, text, age in frames]
        self._fx_frames = max(8, int(fps * 0.9))
        self._note_frames = int(fps * 1.5)
        self._speed = None                      # value on screen, eased towards the latest one
        self._ease = min(1.0, 7.0 / fps)        # settles in about 0.4 s
        self._banner_frames = int(fps * 3)
        self.fps = fps
        self._tag_pos, self._tag_alpha = None, 0.0      # the speed tag riding with the shuttle
        self._tag_age, self._tag_target, self._unseen = 10 ** 6, None, 10 ** 6
        self._tag_val = 0.0                             # number on the tag: counts up quickly to the shot's speed
        self._last_seen = None

    def draw(self, frame, frame_index, t_s, players, shuttle_xy, new_hits=(), n_hits=0, speed_kmh=None, banner=None,
             shot=None):
        """new_hits: hit dicts first reported with this frame (court_xy, shuttle_xy, frame).
        banner: a line call to show for the next 3 s, see HUD.draw.
        shot: (slot, label[, kind]) of a shot whose type has just become known: goes on the stats
        panel and, for 1.5 s, on that player's name tag. A "smash" also sets off the floor burst
        under the player (see HUD.draw, effects)."""
        self.fx = [[s, text, age + 1] for s, text, age in self.fx if age + 1 < self._fx_frames]
        if shot is not None and len(shot) > 2 and shot[2] == "smash":
            self.fx.append([shot[0], "SMASH!", 0])
        if shot is not None:
            self.shot, self.note, self._note_left = shot[1], shot, self._note_frames
        elif self._note_left:
            self._note_left -= 1
            if not self._note_left:
                self.note = None
        if banner is not None:
            self.banner, self._banner_left = banner, self._banner_frames
        elif self._banner_left:
            self._banner_left -= 1
            if not self._banner_left:
                self.banner = None
        seen = shuttle_xy is not None and not np.isnan(shuttle_xy[0])
        self.trail.append(np.asarray(shuttle_xy, np.float64) if seen else None)
        flashed = False
        for h in new_hits:
            self.spots.append(np.asarray(h["court_xy"], np.float64))
            if h["frame"] == frame_index:           # hits reported late (inferred) get no flash
                self.flash, flashed = (tuple(h["shuttle_xy"]), 0), True
        if not flashed and self.flash is not None:
            self.flash = (self.flash[0], self.flash[1] + 1) if self.flash[1] < 6 else None
        if speed_kmh is None or self._speed is None or abs(speed_kmh - self._speed) < 1.0:
            self._speed = speed_kmh
        else:
            self._speed += (speed_kmh - self._speed) * self._ease
        self.hud.court = self.court.at(frame_index)
        tag = self._speed_tag(shuttle_xy if seen else None, speed_kmh, bool(new_hits))
        # while the tag counts up to a new speed, the stats bar shows the same number, not a second one
        bar = self._tag_val if tag is not None and speed_kmh is not None and self._tag_target == speed_kmh else self._speed
        return self.hud.draw(frame, t_s, n_hits, bar, players, list(self.trail), self.flash, list(self.spots),
                             self.banner, self.shot, self.note,
                             [dict(slot=s, text=text, t=age / self._fx_frames) for s, text, age in self.fx], tag)

    def _speed_tag(self, shuttle_xy, speed_kmh, new_hit):
        """Where the speed tag is this frame and how opaque. It appears when a shot's speed
        arrives, glides after the shuttle (a little behind, so it reads as attached without
        shaking with every tracking wobble), keeps to the side with room, and fades once the
        shot is 1.8 s old or the shuttle has been out of sight for a moment."""
        fps, hud = self.fps, self.hud
        self._tag_age += 1
        if new_hit:
            self._tag_age = 10 ** 6                      # the old number does not ride on the new shot
        if speed_kmh is not None and speed_kmh != self._tag_target:
            if self._tag_age > 0.5 * fps:                # a new shot (not a correction of this one): count up afresh
                self._tag_val = 0.6 * speed_kmh
            self._tag_target, self._tag_age = speed_kmh, 0
        if self._tag_target is not None:
            gap = self._tag_target - self._tag_val
            self._tag_val = self._tag_target if abs(gap) < 1.0 else self._tag_val + gap * min(1.0, 14.0 / fps)
        self._unseen = 0 if shuttle_xy is not None else self._unseen + 1
        if shuttle_xy is not None:
            self._last_seen = np.asarray(shuttle_xy, np.float64)
        show = self._speed is not None and self._tag_age < 1.8 * fps and self._unseen < 0.2 * fps
        self._tag_alpha = min(1.0, self._tag_alpha + 7.0 / fps) if show else max(0.0, self._tag_alpha - 5.0 / fps)
        if self._last_seen is None or self._speed is None or (self._tag_alpha <= 0 and not show):
            self._tag_pos = None
            return None
        u = 1.0 / hud.k                                  # one drawn pixel, in source pixels
        sx, sy = self._last_seen
        right = sx < (hud.w - hud.S(190)) * u            # room for the pill on the right?
        below = sy < hud.S(210) * u                      # under the stats panel: hang below the shuttle instead
        goal = np.array([sx + (1 if right else -1) * hud.S(92) * u, sy + (1 if below else -1) * hud.S(54) * u])
        if self._tag_pos is None:
            self._tag_pos = goal
        else:                                            # glide; the further behind, the harder it pulls (a smash is not outrun)
            gap = goal - self._tag_pos
            pull = min(1.0, (14.0 + 30.0 * min(1.0, float(np.hypot(*gap)) / (hud.S(260) * u))) / fps)
            self._tag_pos = self._tag_pos + gap * pull
        return (self._last_seen, self._tag_pos, self._tag_val, self._tag_alpha)
