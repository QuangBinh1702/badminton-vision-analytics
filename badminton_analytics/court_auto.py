"""General court detection for any camera position (corner, side, low club cameras).

The broadcast detector in court.py assumes a camera behind one baseline. This one does not:
1. paint masks (white, coloured, dark lines on a wooden floor) of the median of a few frames;
2. straight lines (Hough, merged), split into the two families of parallel floor lines by their
   vanishing points;
3. every pair of lines of one family x every pair of the other, assigned to every pair of court
   lines they could be (sidelines / baselines / service lines), gives a homography; each is scored by
   how many points of the projected court model fall on painted pixels;
4. the best few are refined by chamfer matching (Nelder-Mead on the 8 homography parameters with a
   shrinking distance cap), so a hypothesis that is a little off snaps onto the lines;
5. among courts that fit about equally well (a hall full of identical courts) the one the players
   stand on wins (feet points from the person detector, optional).
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy.optimize import minimize

from .court import CORNERS, LINES, NET_Y, SHORT, SINGLES, LONG_D, W, L, Court, line_mask

X_LINES = (0.0, SINGLES, W - SINGLES, W)
Y_LINES = (0.0, LONG_D, NET_Y - SHORT, NET_Y + SHORT, L - LONG_D, L)
_T = np.linspace(0, 1, 50)[:, None]
MODEL_PTS = np.concatenate([np.float64(a) * (1 - _T) + np.float64(b) * _T for a, b in LINES])
WORK_W = 960


def floor_region(bg):
    """Pixels of the floor: the colour that dominates the bottom of the picture, grown into one region
    (lines and shuttles on it included). Walls, banners, windows and ceiling are left out."""
    h, w = bg.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bg, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[int(h * 0.7):].reshape(-1, 3), 0)
    d = np.linalg.norm((lab - ref) * [0.25, 1.0, 1.0], axis=-1)
    near = (d < 14).astype(np.uint8)
    k = max(5, w // 120) | 1
    near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(near)
    if n <= 1:
        return np.ones((h, w), bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    reg = (lab_cc == big).astype(np.uint8)
    # fill the holes (painted lines, things lying on the floor): what the outside cannot reach
    pad = np.pad(reg, 1)
    flood = pad.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood[1:-1, 1:-1] == 0)
    floor = (reg > 0) | holes
    return cv2.dilate(floor.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def paint_masks(bg):
    """{name: uint8 mask} of thin painted lines on the floor. 'paint': anything thin that differs from
    the floor around it (white, yellow, red or dark lines alike); 'yellow'/'white': the classic masks."""
    h, w = bg.shape[:2]
    floor = floor_region(bg)
    lab8 = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)
    k = max(9, int(round(w / 45)) | 1)
    loc = np.stack([cv2.medianBlur(lab8[..., i], k) for i in range(3)], -1).astype(np.float32)
    d = np.linalg.norm((lab8.astype(np.float32) - loc) * [1.0, 1.5, 1.5], axis=-1)
    m = (d > 20).astype(np.uint8) * 255
    blobs = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    paint = cv2.subtract(m, cv2.dilate(blobs, np.ones((5, 5), np.uint8)))
    out = {"paint": paint, "yellow": line_mask(bg, colored=True), "white": line_mask(bg)}
    for name in out:
        out[name] = np.where(floor, out[name], 0).astype(np.uint8)
    return out


def _lines(mask, max_lines=24):
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask, 1, np.pi / 720, 40, minLineLength=w // 25, maxLineGap=w // 60)
    if segs is None:
        return []
    items = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float64):
        th = np.arctan2(y2 - y1, x2 - x1) % np.pi
        n = np.array([-np.sin(th), np.cos(th)])
        items.append((np.hypot(x2 - x1, y2 - y1), th, n @ [x1, y1], (x1, y1, x2, y2)))
    items.sort(key=lambda t: -t[0])
    groups = []
    for ln, th, rho, seg in items:
        for g in groups:
            dth = abs(g["th"] - th)
            dth = min(dth, np.pi - dth)
            if dth < np.radians(2.0):
                n = np.array([-np.sin(g["th"]), np.cos(g["th"])])
                mid = np.array([(seg[0] + seg[2]) / 2, (seg[1] + seg[3]) / 2])
                if abs(n @ mid - g["rho"]) < w * 0.005:
                    g["len"] += ln
                    g["pts"] += [seg[:2], seg[2:]]
                    break
        else:
            groups.append({"th": th, "rho": rho, "len": ln, "pts": [seg[:2], seg[2:]]})
    out = []
    for g in groups:
        p = np.float32(g["pts"])
        vx, vy, x0, y0 = cv2.fitLine(p, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        hl = np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0])          # homogeneous line
        out.append({"h": hl / np.linalg.norm(hl[:2]), "len": g["len"], "dir": np.array([vx, vy]),
                    "mid": p.mean(0)})
    out.sort(key=lambda d: -d["len"])
    return out[:max_lines]


def _vp_inliers(lines, vp, tol_deg=1.5):
    """Lines (indices) pointing at the vanishing point vp (homogeneous)."""
    res = []
    for i, ln in enumerate(lines):
        if abs(vp[2]) < 1e-9 * np.linalg.norm(vp[:2]):
            d = vp[:2] / np.linalg.norm(vp[:2])
        else:
            d = vp[:2] / vp[2] - ln["mid"]
            nd = np.linalg.norm(d)
            if nd < 1e-6:
                continue
            d = d / nd
        c = abs(d @ ln["dir"])
        if c > np.cos(np.radians(tol_deg)):
            res.append(i)
    return res


def _families(lines, n_first=3, n_second=2):
    """Pairs of line groups, each group converging to one vanishing point (the two directions of the
    court's lines). The strongest few first directions are each paired with the strongest few second
    directions among the remaining lines."""
    cands = []
    for a, b in itertools.combinations(range(len(lines)), 2):
        vp = np.cross(lines[a]["h"], lines[b]["h"])
        if not np.isfinite(vp).all() or np.linalg.norm(vp) == 0:
            continue
        inl = frozenset(_vp_inliers(lines, vp))
        if len(inl) >= 2:
            cands.append((sum(lines[i]["len"] for i in inl), inl))
    cands.sort(key=lambda t: -t[0])

    def distinct(pool, k, exclude=frozenset()):
        out = []
        for s, inl in pool:
            inl = inl - exclude
            if len(inl) < 2:
                continue
            if any(len(inl & o) / len(inl | o) > 0.5 for o in out):
                continue
            out.append(inl)
            if len(out) >= k:
                break
        return out

    pairs = []
    for f1 in distinct(cands, n_first):
        rest = sorted(((sum(lines[i]["len"] for i in inl - f1), inl) for s, inl in cands), key=lambda t: -t[0])
        for f2 in distinct(rest, n_second, exclude=f1):
            p = (tuple(sorted(f1)), tuple(sorted(f2)))
            if p not in pairs and p[::-1] not in pairs:
                pairs.append(p)
    return pairs


def _project(Hs, pts):
    """Hs: (N,3,3), pts (M,2) -> (N,M,2) and w (N,M)."""
    P = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    q = np.einsum("nij,mj->nmi", Hs, P)
    return q[..., :2] / q[..., 2:3], q[..., 2]


_F_GRID = np.geomspace(0.35, 5.0, 48)


def camera_ok(Hs, h, w, max_cos=0.12, max_ratio=1.3):
    """Which homographies a real pinhole camera (square pixels, principal point at the centre) could
    produce: for some focal length f, the court's x and y axes seen through K^-1 H must be about
    perpendicular and about equally long. Kills the degenerate fits (lines collapsed onto a few painted
    lines, a half court stretched over a whole one) that a pure line score loves.
    -> (bool array, focal length in pixels)."""
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    G = T[None] @ Hs
    g1, g2 = G[:, :, 0], G[:, :, 1]                        # (N, 3)
    f = _F_GRID[None, :] * w                                # (1, F)
    k1 = np.stack([g1[:, None, 0] / f, g1[:, None, 1] / f, np.broadcast_to(g1[:, None, 2], (len(g1), f.shape[1]))], -1)
    k2 = np.stack([g2[:, None, 0] / f, g2[:, None, 1] / f, np.broadcast_to(g2[:, None, 2], (len(g2), f.shape[1]))], -1)
    n1, n2 = np.linalg.norm(k1, axis=-1), np.linalg.norm(k2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.abs((k1 * k2).sum(-1)) / (n1 * n2)
        lr = np.abs(np.log(n1 / n2))
        cost = cos / max_cos + lr / np.log(max_ratio)
    cost = np.nan_to_num(cost, nan=9.0, posinf=9.0)
    j = cost.argmin(1)
    ok = cost[np.arange(len(j)), j] <= 1.0
    return ok, _F_GRID[j] * w


_T2 = np.linspace(0, 1, 16)[:, None]
COARSE_PTS = np.concatenate([np.float64(a) * (1 - _T2) + np.float64(b) * _T2 for a, b in LINES])


def _coarse_scores(Hs, ok, h, w, pts=COARSE_PTS):
    """Share of model points (in the picture, in front of the camera) on painted pixels, and the share in the picture."""
    p, wz = _project(Hs, pts)
    sign = np.sign(np.median(wz, 1, keepdims=True))
    front = wz * sign > 0
    inside = front & (p[..., 0] >= 0) & (p[..., 0] < w) & (p[..., 1] >= 0) & (p[..., 1] < h)
    xi = np.clip(p[..., 0], 0, w - 1).astype(int)
    yi = np.clip(p[..., 1], 0, h - 1).astype(int)
    hit = ok[yi, xi] & inside
    n_in = inside.sum(1)
    allfront = front.all(1)
    return np.where(allfront & (n_in > 0.2 * len(pts)), hit.sum(1) / np.maximum(n_in, 1), 0.0), n_in / len(pts)


def _valid(H, h, w):
    """Court in front of the camera, convex, not tiny, not absurdly large."""
    q = np.concatenate([CORNERS, np.ones((4, 1))], 1) @ H.T
    if not (np.all(q[:, 2] > 0) or np.all(q[:, 2] < 0)):
        return False
    c = q[:, :2] / q[:, 2:3]
    if not np.isfinite(c).all() or not cv2.isContourConvex(np.float32(c).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(np.float32(c))
    return 0.01 * w * h < area < 40 * w * h


_UNIT = np.float32([[0, 0], [0, 1], [1, 0], [1, 1]])
_SRC_INV = np.array([np.linalg.inv(cv2.getPerspectiveTransform(_UNIT, np.float32([[xa, ya], [xa, yb], [xb, ya], [xb, yb]])))
                     for xa, xb in itertools.permutations(X_LINES, 2)
                     for ya, yb in itertools.permutations(Y_LINES, 2)])


def _hypotheses(lines, fam_pairs, h, w, per_family=6):
    Hs = []
    for f1, f2 in fam_pairs:
        for fa, fb in ((f1, f2), (f2, f1)):                     # fa: lines along x = const (sidelines)
            la = sorted(fa, key=lambda i: -lines[i]["len"])[:per_family]
            lb = sorted(fb, key=lambda i: -lines[i]["len"])[:per_family]
            for a1, a2 in itertools.combinations(la, 2):
                for b1, b2 in itertools.combinations(lb, 2):
                    P = []
                    for ai in (a1, a2):
                        for bi in (b1, b2):
                            v = np.cross(lines[ai]["h"], lines[bi]["h"])
                            if abs(v[2]) < 1e-9:
                                break
                            P.append(v[:2] / v[2])
                    if len(P) != 4:
                        continue
                    P = np.float32(P)                         # (a1,b1),(a1,b2),(a2,b1),(a2,b2)
                    if np.abs(P).max() > 6 * max(h, w):
                        continue
                    Hp = cv2.getPerspectiveTransform(_UNIT, P)
                    Hs.append(Hp[None] @ _SRC_INV)
    return np.concatenate(Hs) if Hs else np.zeros((0, 3, 3))


def _chamfer(H, dt, h, w, cap):
    p, wz = _project(H[None], MODEL_PTS)
    p, wz = p[0], wz[0]
    if not (np.all(wz > 0) or np.all(wz < 0)):
        return 1e6
    ins = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    if ins.sum() < 0.15 * len(p):
        return 1e6
    d = dt[p[ins, 1].astype(int), p[ins, 0].astype(int)]
    return float(np.minimum(d, cap).mean())


def snap(H, mask, caps=(40, 20, 8, 4)):
    """Refine a court homography (court metres -> mask pixels) onto the painted lines."""
    h, w = mask.shape
    dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    H = H / H[2, 2]
    for cap in caps:
        f = lambda x: _chamfer(np.append(x, 1).reshape(3, 3), dt, h, w, cap)
        r = minimize(f, H.ravel()[:8], method="Nelder-Mead",
                     options={"maxiter": 3000, "xatol": 1e-10, "fatol": 1e-5, "adaptive": True})
        H = np.append(r.x, 1).reshape(3, 3)
    return H


def fit_score(H, mask, tol=3.0):
    """(share of the visible court model on painted pixels, share of the model visible)."""
    h, w = mask.shape
    ok = cv2.dilate(mask, np.ones((int(2 * tol) + 1,) * 2, np.uint8)) > 0
    s, vis = _coarse_scores(H[None], ok, h, w, MODEL_PTS)
    return float(s[0]), float(vis[0])


def _feet_support(H, feet, h, w):
    if feet is None or len(feet) == 0:
        return 0.0
    c = Court.__new__(Court)
    c.H, c.Hinv = H, np.linalg.inv(H)
    xy = c.to_court(feet)
    inside = (xy[:, 0] > -0.5) & (xy[:, 0] < W + 0.5) & (xy[:, 1] > -0.5) & (xy[:, 1] < L + 0.5)
    return float(inside.sum())


def detect_any_view(frames_bgr, feet=None, verbose=False, top=12):
    """Court from a few frames of a fixed camera at any angle. feet: (N,2) image points where people
    stood in these frames (optional, picks the played court in a hall of courts).
    Returns (Court, score 0..1, info dict) or (None, 0, info)."""
    bg = np.median(np.stack(frames_bgr), axis=0).astype(np.uint8)
    H0, W0 = bg.shape[:2]
    s = WORK_W / W0
    small = cv2.resize(bg, (WORK_W, int(round(H0 * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    S = np.diag([s, s, 1.0])
    feet_s = None if feet is None else np.asarray(feet, np.float64) * s
    cands = []
    for name, mask in paint_masks(small).items():
        lines = _lines(mask)
        if len(lines) < 4:
            continue
        fams = _families(lines)
        Hs = _hypotheses(lines, fams, h, w)
        if len(Hs):
            Hs = Hs[camera_ok(Hs, h, w)[0]]
        if not len(Hs):
            continue
        ok = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
        sc = np.zeros(len(Hs))
        vis = np.zeros(len(Hs))
        for i in range(0, len(Hs), 20000):
            sc[i:i + 20000], vis[i:i + 20000] = _coarse_scores(Hs[i:i + 20000], ok, h, w)
        order = np.argsort(-(sc * vis))
        kept = []
        for i in order:
            if sc[i] <= 0 or len(kept) >= top:
                break
            if not _valid(Hs[i], h, w):
                continue
            c = _project(Hs[i][None], CORNERS)[0][0]
            if any(np.abs(c - k[1]).max() < 0.02 * w for k in kept):
                continue
            kept.append((i, c))
        for i, _ in kept:
            Hr = snap(Hs[i], mask)
            if not _valid(Hr, h, w) or not camera_ok(Hr[None], h, w)[0][0]:
                continue
            f, v = fit_score(Hr, mask)
            cands.append({"H": Hr, "fit": f, "vis": v, "mask": name, "feet": _feet_support(Hr, feet_s, h, w)})
        if verbose:
            print(f"[court-any] {name}: {len(lines)} lines, {len(fams)} families, {len(Hs)} hypotheses, "
                  f"best {max((c['fit'] for c in cands if c['mask'] == name), default=0):.3f}")
    if not cands:
        return None, 0.0, {}
    # dedupe near-identical courts
    uniq = []
    for c in sorted(cands, key=lambda c: -c["fit"]):
        cc = _project(c["H"][None], CORNERS)[0][0]
        if any(np.abs(cc - u["corners"]).max() < 0.03 * w for u in uniq):
            continue
        c["corners"] = cc
        uniq.append(c)
    for c in uniq:
        c["support"] = c["fit"] * c["vis"]               # share of the whole court model found on paint
    uniq.sort(key=lambda c: -c["support"])
    best = uniq[0]["support"]
    good = [c for c in uniq if c["support"] >= best - 0.08]
    if feet_s is not None and len(feet_s):
        good.sort(key=lambda c: (-c["feet"], -c["fit"]))
    chosen = good[0] if good else uniq[0]
    Hfull = canonical(np.linalg.inv(S) @ chosen["H"])
    court = Court.__new__(Court)
    court.H, court.Hinv = Hfull, np.linalg.inv(Hfull)
    court.img_corners = court.to_image(CORNERS).astype(np.float32)
    info = {"mask": chosen["mask"], "fit": chosen["fit"], "visible": chosen["vis"], "feet": chosen["feet"],
            "support": chosen["support"],
            "candidates": [(round(c["support"], 3), round(c["fit"], 3), round(c["vis"], 2), c["mask"], c["feet"]) for c in uniq[:8]]}
    return court, chosen["support"], info


# ----------------------------------------------------------------------------------------------
# entry point used by the pipeline, the live engine and the service
# ----------------------------------------------------------------------------------------------
TRUSTED = 0.55          # share of the court model found on paint above which a general-view fit is used


def _feet(frames_bgr, detector):
    if detector is None:
        try:
            from .models import YoloDetector, weights_dir
            import os
            path = os.path.join(weights_dir(None), "yolo11n.pt")
            if not os.path.exists(path):
                return None
            detector = YoloDetector(path)
        except Exception:
            return None
    pts = []
    for fr in frames_bgr[:: max(1, len(frames_bgr) // 12)]:
        try:
            boxes, conf = detector(fr)
        except Exception:
            return None
        for (x1, y1, x2, y2), c in zip(np.asarray(boxes).reshape(-1, 4), np.asarray(conf).ravel()):
            if c >= 0.3:
                pts.append(((x1 + x2) / 2, y2))
    return np.float64(pts).reshape(-1, 2)


def view_share(H, h, w):
    """Share of the picture the court (its outer rectangle) covers. A court seen from floor level, or
    one squeezed into a sliver by a wrong fit, covers almost nothing."""
    p, wz = _project(np.asarray(H, np.float64)[None], np.float64([[0, 0], [W, 0], [W, L], [0, L]]))
    ok = wz * np.sign(wz.sum()) > 0
    if not ok[0].all():
        # part of the court is behind the camera: clip its outline with the image instead
        poly = np.float32(p[0][ok[0]])
        if len(poly) < 3:
            return 0.0
    else:
        poly = np.float32(p[0])
    frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    area, _ = cv2.intersectConvexConvex(cv2.convexHull(poly), frame)
    return float(area) / (w * h)


def court_from_h(H):
    c = Court.__new__(Court)
    c.H = H / H[2, 2]
    c.Hinv = np.linalg.inv(c.H)
    c.img_corners = c.to_image(CORNERS).astype(np.float32)
    return c


def snap_court(court, mask):
    """Pull a court placed by hand (corners may lie outside the picture) onto the painted lines of
    `mask` (full-size line mask). Kept only if it fits better and stays near where it was put, so a
    rough placement is finished, never moved onto a neighbouring court. -> (Court, fit 0..1)."""
    h0, w0 = mask.shape[:2]
    s = WORK_W / w0
    m = ((cv2.resize(mask, (WORK_W, int(round(h0 * s))), interpolation=cv2.INTER_AREA) > 0) * 255).astype(np.uint8)
    h, w = m.shape
    S = np.diag([s, s, 1.0])
    H0 = S @ court.H
    f0, v0 = fit_score(H0, m)
    H1, f1, v1 = H0, f0, v0
    for _ in range(2):                      # a second round from where the first ended pulls in a bit more
        try:
            H2 = snap(H1, m)
        except (np.linalg.LinAlgError, ValueError):
            break
        f2, v2 = fit_score(H2, m)
        if f2 * v2 <= f1 * v1 + 0.01:
            break
        H1, f1, v1 = H2, f2, v2
    p0, _ = _project(H0[None], MODEL_PTS)
    p1, _ = _project(H1[None], MODEL_PTS)
    seen = (p0[0, :, 0] >= 0) & (p0[0, :, 0] < w) & (p0[0, :, 1] >= 0) & (p0[0, :, 1] < h)
    shift = float(np.median(np.linalg.norm(p1[0] - p0[0], axis=1)[seen])) if seen.any() else 1e9
    if f1 * v1 <= f0 * v0 or shift > 0.08 * w:
        return court, f0
    out = court_from_h(np.linalg.inv(S) @ H1)
    out.method = "manual"
    return out, f1


def floor_share(H, bg):
    """Share of the court's visible area that lies on the floor (see floor_region). A fit drawn onto a
    wall or the windows scores low."""
    h0, w0 = bg.shape[:2]
    s = WORK_W / w0
    small = cv2.resize(bg, (WORK_W, int(round(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    p, wz = _project((np.diag([s, s, 1.0]) @ np.asarray(H, np.float64))[None], np.float64([[0, 0], [W, 0], [W, L], [0, L]]))
    if not (np.all(wz > 0) or np.all(wz < 0)):
        return 1.0                          # the court runs behind the camera: not measurable this way
    quad = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(quad, np.int32(np.clip(p[0], -4 * w, 5 * w)), 1)
    inside = quad > 0
    if inside.sum() < 50:
        return 0.0
    return float(floor_region(small)[inside].mean())


MIN_FLOOR = 0.6         # a general-view court less on the floor than this is not trusted; under 0.4 it is dropped
MIN_VIEW = 0.04         # a general-view court covering less of the picture than this is not trusted
                        # (measured: tripod/broadcast courts cover 0.08-0.25, the floor-level fits 0.01)


def verify(court, frames_bgr, bg=None):
    """Could a real camera see this court, and how much of it lies on painted lines? -> (ok, support)."""
    if bg is None:
        bg = np.median(np.stack(frames_bgr), axis=0).astype(np.uint8)
    H0, W0 = bg.shape[:2]
    s = WORK_W / W0
    small = cv2.resize(bg, (WORK_W, int(round(H0 * s))), interpolation=cv2.INTER_AREA)
    Hs = np.diag([s, s, 1.0]) @ court.H
    h, w = small.shape[:2]
    cam = bool(camera_ok(Hs[None], h, w)[0][0])
    best = 0.0
    for m in paint_masks(small).values():
        f, v = fit_score(Hs, m)
        best = max(best, f * v)
    return cam, best


_FLIPS = [np.diag([sx, sy, 1.0]) @ np.array([[1, 0, -W * (sx < 0)], [0, 1, -L * (sy < 0)], [0, 0, 1.0]])
          for sx in (1, -1) for sy in (1, -1)]           # court -> court: the court's four symmetries


def canonical(H):
    """The court is symmetric, so four homographies draw the same lines. Keep the one whose near half
    (y > net) is nearer the camera (lower in the picture) and whose x = 0 sideline is on the left."""
    best, key = H, None
    for F in _FLIPS:
        G = H @ np.linalg.inv(F)
        p = _project(G[None], np.float64([[W / 2, L * 0.75], [W / 2, L * 0.25], [0, NET_Y], [W, NET_Y]]))[0][0]
        k = (p[0, 1] > p[1, 1], p[2, 0] < p[3, 0])
        if key is None or k > key:
            best, key = G, k
    return best


def find_court(frames_bgr, detector=None, verbose=False):
    """Court of a fixed camera from a few frames, whatever the camera position.
    The broadcast detector (court.detect_court) is tried first and kept when a real camera could
    produce its court; otherwise the general-view search runs, choosing among equally good courts
    the one people stand on. -> (Court or None, score 0..1, info{method, trusted, ...})."""
    from .court import detect_court
    bg = np.median(np.stack(frames_bgr), axis=0).astype(np.uint8)
    old, old_fit = None, 0.0
    try:
        old, old_fit, _, _ = detect_court(frames_bgr)
    except RuntimeError:
        pass
    if old is not None:
        cam, support = verify(old, frames_bgr, bg)
        if verbose:
            print(f"[court] broadcast detector: fit {old_fit:.3f}, real camera {cam}, paint support {support:.3f}")
        if old_fit >= 0.85 and cam:
            return old, float(old_fit), {"method": "broadcast", "trusted": True}
    feet = _feet(frames_bgr, detector)
    court, support, info = detect_any_view(frames_bgr, feet=feet, verbose=verbose)
    if court is not None:
        n_feet = 0 if feet is None else len(feet)
        on = info.get("feet", 0)
        people_ok = feet is None or n_feet < 4 or on >= 0.15 * n_feet
        share = view_share(court.H, *bg.shape[:2])
        floor = floor_share(court.H, bg)
        trusted = support >= TRUSTED and people_ok and share >= MIN_VIEW and floor >= MIN_FLOOR
        info.update(method="any-view", trusted=bool(trusted), people=n_feet, view=round(share, 3), floor=round(floor, 3))
        if verbose:
            print(f"[court] any-view: view {share:.3f}, on floor {floor:.2f}")
        if verbose:
            print(f"[court] any-view: support {support:.3f}, feet {on:.0f}/{n_feet}, trusted {trusted}")
        if floor >= 0.4 and (trusted or old is None or support > old_fit):
            return court, float(support), info
    # nothing trusted: the broadcast fit as a starting point to correct by hand - unless it lies on the
    # walls, where no court at all is the honest answer (the page then asks for the corners)
    if old is not None and floor_share(old.H, bg) >= 0.4:
        return old, float(old_fit), {"method": "broadcast", "trusted": False}
    return None, 0.0, {"method": None, "trusted": False}
