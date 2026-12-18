"""Shuttlecock tracking with the official TrackNetV3 checkpoint (CPU or CUDA).

Architecture and pre-processing mirror github.com/qaz812345/TrackNetV3:
  input  = [median background, f0..f7] RGB, resized to 512x288, /255  -> 27 channels
  output = 8 heatmaps (sigmoid); point = centre of the largest blob with p > 0.5
"""
from __future__ import annotations

import os
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn

from .court import L as COURT_L, W as COURT_W

NET_W, NET_H, SEQ_LEN = 512, 288, 8


class _C2(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(o)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class _Double(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv_1, self.conv_2 = _C2(i, o), _C2(o, o)

    def forward(self, x):
        return self.conv_2(self.conv_1(x))


class _Triple(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv_1, self.conv_2, self.conv_3 = _C2(i, o), _C2(o, o), _C2(o, o)

    def forward(self, x):
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    def __init__(self, in_dim=27, out_dim=8):
        super().__init__()
        self.down_block_1 = _Double(in_dim, 64)
        self.down_block_2 = _Double(64, 128)
        self.down_block_3 = _Triple(128, 256)
        self.bottleneck = _Triple(256, 512)
        self.up_block_1 = _Triple(768, 256)
        self.up_block_2 = _Double(384, 128)
        self.up_block_3 = _Double(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x):
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(self.pool(x1))
        x3 = self.down_block_3(self.pool(x2))
        x = self.bottleneck(self.pool(x3))
        x = self.up_block_1(torch.cat([self.up(x), x3], 1))
        x = self.up_block_2(torch.cat([self.up(x), x2], 1))
        x = self.up_block_3(torch.cat([self.up(x), x1], 1))
        return torch.sigmoid(self.predictor(x))


_sync_mode_set = False


def _blocking_cuda_sync():
    """Make the CPU sleep, not spin, while it waits for the GPU (.cpu(), synchronize). By default
    CUDA busy-waits: a TrackNet window kept a whole core at 100 % for its ~32 ms on the GPU; with
    blocking sync it costs ~7 ms of CPU for ~1 ms more latency. Only possible before the CUDA
    context exists (otherwise silently left as is). BADMINTON_CUDA_SPIN=1 keeps the default."""
    global _sync_mode_set
    if _sync_mode_set or os.environ.get("BADMINTON_CUDA_SPIN") == "1":
        return
    _sync_mode_set = True
    import ctypes
    import glob
    for name in ["libcudart.so.12", "libcudart.so"] + glob.glob(
            os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_runtime", "lib", "libcudart.so*")):
        try:
            ctypes.CDLL(name).cudaSetDeviceFlags(ctypes.c_uint(4))     # cudaDeviceScheduleBlockingSync
            return
        except (OSError, AttributeError):
            continue


def pick_device(device=None) -> str:
    """None / "auto" -> "cuda" when available, else "cpu"."""
    if device in (None, "", "auto") or str(device).startswith("cuda"):
        _blocking_cuda_sync()
    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def load_tracknet(ckpt_path: str, device=None) -> TrackNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pd = ckpt.get("param_dict", {})
    assert pd.get("seq_len", 8) == SEQ_LEN and pd.get("bg_mode", "concat") == "concat", pd
    model = TrackNet()
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval().to(pick_device(device))


def to_net_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Full-res BGR frame -> 288x512 RGB uint8 (what TrackNet sees)."""
    small = cv2.resize(frame_bgr, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    return small[:, :, ::-1].copy()


CUT_W, CUT_H = 160, 90


def cut_gray(frame_bgr: np.ndarray) -> np.ndarray:
    """Full-res BGR frame -> 90x160 grey float32 (what CutDetector compares)."""
    return cv2.cvtColor(cv2.resize(frame_bgr, (CUT_W, CUT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _area_matrix(src, dst):
    """(dst, src) weights of cv2.INTER_AREA shrinking one axis: each output pixel is the mean of
    the input it covers, partly covered pixels by their covered fraction."""
    scale = src / dst
    m = np.zeros((dst, src), np.float64)
    for i in range(dst):
        a, b = i * scale, (i + 1) * scale
        for j in range(int(np.floor(a)), min(src, int(np.ceil(b)))):
            m[i, j] = min(b, j + 1) - max(a, j)
    return m / scale


class NetPrep:
    """Full-res BGR frame -> (to_net_rgb result, cut_gray result) in one go.

    On CUDA both are shrunk on the GPU from one upload of the frame, as weighted sums with
    cv2.INTER_AREA's exact weights (a few input pixels per output pixel) - the same pixels as cv2 (a resize that only approximates them,
    torch's "area" mode, changed TrackNet's output enough to flip an in/out call) for much less
    CPU. gpu=False (or a CPU device) keeps the cv2 path."""

    def __init__(self, device="cpu", gpu=None):
        self.device = str(device)
        if gpu is None:                                  # BADMINTON_GPU_PREP=0: keep cv2 on the CPU (spares ~1.5 ms of GPU per frame)
            gpu = os.environ.get("BADMINTON_GPU_PREP", "1") != "0"
        self.gpu = bool(gpu) and self.device.startswith("cuda")
        self._mats = {}

    _kernels = {}

    def _bands(self, h, w):
        """Per output pixel of each axis: the few input indices it covers and their weights."""
        if (h, w) not in self._mats:
            def band(src, dst):
                g = np.gcd(src, dst)
                p, q = src // g, dst // g
                if p <= 64:                              # 1920->512: 15 -> 4, 1280->512: 5 -> 2, 1080->90: 12 -> 1
                    wt = torch.from_numpy(_area_matrix(p, q).T.astype(np.float32)).to(self.device)     # p, q
                    return ("block", p, q, wt)
                m = _area_matrix(src, dst)
                k = int((m > 0).sum(1).max())
                idx = np.zeros((dst, k), np.int64)
                wt = np.zeros((dst, k), np.float32)
                for i in range(dst):
                    nz = np.nonzero(m[i])[0]
                    idx[i, :len(nz)], wt[i, :len(nz)] = nz, m[i, nz]
                    idx[i, len(nz):] = nz[-1]                # padding: weight 0
                return ("band", torch.from_numpy(idx).to(self.device), torch.from_numpy(wt).to(self.device))
            self._mats[(h, w)] = (band(h, NET_H), band(w, NET_W), band(h, CUT_H), band(w, CUT_W))
        return self._mats[(h, w)]

    @staticmethod
    def _shrink(x, rows, cols):
        if rows[0] == "block" and cols[0] == "block" and rows[2] == cols[2] == 1:
            c, h, w = x.shape                                    # whole blocks into one pixel: a plain mean
            return x.reshape(c, h // rows[1], rows[1], w // cols[1], cols[1]).mean((2, 4))     # 2x faster than avg_pool2d
        if rows[0] == "block" and cols[0] == "block":
            # both axes repeat: one strided convolution, a py x px input block -> qy x qx outputs
            # as qy*qx channels (exact INTER_AREA weights), then put back in place
            import torch.nn.functional as F
            _, py, qy, wy = rows
            _, px, qx, wx = cols
            key = (py, qy, px, qx)
            k = NetPrep._kernels.get(key)
            if k is None:
                k = NetPrep._kernels[key] = (wy.T[:, None, :, None] * wx.T[None, :, None, :]).reshape(qy * qx, 1, py, px)
            y = F.conv2d(x[:, None], k, stride=(py, px))                      # 3, qy*qx, H/py, W/px
            c, _, bh, bw = y.shape
            return y.reshape(c, qy, qx, bh, bw).permute(0, 3, 1, 4, 2).reshape(c, bh * qy, bw * qx)
        return NetPrep._shrink_axes(x, rows, cols)

    @staticmethod
    def _shrink_axes(x, rows, cols):
        """x (3, H, W) -> (3, out_h, out_w), columns first. An axis is either a repeating block
        (p input pixels -> q output pixels, the same p x q weights each time: one small matrix
        product over a reshaped view) or, for awkward ratios, a band of input indices + weights."""
        def axis(x, how):                                # shrinks the last axis of x
            if how[0] == "block":
                _, p, q, wt = how
                return torch.matmul(x.reshape(*x.shape[:-1], -1, p), wt).flatten(-2)
            _, idx, wt = how
            return (x[..., idx] * wt).sum(-1)
        x = axis(x, cols)                                # 3, H, out_w
        return axis(x.transpose(1, 2), rows).transpose(1, 2)

    @torch.no_grad()
    def __call__(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        ry, rx, cy, cx = self._bands(h, w) if self.gpu else (None,) * 4
        if not self.gpu or any(b[0] != "block" for b in (ry, rx, cy, cx)):
            return to_net_rgb(frame_bgr), cut_gray(frame_bgr)     # odd sizes: cv2 (exact) rather than approximate
        x = torch.from_numpy(np.ascontiguousarray(frame_bgr)).to(self.device).permute(2, 0, 1).float()   # 3,H,W BGR
        small = self._shrink(x, ry, rx).round_().clamp_(0, 255)                                         # 3,288,512
        thumb = self._shrink(x, cy, cx).round_().clamp_(0, 255)                                         # 3,90,160
        # cv2's BGR2GRAY on 8 bits: (1868 B + 9617 G + 4899 R + 2^13) >> 14
        grey = torch.floor((thumb[0] * 1868 + thumb[1] * 9617 + thumb[2] * 4899 + 8192) / 16384)
        rgb = small.flip(0).permute(1, 2, 0).to(torch.uint8)
        return rgb.cpu().numpy(), grey.cpu().numpy()


def median_background(small_frames) -> np.ndarray:
    """Median image of 288x512 RGB frames (players and shuttle vanish) -> float32 (H, W, 3)."""
    return np.median(np.asarray(small_frames), axis=0).astype(np.float32)


def _blob_center(hm: np.ndarray):
    blobs = _blobs(hm)
    return blobs[0] if blobs else None


def _blobs(hm: np.ndarray):
    """Every blob of the heatmap as (x, y, conf), biggest first (ties: the first found)."""
    mask = (hm > 0.5).astype(np.uint8)
    if mask.max() == 0:
        return []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(c) for c in cnts]
    order = sorted(range(len(rects)), key=lambda k: -rects[k][2] * rects[k][3])
    return [(x + w / 2.0, y + h / 2.0, float(hm[y:y + h, x:x + w].max())) for x, y, w, h in (rects[k] for k in order)]


class ShuttleStream:
    """Incremental TrackNet inference: push one 288x512 RGB frame at a time, get finished frames back.

    A window of 8 frames is run as soon as its last frame arrives (every `stride` frames; stride < 8
    averages overlapping predictions). Memory is bounded: only the last 8 frames are kept.

    exact_tail=True reproduces whole-clip processing bit for bit: the last window of a clip is
    aligned to its end and averaged with the previous one, so results are held back 8 more frames.
    Live use keeps it False (lower latency; only the final < 8 frames of a stream differ).
    """

    def __init__(self, model: TrackNet, orig_wh, background=None, stride: int = SEQ_LEN, exact_tail: bool = False,
                 all_blobs: bool = False):
        self.model = model
        self.all_blobs = all_blobs      # results get a third item: every blob, (k, 2) source pixels, biggest first
        self.device = next(model.parameters()).device
        self.sx, self.sy = orig_wh[0] / NET_W, orig_wh[1] / NET_H
        self.stride = max(1, min(int(stride), SEQ_LEN))
        self.exact_tail = exact_tail
        self.n = 0                      # frames pushed
        self.done = 0                   # frames returned
        self._next = 0                  # start of the next window to run
        self._frames = deque(maxlen=SEQ_LEN)
        self._pend = {}                 # frame -> [heatmap sum, count]
        self._bg = None
        if background is not None:
            self.set_background(background)

    def set_background(self, bg_rgb: np.ndarray):
        """bg_rgb: (288, 512, 3) RGB, 0..255."""
        bg = torch.from_numpy(np.ascontiguousarray(bg_rgb, dtype=np.float32)).to(self.device)
        self._bg = bg.permute(2, 0, 1) / 255.0

    @torch.no_grad()
    def _run(self, idx):
        if self._bg is None:
            raise RuntimeError("ShuttleStream has no background image yet")
        first = self.n - len(self._frames)
        fr = torch.from_numpy(np.stack([self._frames[i - first] for i in idx])).to(self.device)
        fr = fr.permute(0, 3, 1, 2).float() / 255.0                         # (8,3,H,W)
        x = torch.cat([self._bg[None], fr], 0).reshape(1, -1, NET_H, NET_W)
        out = self.model(x)[0].float().cpu().numpy()                        # (8,H,W)
        for k, fi in enumerate(idx):
            if fi < self.done:
                continue
            slot = self._pend.get(fi)
            if slot is None:
                self._pend[fi] = [out[k].copy(), 1]
            else:
                slot[0] += out[k]
                slot[1] += 1

    def _take(self, upto):
        res = []
        while self.done < upto:
            xy, conf = np.full(2, np.nan, np.float32), 0.0
            acc, cnt = self._pend.pop(self.done)
            blobs = _blobs(acc / max(cnt, 1))
            if blobs:
                xy[:] = (blobs[0][0] * self.sx, blobs[0][1] * self.sy)
                conf = blobs[0][2]
            if self.all_blobs:
                cands = np.float32([(b[0] * self.sx, b[1] * self.sy) for b in blobs]).reshape(-1, 2)
                res.append((xy, conf, cands))
            else:
                res.append((xy, conf))
            self.done += 1
        return res

    def push(self, small_rgb: np.ndarray):
        """-> list of (xy float32[2] in source pixels, nan when not visible; confidence), in frame order."""
        self._frames.append(small_rgb)
        self.n += 1
        while self._next + SEQ_LEN <= self.n:
            self._run(list(range(self._next, self._next + SEQ_LEN)))
            self._next += self.stride
        upto = min(self._next, self.n)
        if self.exact_tail:
            upto = min(upto, self.n - SEQ_LEN)
        return self._take(max(upto, self.done))

    def flush(self):
        """End of stream: run the end-aligned tail window and return every remaining frame."""
        if self.n == 0:
            return []
        if self.n < SEQ_LEN:
            self._run([min(k, self.n - 1) for k in range(SEQ_LEN)])
        elif self._next - self.stride + SEQ_LEN < self.n:
            self._run(list(range(self.n - SEQ_LEN, self.n)))
        self._next = self.n
        return self._take(self.n)


class RollingBackground:
    """Causal stand-in for the whole-clip median: a reservoir of frames spread evenly over the
    stream so far (up to `span_s`, then sliding), from which the median is recomputed now and then."""

    def __init__(self, fps: float, capacity: int = 48, span_s: float = 120.0, refresh_s: float = 5.0, device="cpu"):
        self.capacity = capacity
        self.gap = max(1, int(round(fps * 0.15)))
        self.max_gap = max(self.gap, int(round(fps * span_s / capacity)))
        self.refresh = int(round(fps * refresh_s))
        self.device = device
        self.frames = []
        self._dirty = False
        self._n_last = 0
        self._t_last = -10 ** 9

    def seed(self, small_frames):
        self.frames = list(small_frames)[-self.capacity:]
        self._dirty = True

    def add(self, small_rgb: np.ndarray, idx: int):
        if idx % self.gap:
            return
        self.frames.append(small_rgb)
        self._dirty = True
        if len(self.frames) > self.capacity:
            if self.gap * 2 <= self.max_gap:
                self.frames = self.frames[::2]
                self.gap *= 2
            else:
                self.frames.pop(0)

    def poll(self, idx: int):
        """-> new median (H, W, 3) when it is worth recomputing, else None."""
        n = len(self.frames)
        if not self._dirty or n == 0:
            return None
        if not (n >= self._n_last * 1.25 or idx - self._t_last >= self.refresh):
            return None
        self._dirty, self._n_last, self._t_last = False, n, idx
        stack = torch.from_numpy(np.stack(self.frames)).to(self.device)
        return stack.float().median(dim=0).values.cpu().numpy()


def track_shuttle(small_frames: np.ndarray, model: TrackNet, orig_wh, stride: int = SEQ_LEN, progress=None):
    """Whole-clip tracking. small_frames: (N, 288, 512, 3) RGB uint8.
    stride=8 -> non-overlapping windows (fastest); stride<8 -> averaged overlapping predictions.
    Returns xy (N,2) in original pixels (nan when not visible) and conf (N,)."""
    n = len(small_frames)
    bg = median_background(small_frames[::max(1, n // 300)])
    stream = ShuttleStream(model, orig_wh, bg, stride=stride, exact_tail=True)
    res = []
    for i in range(n):
        res += stream.push(small_frames[i])
        if progress and i % 64 == 0:
            progress(i / n)
    res += stream.flush()
    xy = np.stack([r[0] for r in res]) if res else np.zeros((0, 2), np.float32)
    return xy, np.float32([r[1] for r in res])


class CutDetector:
    """Scene cuts in footage from one fixed camera (rallies edited together): the picture as a
    whole changes far more between two frames than it ever does within a rally. A photographer's
    flash also changes the whole picture, but all in one direction (brighter, then darker again),
    whereas a cut moves things around and the brightness changes cancel out."""

    def __init__(self, history: int = 90):
        self.prev = None
        self.hist = deque(maxlen=history)
        self.change = 0.0           # how much the last frame differs from the one before it
        self.moved = False          # the last frame looked like a cut but was the camera being moved

    def push(self, frame_bgr: np.ndarray, grey=None) -> bool:
        """grey: cut_gray(frame_bgr) when already computed (NetPrep)."""
        g = cut_gray(frame_bgr) if grey is None else grey
        d = 0.0 if self.prev is None else float(np.abs(g - self.prev).mean())
        drift = 0.0 if self.prev is None else abs(float((g - self.prev).mean()))
        prev = self.prev if self.prev is not None else g
        self.prev, self.change = g, d
        limit = max(2.0, 6.0 * float(np.median(self.hist))) if len(self.hist) >= 5 else None
        cut = limit is not None and d > limit and drift < 0.5 * d
        self.moved = False
        if cut and self._camera_moved(prev, g, limit):
            cut, self.moved = False, True
        if not cut:
            self.hist.append(d)
        return cut

    @staticmethod
    def _camera_moved(a, b, limit):
        """A tripod knocked or a hand-held phone panning shifts the whole picture by a clear amount
        while the picture stays the same (strong phase correlation). A cut to another view does not
        correlate; a cut between rallies from the same fixed camera correlates without any shift."""
        (dx, dy), resp = cv2.phaseCorrelate(a, b)
        shift = float(np.hypot(dx, dy))
        return resp >= 0.5 and 0.2 <= shift <= 0.25 * a.shape[1]



def court_shuttle(blobs, tracks, frame_diag, fps, breaks=()):
    """The shuttle of this court among every blob TrackNet found, per frame. A camera that also sees
    the next court finds that court's shuttle too, and the biggest blob hopped between the two: the
    trail flew back and forth across the hall and its hits got absurd speeds. Blobs are linked into
    flights (nearest to where the flight was heading); a flight belongs to this court if it passes
    within racket reach of one of its tracked players, or carries on one that does (gaps, smashes).
    blobs: per frame (k, 2) source pixels; tracks: finalize_tracks output (box, valid).
    -> (n, 2) float32, nan where this court's shuttle is not seen. Without any tracked player the
    biggest blob is kept, as before."""
    n = len(blobs)
    out = np.full((n, 2), np.nan, np.float32)
    if n == 0:
        return out
    if not any(t["valid"].any() for t in tracks):
        for i, b in enumerate(blobs):
            if len(b):
                out[i] = b[0]
        return out
    radius = 0.05 * frame_diag * min(1.0, 30.0 / fps)       # px per frame of gap, on top of the flight's own speed
    max_gap = max(2, int(round(0.1 * fps)))
    breaks = set(breaks)
    flights, active = [], []
    for i, b in enumerate(blobs):
        if i in breaks:
            active = []
        active = [f for f in active if i - f["f"][-1] <= max_gap]
        pairs = []
        for fi, f in enumerate(active):
            g = i - f["f"][-1]
            pred = f["p"][-1] + f["v"] * g
            reach = (radius + 0.5 * float(np.hypot(*f["v"]))) * g
            for bi, p in enumerate(b):
                d = float(np.hypot(*(p - pred)))
                if d <= reach:
                    pairs.append((d, fi, bi))
        took_f, took_b = set(), set()
        for d, fi, bi in sorted(pairs):
            if fi in took_f or bi in took_b:
                continue
            f = active[fi]
            f["v"] = (b[bi] - f["p"][-1]) / (i - f["f"][-1])
            f["f"].append(i)
            f["p"].append(b[bi])
            f["k"].append(bi)
            took_f.add(fi)
            took_b.add(bi)
        for bi, p in enumerate(b):
            if bi not in took_b:
                f = dict(f=[i], p=[p], k=[bi], v=np.zeros(2, np.float32), own=False)
                flights.append(f)
                active.append(f)

    def on_court(t, i):                         # a slot can sit on someone of the next court for a while
        if "xy" not in t:
            return True
        cx, cy = t["xy"][i]
        return -0.5 <= cx <= COURT_W + 0.5 and -0.5 <= cy <= COURT_L + 0.5

    def reaches_player(f):
        for i, (x, y) in zip(f["f"], f["p"]):
            for t in tracks:
                if t["valid"][i] and on_court(t, i):
                    x1, y1, x2, y2 = t["box"][i]
                    w, h = x2 - x1, y2 - y1
                    if x1 - 0.6 * w <= x <= x2 + 0.6 * w and y1 - 0.6 * h <= y <= y2:
                        return True
        return False

    for f in flights:
        f["own"] = reaches_player(f)
    owned = [f for f in flights if f["own"]]
    changed = True
    while changed:                              # a flight split by a gap: the other part is ours too
        changed = False
        for f in flights:
            if f["own"]:
                continue
            for o in owned:
                for (a, b) in ((o, f), (f, o)):     # a ends, then b starts
                    g = b["f"][0] - a["f"][-1]
                    if 0 < g <= max_gap and not (breaks & set(range(a["f"][-1] + 1, b["f"][0] + 1))):
                        pred = a["p"][-1] + a["v"] * g
                        if float(np.hypot(*(b["p"][0] - pred))) <= (radius + 0.5 * float(np.hypot(*a["v"]))) * g:
                            f["own"] = changed = True
                            break
                if f["own"]:
                    owned.append(f)
                    break
    # a blob that stays put for long is no flight: a shuttle lying on the floor (here or on the next
    # court, players walk past it), the net tape, a shoe. Short pieces are kept: on the far half a
    # flight hardly moves in the picture. Ours at rest after a landing belongs to its fall.
    owned = [f for f in owned if f["f"][-1] - f["f"][0] < 0.7 * fps
             or float(np.ptp(np.asarray(f["p"]), axis=0).max()) >= 0.02 * frame_diag]
    # two at once: the bigger blob, as TrackNet alone would have chosen
    rank = np.full(n, np.inf)
    for f in owned:
        for i, p, k in zip(f["f"], f["p"], f["k"]):
            if k < rank[i]:
                rank[i], out[i] = k, p
    return out

def gap_frames(fps):
    """Longest gap in the shuttle track that is filled in: 5 frames at 30 fps (1/6 s), the same time
    at any frame rate - at 60 fps a shuttle passing the white net band was cut in two, and the hit
    there was lost."""
    return max(5, int(round(5 * fps / 30.0)))


def clean_trajectory(xy: np.ndarray, frame_diag: float, max_gap: int = 5, breaks=()):
    """Remove isolated jumps and linearly fill short gaps. Returns (xy_clean, interpolated_mask).
    breaks: indices where a new scene starts; each scene is cleaned on its own."""
    breaks = sorted(b for b in breaks if 0 < b < len(xy))
    if breaks:
        parts = [clean_trajectory(xy[a:b], frame_diag, max_gap) for a, b in zip([0] + breaks, breaks + [len(xy)])]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    xy = xy.copy()
    n = len(xy)
    vis = ~np.isnan(xy[:, 0])
    jump = 0.12 * frame_diag  # > ~260 px/frame at 1080p is not physically plausible for a tracked point
    # 1) outliers: far from both neighbours while neighbours agree with each other
    for _ in range(2):
        for i in range(n):
            if not vis[i]:
                continue
            prev = next((j for j in range(i - 1, max(-1, i - 4), -1) if vis[j]), None)
            nxt = next((j for j in range(i + 1, min(n, i + 4)) if vis[j]), None)
            dp = np.linalg.norm(xy[i] - xy[prev]) / (i - prev) if prev is not None else None
            dn = np.linalg.norm(xy[nxt] - xy[i]) / (nxt - i) if nxt is not None else None
            if (dp is not None and dp > jump and (dn is None or dn > jump)) or \
               (dp is None and dn is not None and dn > jump) or (dn is None and dp is not None and dp > jump):
                xy[i] = np.nan
                vis[i] = False
    # 2) drop very short islands (1-2 frames surrounded by long gaps) – typically false positives
    i = 0
    while i < n:
        if vis[i]:
            j = i
            while j < n and vis[j]:
                j += 1
            if j - i <= 2:
                left_gap = i - next((k for k in range(i - 1, -1, -1) if vis[k]), -1) - 1
                right_gap = next((k for k in range(j, n) if vis[k]), n) - j
                if left_gap >= 8 and right_gap >= 8:
                    xy[i:j] = np.nan
                    vis[i:j] = False
            i = j
        else:
            i += 1
    # 3) fill short gaps
    interp = np.zeros(n, bool)
    idx = np.where(vis)[0]
    def pace(i, j):                         # pixels per frame between two neighbouring detections, or None
        return float(np.linalg.norm(xy[j] - xy[i])) / (j - i) if 0 <= i and j < n and vis[i] and vis[j] else None

    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            # much faster across the gap than on either side of it: two different things, not one
            # flight seen with a gap - a line between them would fly straight across the hall
            sides = [v for v in (pace(a - 1, a), pace(b, b + 1)) if v is not None]
            if len(sides) == 2 and pace(a, b) > 1.8 * max(sides) + 0.012 * frame_diag:
                continue
            for k in range(a + 1, b):
                t = (k - a) / (b - a)
                xy[k] = (1 - t) * xy[a] + t * xy[b]
                interp[k] = True
    return xy, interp
