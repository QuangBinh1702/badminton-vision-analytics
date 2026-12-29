"""Live (streaming) analysis: push frames as they arrive, get one result per frame back.

    court = Court.coerce("court.json")                     # or Court.detect(frames)[0]
    live = LiveAnalyzer((1920, 1080), fps=30, court=court, players=2, names=["An", "Bình"])
    for frame in camera:                                    # BGR, every frame, in order
        update = live.push(frame)                           # None for the first latency_frames frames
        if update:
            send(update.to_dict())

Shuttle speed without the wait: a hit's speed needs the NEXT hit (distance and flight time).
Waiting for that next hit to be final would show every speed one shot late, so each time new
frames arrive the not-yet-final part of the window is sequenced on a throw-away copy; the speed it
yields is attached to the hit as `speed_provisional` - for flights up to about a second that is in
time for the very update that reports the hit - and replaced by the final value later.

How it stays consistent with whole-clip analysis: the heavy models run as frames arrive - the
person detector `detect_fps` times a second (default 5; positions in between are interpolated) and
TrackNet once per 8 frames, on all 8 of them (the shuttle is tracked on every frame). The cheap post-processing that needs a
little future (trajectory clean-up, smoothing, hit candidates) is re-run over a sliding window of
the last `history_s` seconds, and a frame's result is frozen once `latency_s` of newer frames
exist. Rally state, hit sequence, speeds and distances are accumulated from the frozen frames.
The result for frame N is therefore returned by the push of frame N + latency_frames; a video
delayed by that many frames lines up exactly with the updates. Memory use is constant.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .challenge import LandingDetector, describe, sequence_events
from .court import SCENE_SPANS, CameraFollower, Court, scene_court, scene_frames
from .events import SHOT_LABELS, SPEED_KEYS, HitSequencer, hit_candidates, hit_scores, set_flight
from .highlights import public_awards
from .models import Models, load_models
from .players import detect_due, detect_stride, reacquire_frames, recourt, SlotTracker, finalize_tracks, smooth_window
from .render import HUD, Overlay
from .shuttle import SEQ_LEN, CutDetector, NetPrep, RollingBackground, ShuttleStream, clean_trajectory, court_shuttle, gap_frames, to_net_rgb

MAX_GAP_S = 1.0     # a player unseen for up to this long is interpolated


def default_names(names, n):
    """["A", "B"] or "A;B" / "A,B;C,D" (near side first, each side left to right) -> n names."""
    if isinstance(names, str):
        names = [x.strip() for side in names.split(";") for x in side.split(",") if x.strip()]
    names = list(names or [])
    return (names + [f"P{i + 1}" for i in range(len(names), n)])[:n]


def public_hit(hit, names, fps, preview=None):
    """Internal hit record -> the JSON-friendly form used in updates and stats files.
    preview: provisional speed fields to use while the hit has no final speed yet.
    speed_unmeasured: the flight after this hit is known but could not be timed (see
    HitSequencer._followed) - no speed will come, and a provisional one sent before is void."""
    out = dict(id=hit["id"], frame=hit["frame"], time_s=round(hit["frame"] / fps, 2), slot=hit["slot"],
               player=names[hit["slot"]], rally=hit["rally"], inferred=bool(hit["inferred"]),
               court_xy=[round(v, 2) for v in hit["court_xy"]], shuttle_xy=[round(v, 1) for v in hit["shuttle_xy"]],
               height_m=round(hit["height_m"], 2))
    if "speed_kmh" in hit or "shot" in hit:
        out.update({k: round(hit[k], 2) for k in SPEED_KEYS if k in hit})
        if "shot" in hit:
            out.update(shot=hit["shot"], target_xy=[round(v, 2) for v in hit["target_xy"]])
    if hit.get("untimed"):
        out["speed_unmeasured"] = True
    elif "speed_kmh" not in hit and "shot" not in hit and preview:
        out.update({k: round(preview[k], 2) for k in SPEED_KEYS if k in preview}, speed_provisional=True)
        if "shot" in preview:
            out["shot"] = preview["shot"]
    return out


def player_state(slot, name, valid, court_xy, box, distance_m):
    return dict(slot=slot, name=name, valid=bool(valid),
                court_xy=[round(float(v), 3) for v in court_xy] if valid else None,
                box=[round(float(v), 1) for v in box] if valid else None,
                distance_m=round(float(distance_m), 2))


def analysis_step(fps):
    """Every how many frames of a source are analysed: all of them up to 40 fps, every 2nd at 50/60 fps.
    TrackNet learnt the shuttle at 25-30 fps; at 60 fps it moves half as far between frames, gaps in
    its track are twice as many frames, and on a club recording two thirds of the hits (with their
    speeds) were lost. Analysing every 2nd frame also halves the work, so 60 fps runs in real time."""
    return max(1, int(round(fps / 30.0))) if fps > 40 else 1


@dataclass
class LiveUpdate:
    """Everything known about one frame, `latency_frames` after it was pushed."""
    frame_index: int
    time_s: float                       # frame_index / fps
    players: list                       # per slot: slot, name, valid, court_xy [m], box [px], distance_m
    shuttle_xy: list | None             # [x, y] in source pixels, None when not visible
    events: list                        # {"type": "hit" | "hit_update" | "hit_removed" | "landing", ...fields}
    n_hits: int                         # hits reported so far
    last_speed_kmh: float | None        # speed of the latest hit whose speed is known
    max_speed_kmh: float | None
    rally: int
    timestamp: float | None = None      # whatever was passed to push() for this frame
    tag: Any = field(default=None, repr=False)

    def to_dict(self):
        d = {k: getattr(self, k) for k in ("frame_index", "time_s", "timestamp", "players", "shuttle_xy",
                                           "events", "n_hits", "last_speed_kmh", "max_speed_kmh", "rally")}
        return d


class _Done:
    """An already finished job (same interface as the Future of a background resize)."""

    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class LiveAnalyzer:
    """
    frame_size   (width, height) of the frames you will push.
    fps          real frame rate of the stream; every frame must be pushed (TrackNet needs
                 consecutive frames, ideally >= 30 fps).
    court        Court, 4 image corners (far-left, far-right, near-right, near-left), "x,y,..." or a
                 JSON path. The camera must not move afterwards.
    players      2 (singles) or 4 (doubles). names: near side first, each side left to right.
    latency_s    delay between a frame and its result. ~1.3 s reproduces whole-clip analysis;
                 smaller is possible at the cost of a few differing hits. Raised to the smallest
                 delay that leaves positions intact: 0.6 s at 30 fps (18 frames), 0.64 s at 25 fps.
    history_s    length of the sliding window that is re-examined.
    detect_fps   person detections per second. Default (None): 5 for singles (every 6th frame at
                 30 fps), 10 for doubles; 0 = every frame. Positions and boxes in between are
                 interpolated, so every frame still gets a smooth result, and the detector also runs
                 in between while identities are at risk (start, a player lost, two partners
                 overlapping). The shuttle (TrackNet) is always tracked on every frame.
    player_stride  run the person detector every N-th frame; overrides detect_fps. Capped so a frame
                 is never final before the detection after it has run (latency).
    background   fixed 288x512 RGB background for TrackNet (e.g. the empty court). Default: a
                 rolling median of the stream, which needs a few seconds to settle.
    models       shared `load_models(...)` result; otherwise loaded from weights/device.
    """

    def __init__(self, frame_size, fps, court, players=2, names=None, *, latency_s=1.3, history_s=10.0,
                 player_stride=None, detect_fps=None, background=None, models: Models | None = None, weights=None, device=None,
                 detector=None, shuttle_stride=SEQ_LEN, exact_tail=False, local_search=True, perspective_height=False):
        self.wh = (int(frame_size[0]), int(frame_size[1]))
        self.fps = float(fps)
        self.court = Court.coerce(court)
        if self.court is None:
            raise ValueError("court is required: pass corners or use Court.detect(frames)")
        self.court = self.court.fresh()     # scenes found in this stream are kept on this copy
        self.courts = [dict(frame=0, corners=self.court.corners, fit=None)]     # one per camera position so far
        self._scene = dict(start=0, tries=[SCENE_SPANS[0]], frames={}, job=None, measure=True)
        self._court_fit = None              # how well the current court fits its own scene
        self._court_pool = None
        self._follower, self._follow_job = CameraFollower(), None      # (first frame the answer is for, job)
        self._follow_every = max(8, int(round(0.5 * float(fps))))
        self.n_players = int(players)
        self.names = default_names(names, self.n_players)
        self.models = models or load_models(weights, device, detector=detector)
        self.models.warmup(self.wh)
        hold = SEQ_LEN * (2 if exact_tail else 1) + 1       # frames TrackNet may hold back, +1 for the resize pipeline
        # a frame's smoothed position needs half a smoothing window of later detections: below
        # hold + that half (18 frames = 0.6 s at 30 fps) distances and speeds drift from the full result
        self.latency_frames = max(hold + 4, hold + smooth_window(self.fps) // 2, int(round(latency_s * self.fps)))
        self._margin = self.latency_frames - hold
        self.player_stride = min(max(1, int(player_stride or detect_stride(fps, detect_fps, players))), max(1, self._margin))
        self._scene_start = 0                               # detection rhythm restarts at every cut
        self._window = max(int(round(history_s * self.fps)), 3 * self.latency_frames)
        self._context = int(round(3.0 * self.fps))          # frames re-examined before the first non-final one
        self._final = None                                  # post-processed arrays of the window's final frames
        self._small = None                                  # resize of the previous frame, still running
        self._diag = float(np.hypot(*self.wh))
        self._max_gap_s = MAX_GAP_S

        self.tracker = SlotTracker(self.n_players, self.court, keep_records=False,
                                   reacquire_after=reacquire_frames(self.fps), fps=self.fps,
                                   appearance=getattr(self.models, "appearance", None),
                                   local_detector=getattr(self.models.detector, "detect_local", None) if local_search else None,
                                   perspective_height=perspective_height)
        self.stream = ShuttleStream(self.models.tracknet, self.wh, background, stride=shuttle_stride,
                                    exact_tail=exact_tail, all_blobs=True)
        self._bg = None if background is not None else RollingBackground(self.fps, device=self.models.device)
        self.seq = HitSequencer(self.n_players, self.fps, frame_h=self.wh[1])
        self.cut_detector = CutDetector()
        self.cuts = []              # frames where a new scene starts (footage edited together), within the window
        self._all_cuts = []         # every cut since the start
        self.landing = LandingDetector(self.court, self.n_players, self.names, self.fps, self.wh)

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="badminton-resize")
        self._prep = NetPrep(self.models.device)        # on CUDA: both shrinks on the GPU, in this thread
        self.t = 0                  # frames pushed
        self._base = 0              # absolute frame of the first element of the window buffers
        self._records = []          # per frame: tracker output
        self._raw = []              # per frame: every blob TrackNet found (shorter than _records: TrackNet lags)
        self._meta = deque()        # (timestamp, tag) of frames not yet returned
        self._committed = 0         # frames below this are final
        self._ready = deque()       # final per-frame states not yet returned
        self._emitted = 0
        self._dist = np.zeros(self.n_players)
        self._events = []           # (due frame, event dict) waiting to be reported
        self._preview = {}          # hit frame -> provisional speed fields from the look-ahead
        self._preview_sent = {}     # hit id -> provisional speed already reported
        self.n_hits = 0
        self.last_speed_kmh = None
        self.max_speed_kmh = None
        self._speed_frame = -1
        self._speed_id, self._final_speed = None, (-1, None)     # who set last_speed_kmh; the latest final speed
        self._rally = 0

    # ------------------------------------------------------------------ input
    def seed_background(self, frames_bgr):
        """Optional: give TrackNet's background a head start with frames seen before the stream
        (e.g. the ones used for court calibration)."""
        if self._bg is not None:
            self._bg.seed([self._prep(f)[0] for f in frames_bgr])

    def push(self, frame_bgr, timestamp=None, tag=None):
        """Feed the next frame. -> LiveUpdate for frame (this one - latency_frames), or None while
        warming up. `timestamp` and `tag` come back untouched on that frame's update (keep the
        frame itself in `tag` if you want to draw on it)."""
        idx = self.t
        if self._prep.gpu:
            small, grey = self._prep(frame_bgr)
            small_job = _Done(small)
        else:
            grey, small_job = None, self._pool.submit(to_net_rgb, frame_bgr)       # resized in the background
        if self.cut_detector.push(frame_bgr, grey):
            self.cuts.append(idx)
            self._all_cuts.append(idx)
            self.tracker.reset()
            self._scene_start = idx
            self._scene = dict(start=idx, tries=list(SCENE_SPANS), frames={}, job=None, measure=False)
            self._follow_job = None
        if self._scene is not None:
            self._watch_court(frame_bgr, idx)
        else:
            self._follow_camera(frame_bgr, idx)
        prev, self._small = self._small, small_job                                  # consumed by the next push
        if self.tracker.court.hidden:                   # the camera shows something else: nobody there is a player
            rec = self.tracker.skip()
        elif detect_due(idx, self._scene_start, self.player_stride) or self.tracker.wants_detection():
            rec = self.tracker.detect(frame_bgr, self.models.detector)
            for a, b, back in self.tracker.swaps:     # partners' names were swapped: not yet final frames too
                for k in range(max(len(self._records) - back + 1, self._committed - self._base, 0), len(self._records)):
                    r = self._records[k]
                    if r is not None:
                        r = list(r)
                        r[a], r[b] = r[b], r[a]
                        self._records[k] = r
        else:
            rec = self.tracker.skip()
        self._records.append(rec)
        self._meta.append((timestamp, tag))

        self.t += 1
        if prev is not None:
            self._feed_shuttle(prev.result(), idx - 1)
        return self._emit(final=False)

    def _use_court(self, found, frame):
        """From `frame` on (or the first frame not final yet) the court is `found`. -> that frame"""
        at = max(frame, self._committed)
        self.court.add_scene(at, found)
        old = self.tracker.court
        self.tracker.change_court(found)
        for i in range(max(0, at - self._base), len(self._records)):
            self._records[i] = recourt(self._records[i], found, old)
        return at

    def _follow_camera(self, frame_bgr, idx):
        """Twice a second, in a background thread: has the camera been moved? (see CameraFollower)"""
        if self._follow_job is not None:
            at, job = self._follow_job
            if not job.done() and idx - at < 6:
                return
            answer, self._follow_job = job.result(), None
            court = self.tracker.court
            if isinstance(answer, Court):
                back = court.hidden
                # the move happened somewhere between the two checks: switch half-way
                self._use_court(answer, at if back else at - self._follow_every // 2)
                if back:
                    self.tracker.reset()                # who is where is settled afresh, by their looks
            elif answer == "lost" and not court.hidden:
                gone = court.fresh()
                gone.hidden = True
                self._use_court(gone, at - 2 * self._follow_every)
                for i in range(max(0, at - 2 * self._follow_every - self._base, self._committed - self._base), len(self._records)):
                    self._records[i] = [None] * self.n_players
                self.tracker.reset()
        elif idx % self._follow_every == 0:
            if self._court_pool is None:
                self._court_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="badminton-court")
            self._follow_job = (idx, self._court_pool.submit(self._follower.check, frame_bgr.copy(), self.tracker.court))

    def _watch_court(self, frame_bgr, idx):
        """After a cut the camera may show the court somewhere else (footage edited together, a
        broadcast changing angle). A few frames of the new scene are checked against the current
        court in a background thread; if they do not fit, the court is detected afresh and used
        from the cut on - or, if frames of the new scene are final by then, from the first frame
        that is not. Too few visible lines: tried again with later frames, then left alone."""
        sc = self._scene
        if sc["job"] is not None:
            if not sc["job"].done():
                return
            found, fit = sc["job"].result()
            sc["job"] = None
            if sc["measure"]:                               # start of the stream: only how well the given court fits
                self._court_fit, self.courts[0]["fit"], self._scene = fit, fit, None
                return
            if found is not None:
                at = self._use_court(found, sc["start"])
                self.courts.append(dict(frame=at, corners=found.corners, fit=round(fit, 3)))
                self._court_fit = fit
                self._follower.reset()
            if found is not None or fit is not None or len(sc["tries"]) == 1:
                self._scene = None
                return
            sc["tries"].pop(0)
        span, off = sc["tries"][0], idx - sc["start"]
        if off in scene_frames(span):
            sc["frames"][off] = frame_bgr.copy()
        if off >= span:
            frames = [sc["frames"][o] for o in scene_frames(span) if o in sc["frames"]]
            sc["frames"] = {}
            if not frames:                                  # none of this try's frames kept: next try, or give up
                if len(sc["tries"]) > 1:
                    sc["tries"].pop(0)
                else:
                    self._scene = None
                return
            if self._court_pool is None:
                self._court_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="badminton-court")
            current = self.court.at(idx)
            if sc["measure"]:
                sc["job"] = self._court_pool.submit(lambda: (None, current.fit(frames)))
            else:
                sc["job"] = self._court_pool.submit(scene_court, current, frames, self._court_fit, fast=True)

    def _feed_shuttle(self, small, idx):
        if self._bg is not None:
            self._bg.add(small, idx)
            if (idx + 1) % self.stream.stride == 0 or self.stream._bg is None:
                bg = self._bg.poll(idx)
                if bg is not None:
                    self.stream.set_background(bg)
        res = self.stream.push(small)
        if res:
            self._raw.extend(r[2] for r in res)
            self._commit(final=False)

    def flush(self):
        """End of stream: -> the updates for the last latency_frames frames."""
        if self._small is not None:
            small, self._small = self._small.result(), None
            self._feed_shuttle(small, self.t - 1)
        self._raw.extend(r[2] for r in self.stream.flush())
        self._commit(final=True)
        out = []
        while True:
            u = self._emit(final=True)
            if u is None:
                return out
            out.append(u)

    # ------------------------------------------------------------------ internals
    def _commit(self, final):
        n = len(self._raw)
        horizon = self._base + n - (0 if final else self._margin)
        if horizon <= self._committed or n == 0:
            return
        base = self._base
        # Frames below _committed never change again: keep their post-processed values and redo only
        # the tail, starting a few seconds earlier so that the first new frame has its full context.
        c0 = self._committed - base
        a = max(0, c0 - self._context) if self._final is not None else 0
        self.cuts = [c for c in self.cuts if c > base - 1]
        local = [c - base - a for c in self.cuts]           # scene starts inside the part being redone
        pl = finalize_tracks(self._records[a:n], self.fps, self._max_gap_s, breaks=local, hold=self.player_stride - 1, court=self.court,
                             frame0=base + a)
        sh, _ = clean_trajectory(court_shuttle(self._raw[a:], pl, self._diag, self.fps, local), self._diag,
                                 max_gap=gap_frames(self.fps), breaks=local)
        score = hit_scores(sh, self.fps, self.wh[1], breaks=local)
        if a > 0:
            old_sh, old_pl, old_score = self._final
            k = c0 - a
            sh = np.concatenate([old_sh[:c0], sh[k:]])
            score = np.concatenate([old_score[:c0], score[k:]])
            pl = [dict({key: np.concatenate([o[key][:c0], p[key][k:]]) for key in ("xy", "box", "valid")},
                       step=np.concatenate([o["step"][:c0 - 1], p["step"][k - 1:]])) for o, p in zip(old_pl, pl)]
        cands = hit_candidates(score, sh, pl, self.fps)
        events = sequence_events(self.seq, self.landing, score, cands, sh, pl, self._committed, horizon, base,
                                 self.cuts, final)
        # look ahead: sequence the candidates that are not final yet on a copy, only for their speeds
        ahead = self.seq.fork()
        for i in cands:
            if base + i >= horizon:
                ahead.add(i, score[i], sh, pl, base)
        # ...and if nobody plays the last shot, where it comes down: a first look at the touchdown
        # (0.2 s of rest is enough here) types a rally-winning smash in time for its effect on screen
        last = ahead.hits[-1] if ahead.hits else None
        if last is not None and "shot" not in last and last["frame"] >= base:
            det = self.landing
            for i in range(last["frame"] - base + det.min_flight, n - det.min_rest - 2):
                found = det._touchdown(sh, i, min(i + det.w, n - 1), pl)
                if found is not None:
                    at = i + found[0]
                    set_flight(last, self.court.at(base + at).to_court([found[1]])[0], 0.0, (base + at - last["frame"]) / self.fps)
                    break
        self._preview = {h["frame"]: {k: h[k] for k in SPEED_KEYS + ("shot",) if k in h} for h in ahead.hits if "speed_kmh" in h}
        for kind, item in events:
            body = dict(item) if kind == "landing" else public_hit(item, self.names, self.fps, self._preview.get(item["frame"]))
            if body.get("speed_provisional"):
                self._preview_sent[item["id"]] = body["speed_kmh"]
            self._events.append((item["frame"], dict(type=kind, **body)))
        for hit in self.seq.hits[-2:]:              # final hits still waiting for a speed: report the preview
            pv = self._preview.get(hit["frame"])
            if "speed_kmh" not in hit and not hit.get("untimed") and pv and abs(self._preview_sent.get(hit["id"], -1e9) - pv["speed_kmh"]) >= 1.0:
                self._preview_sent[hit["id"]] = round(pv["speed_kmh"], 2)
                self._events.append((hit["frame"], dict(type="hit_update", **public_hit(hit, self.names, self.fps, pv))))
        for f in range(self._committed, horizon):
            j = f - base
            if j >= 1:
                for s in range(self.n_players):
                    self._dist[s] += pl[s]["step"][j - 1]
            self._ready.append((
                [player_state(s, self.names[s], pl[s]["valid"][j], pl[s]["xy"][j], pl[s]["box"][j], self._dist[s])
                 for s in range(self.n_players)],
                None if np.isnan(sh[j, 0]) else [round(float(sh[j, 0]), 1), round(float(sh[j, 1]), 1)],
            ))
        self._committed = horizon
        drop = max(0, min(n - self._window, self._committed - self._base - 1))
        if drop > 0:
            del self._records[:drop], self._raw[:drop]
            self._base += drop
        self._final = (sh[drop:], [{key: p[key][drop:] for key in ("xy", "box", "valid", "step")} for p in pl], score[drop:])

    def _emit(self, final):
        e = self._emitted
        if e >= self._committed or (not final and e > self.t - 1 - self.latency_frames):
            return None
        players, shuttle = self._ready.popleft()
        timestamp, tag = self._meta.popleft()
        events, later = [], []
        for due, ev in self._events:
            if due <= e:
                events.append(ev)
            else:
                later.append((due, ev))
        self._events = later
        for ev in events:
            if ev["type"] == "hit":
                self.n_hits += 1
            elif ev["type"] == "hit_removed":
                self.n_hits -= 1
                continue
            self._rally = max(self._rally, ev["rally"])
            if ev.get("speed_unmeasured") and ev["id"] == self._speed_id:
                self._speed_frame, self.last_speed_kmh = self._final_speed   # its provisional speed is void
                self._speed_id = None
            if "speed_kmh" in ev:
                if not ev.get("speed_provisional") and ev["frame"] >= self._final_speed[0]:
                    self._final_speed = (ev["frame"], ev["speed_kmh"])
                if not ev.get("speed_provisional"):
                    self.max_speed_kmh = max(self.max_speed_kmh or 0.0, ev["speed_kmh"])
                if ev["frame"] >= self._speed_frame:
                    self._speed_frame, self.last_speed_kmh, self._speed_id = ev["frame"], ev["speed_kmh"], ev["id"]
        self._emitted += 1
        return LiveUpdate(frame_index=e, time_s=round(e / self.fps, 3), players=players, shuttle_xy=shuttle,
                          events=events, n_hits=self.n_hits, last_speed_kmh=self.last_speed_kmh,
                          max_speed_kmh=self.max_speed_kmh, rally=self._rally, timestamp=timestamp, tag=tag)

    # ------------------------------------------------------------------ output helpers
    @property
    def hits(self):
        """Every hit so far (including ones not yet reported by an update)."""
        return [public_hit(h, self.names, self.fps) for h in self.seq.hits]

    def summary(self):
        """Running totals in the same shape as the offline stats file."""
        players = [dict(name=self.names[s], distance_m=round(float(self._dist[s]), 2)) for s in range(self.n_players)]
        hits, landings = self.hits, [dict(ld) for ld in self.landing.landings]
        return dict(fps=self.fps, frames=self._emitted, court_corners=self.court.corners, courts=list(self.courts),
                    players=players, hits=hits, challenges=landings, awards=public_awards(hits, players, self.names, landings),
                    cuts=list(self._all_cuts),
                    latency_frames=self.latency_frames, player_stride=self.player_stride,
                    detect_fps=round(self.fps / self.player_stride, 2),
                    local_search=self.tracker.search_stats(),
                    detections_per_s=round(self.tracker.n_updates * self.fps / max(self.t, 1), 2))


class LiveRenderer:
    """Draws the broadcast-style HUD for live updates.

        hud = LiveRenderer(live)                     # or out_wh=(1280, 720) to draw on smaller frames
        update = live.push(frame, tag=frame)
        if update: shown = hud.draw(update.tag, update)
    """

    def __init__(self, analyzer: LiveAnalyzer, out_wh=None, labels=None, font_path=None, total_dist_max=None):
        hud = HUD(out_wh or analyzer.wh, analyzer.court, analyzer.names, total_dist_max, src_wh=analyzer.wh,
                  font_path=font_path, labels=labels)
        self.overlay = Overlay(hud, analyzer.fps)
        self._shot_frame = -1

    def draw(self, frame_bgr, update: LiveUpdate):
        """Draws in place on frame_bgr (the frame the update belongs to) and returns the image."""
        hits = [ev for ev in update.events if ev["type"] == "hit"]
        banner = next(((*describe(ev), ev["shuttle_xy"]) for ev in update.events if ev["type"] == "landing"), None)
        typed = [ev for ev in update.events if ev["type"] in ("hit", "hit_update") and ev.get("shot")]
        shot = max(typed, key=lambda ev: ev["frame"]) if typed else None
        if shot is not None and shot["frame"] >= self._shot_frame:
            self._shot_frame = shot["frame"]
            shot = (shot["slot"], SHOT_LABELS[shot["shot"]], shot["shot"])
        else:
            shot = None
        return self.overlay.draw(frame_bgr, update.frame_index, update.time_s, update.players, update.shuttle_xy,
                                 hits, update.n_hits, update.last_speed_kmh, banner, shot)
