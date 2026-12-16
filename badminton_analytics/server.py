"""HTTP + WebSocket service around the live engine, and the demo page.

    badminton-analytics serve --samples ./videos          # http://127.0.0.1:8000

A session pulls a video source (sample file, upload, or rtsp/rtmp/http URL), runs LiveAnalyzer on
it in a thread and publishes
    WS   /api/sessions/{id}/ws          one JSON message per frame (LiveUpdate.to_dict() + perf)
    GET  /api/sessions/{id}/preview.mp4  annotated video, H.264 in fragmented MP4 (1-2 Mbit/s; for MSE players)
    GET  /api/sessions/{id}/preview.mjpg annotated video (HUD drawn server-side, MJPEG)
    GET  /api/highlights                 every saved replay (slow-motion clip of a rally's best shot)
    GET  /api/challenges                 every saved in/out call (kept on disk across sessions and restarts)
    GET  /api/challenges/{session}/{run}/{file}   its evidence: still (.jpg) and clip (.mp4)
    GET  /api/sessions/{id}              status + running totals
See docs/INTEGRATION.md for the message format.
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import shutil
import queue
import threading
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .challenge import ChallengeRecorder
from .highlights import HighlightRecorder
from .court import LINES, NET_Y, Court, W, _score, detect_court
from .live import LiveAnalyzer, LiveRenderer, analysis_step, default_names
from .models import load_models
from .pipeline import calibrate_file
from .shuttle import pick_device
from .video import CODEC, VideoStream

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts", ".m4v")
URL_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "srt://")
MAX_UPLOAD = 2 << 30
PREVIEW_CUSHION_S = 0.25    # the preview is shown this much later than the analysis delivers it, at an even pace
PREVIEW_QUEUE = 24          # preview frames waiting to be shown (~0.8 s at 30 fps)


def _release_memory():
    """Return freed heap pages to the OS (glibc keeps them otherwise: the server's RSS crept up by
    100-400 MB per session), and the GPU memory PyTorch keeps cached for reuse (an idle server held
    ~1.3 GB of VRAM after three sessions, ~0.46 GB once released)."""
    import ctypes
    import gc
    import sys
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class SessionRequest(BaseModel):
    source: str = Field(description='"sample:<file>", "upload:<id>" or a stream URL (rtsp/rtmp/http...)')
    players: int = 2
    names: list[str] | None = None
    court: list[list[float]] | None = Field(None, description="4 image corners: far-left, far-right, near-right, near-left; omit to auto-detect")
    latency_s: float = 1.3
    detect_fps: float | None = Field(None, description="person detections per second (positions in between are interpolated); "
                                     "null = 5 for singles, 10 for doubles; 0 = every frame")
    player_stride: int | None = Field(None, description="detect players every N-th frame; overrides detect_fps")
    realtime: bool = Field(True, description="pace file sources at their frame rate, like a live feed")
    loop: bool = Field(False, description="restart file sources when they end")
    preview_width: int = Field(1280, ge=320, le=1920)
    preview_kbps: int = Field(2500, ge=300, le=20000, description="upper limit of the H.264 preview's bit rate")


class CourtRequest(BaseModel):
    source: str
    court: list[list[float]] | None = None


class Session:
    def __init__(self, sid, req: SessionRequest, path, is_file, app_cfg, loop):
        self.id, self.req, self.path, self.is_file, self.cfg, self.loop = sid, req, path, is_file, app_cfg, loop
        self.status, self.error = "starting", None
        self.info, self.totals = {}, {}
        self.challenges = []                 # landings whose evidence is ready (with URLs)
        self.dir = os.path.join(app_cfg["library"], sid)     # kept after the session: the challenge library
        self.run = 0
        self.rec = None
        self.hl = None
        self.highlights = []
        self._court = None                   # the court last told to clients
        self.created = time.time()
        self.stop = threading.Event()
        self.subs = set()                    # asyncio queues of connected websockets
        self.jpeg, self.jpeg_seq = None, 0
        self.viewers = 0                     # open previews: the preview is drawn only while > 0
        self.mjpeg_viewers = 0               # ...those of them that want JPEGs
        self.video = VideoStream(loop, req.preview_kbps)
        self._render_q = queue.Queue(maxsize=PREVIEW_QUEUE)
        self.preview_dropped = 0             # preview frames skipped because drawing fell behind
        self.thread = threading.Thread(target=self._guard, daemon=True, name=f"session-{sid}")
        self.thread.start()

    # ---------------------------------------------------------------- publishing
    def describe(self):
        return dict(id=self.id, status=self.status, error=self.error, source=self.req.source, **self.info,
                    totals=self.totals, challenges=self.challenges, ws=f"/api/sessions/{self.id}/ws", preview=f"/api/sessions/{self.id}/preview.mjpg",
                    video=None if self.video.exe is None else f"/api/sessions/{self.id}/preview.mp4", video_codec=CODEC)

    def _publish(self, msg):
        def put():
            for q in list(self.subs):
                if q.full():
                    q.get_nowait()          # a slow client loses its oldest message, not the newest
                q.put_nowait(msg)
        try:
            self.loop.call_soon_threadsafe(put)
        except RuntimeError:                # the server is shutting down
            pass

    def _set_status(self, status, error=None):
        self.status, self.error = status, error
        self._publish(dict(type="status", status=status, error=error))

    # ---------------------------------------------------------------- worker
    def _guard(self):
        error = None
        try:
            self._run()
        except Exception as e:  # report to clients instead of dying silently in a thread
            error = f"{type(e).__name__}: {e}"
        # a finished session stays listed for a while: let go of its JPEG ring buffers (~100 MB at
        # 1080p) now and hand the freed heap back to the system - before the final status, which
        # clients take as "this slot is free"
        self.rec = self.hl = None
        self.video.close()
        _release_memory()
        if error is not None:
            self._set_status("error", error)
        elif self.status != "error":
            self._set_status("stopped" if self.stop.is_set() else "finished")

    def _render_loop(self, hud_holder, fps):
        """Draws and encodes each preview frame as soon as its update exists, then shows it at a
        steady pace: frame i of a run at anchor + i / fps + PREVIEW_CUSHION_S. The analysis
        thread hands out updates unevenly (a frame with both models costs far more than one with
        neither, and the CPU clocks down while the process idles), so showing each update the
        moment it exists made the picture stall and then jump. Only the preview is paced; the
        WebSocket messages still go out as soon as they are ready."""
        anchor, last_index = None, None
        while True:                           # ends on the None the session sends last - not on `stop`:
            item = self._render_q.get()       # leaving early would let the queue fill and block the session for good
            if item is None:
                return
            frame, update = item
            try:
                img = hud_holder[0].draw(frame, update)
            except Exception:                 # a frame that cannot be drawn must not end the preview (and with
                continue                      # it, its queue full, the session)
            self.video.write(img, update.frame_index, fps)     # its players keep their own pace
            if not self.mjpeg_viewers:
                anchor = None
                continue
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            now, i = time.monotonic(), update.frame_index
            if anchor is None or last_index is None or i < last_index:          # first frame, or the source looped
                anchor = now - i / fps
            elif self._render_q.qsize() > PREVIEW_QUEUE // 3:
                # the analysis stalled (which moved the clock back) and has caught up since: show the
                # backlog ~1.4x faster, or the queue stays full and drops most frames from then on
                anchor -= 0.3 * (i - last_index) / fps
            last_index = i
            due = anchor + i / fps + PREVIEW_CUSHION_S
            if due < now - 0.1:               # fell behind for good (slow machine): restart the clock here
                anchor, due = now - i / fps - PREVIEW_CUSHION_S, now
            if due > now and not self.stop.is_set():
                time.sleep(min(due - now, 1.0))
            self.jpeg, self.jpeg_seq = buf.tobytes(), self.jpeg_seq + 1

    def _read_loop(self, cap, out, fps, pwh, wh, step=1):
        """Decode (and pace file sources like a live feed) off the analysis thread; every step-th
        frame goes on, at fps (the analysed rate). None = end."""
        t_start, n, k = time.time(), 0, 0
        while not self.stop.is_set():
            k += 1
            if (k - 1) % step:                 # skipped frame: decoded (needed for the next ones), not converted
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            if self.is_file and self.req.realtime:
                wait = t_start + n / fps - time.time()
                if wait > 0:
                    time.sleep(wait)
            preview = None
            if self.viewers:                  # nobody watching the preview: neither shrunk nor drawn
                preview = cv2.resize(frame, pwh, interpolation=cv2.INTER_LINEAR) if pwh[0] != wh[0] else frame.copy()
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]    # kept for challenge evidence
            n += 1
            while not self.stop.is_set():
                try:
                    out.put((frame, preview, jpeg), timeout=0.2)
                    break
                except queue.Full:
                    continue
        out.put(None)

    def _run(self):
        req = self.req
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError("cannot open video source")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not 5 <= fps <= 240:
            fps = 30.0
        wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        # court: given, or calibrate (a file is sampled across its length, a stream on its first seconds)
        self._set_status("calibrating")
        court, score, calib = Court.coerce(req.court), None, []
        if court is None:
            if self.is_file:
                court, score, calib, _ = calibrate_file(cap)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                for _ in range(int(3 * fps)):
                    ok, fr = cap.read()
                    if not ok or self.stop.is_set():
                        break
                    calib.append(fr)
                calib = calib[::max(1, len(calib) // 25)]
                if not calib:
                    raise RuntimeError("no frames could be read from the source")
                court, score = Court.detect(calib)

        models = load_models(self.cfg["weights"], self.cfg["device"], yolo=self.cfg.get("yolo"))
        source_fps, step = fps, analysis_step(fps)
        fps = fps / step                     # 50/60 fps sources are analysed at 25/30 fps
        pw = min(req.preview_width, wh[0])
        pwh = (pw, int(round(wh[1] * pw / wh[0] / 2)) * 2)
        hud_holder = [None]
        threading.Thread(target=self._render_loop, args=(hud_holder, fps), daemon=True).start()
        names = default_names(req.names, req.players)

        first = True
        while first or (req.loop and self.is_file and not self.stop.is_set()):
            if not first:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            first = False
            live = LiveAnalyzer(wh, fps, court, req.players, names, latency_s=req.latency_s,
                                player_stride=req.player_stride, detect_fps=req.detect_fps, models=models)
            live.seed_background(calib)
            hud_holder[0] = LiveRenderer(live, out_wh=pwh)
            self.run += 1
            self.rec = ChallengeRecorder(live, os.path.join(self.dir, str(self.run)), on_ready=self._challenge_ready)
            self.hl = HighlightRecorder(live, os.path.join(self.dir, str(self.run)), on_ready=self._highlight_ready)
            self.info = dict(fps=round(fps, 3), source_fps=round(source_fps, 3), frame_size=list(wh), players=req.players, names=names,
                             court_corners=court.corners, court_fit=score, device=models.device,
                             player_stride=live.player_stride, detect_fps=round(fps / live.player_stride, 2),
                             latency_frames=live.latency_frames, latency_s=round(live.latency_frames / fps, 2))
            self._publish(dict(type="hello", **self.describe()))
            self._set_status("running")
            t_start, n, busy = time.time(), 0, 0.0
            frames = queue.Queue(maxsize=8)
            threading.Thread(target=self._read_loop, args=(cap, frames, fps, pwh, wh, step), daemon=True).start()
            while True:
                item = frames.get()
                if item is None:
                    break
                frame, preview, jpeg = item
                t0 = time.perf_counter()
                update = live.push(frame, timestamp=time.time(), tag=(preview, jpeg))
                busy += time.perf_counter() - t0
                n += 1
                if update is not None:
                    self._deliver(update, n, busy, t_start, live)
            for update in live.flush():
                self._deliver(update, n, busy, t_start, live)
            self.rec.close()
            self.hl.close()
            self.totals = dict(live.summary(), frames_in=n, challenges=[c for c in self.challenges if c["run"] == self.run])
            self._publish(dict(type="end", summary=self.totals))
        self._render_q.put(None)
        cap.release()

    def _challenge_ready(self, ld):
        base = f"/api/challenges/{self.id}/{self.run}/"
        meta = os.path.splitext(ld["image"])[0] + ".json"
        ld = dict(ld, session=self.id, run=self.run, source=self.req.source.split(":", 1)[-1], saved_at=time.time(),
                  image=base + os.path.basename(ld["image"]), video=base + os.path.basename(ld["video"]))
        ld.pop("type", None)
        with open(meta, "w", encoding="utf-8") as f:       # written last: a listed challenge is complete
            json.dump(ld, f, ensure_ascii=False)
        self.challenges.append(ld)
        self._publish({**ld, "type": "challenge"})

    def _highlight_ready(self, hit):
        base = f"/api/challenges/{self.id}/{self.run}/"
        meta = os.path.splitext(hit["image"])[0] + ".json"
        hit = dict(hit, session=self.id, run=self.run, source=self.req.source.split(":", 1)[-1], saved_at=time.time(),
                   image=base + os.path.basename(hit["image"]), video=base + os.path.basename(hit["video"]))
        hit.pop("type", None)
        with open(meta, "w", encoding="utf-8") as f:
            json.dump(hit, f, ensure_ascii=False)
        self.highlights.append(hit)
        self._publish({**hit, "type": "highlight"})

    def _deliver(self, update, n, busy, t_start, live):
        preview, jpeg = update.tag
        self.rec.feed_encoded(jpeg, update)
        self.hl.feed_encoded(jpeg, update)
        msg = update.to_dict()
        msg["type"] = "update"
        court = live.court.at(update.frame_index)
        if court is not self._court:            # the camera moved: new corners (null: turned away from the court)
            self._court = court
            msg["court_corners"] = None if court.hidden else court.corners
        msg["perf"] = dict(frames_in=n, analysis_ms=round(busy / n * 1000, 1), max_fps=round(n / max(busy, 1e-6), 1),
                           input_fps=round(n / max(time.time() - t_start, 1e-6), 1),
                           delay_s=round(time.time() - update.timestamp, 2), preview_dropped=self.preview_dropped)
        self._publish(msg)
        self.totals = dict(frames=update.frame_index + 1, n_hits=update.n_hits, last_speed_kmh=update.last_speed_kmh,
                           max_speed_kmh=update.max_speed_kmh, rally=update.rally,
                           players=[dict(name=p["name"], distance_m=p["distance_m"]) for p in update.players],
                           perf=msg["perf"])
        if preview is None:
            return
        try:
            self._render_q.put_nowait((preview, update))
        except queue.Full:
            self.preview_dropped += 1         # preview skips a frame; analysis never waits for drawing


def create_app(samples=None, weights=None, device=None, uploads=None, allow_local_paths=False, max_sessions=2,
               data="badminton_data", yolo=None):
    """samples: directory of demo videos offered on the page. uploads: where uploaded files go
    (default: a temp dir). allow_local_paths: let API callers open any file path on this machine.
    data: directory where challenge evidence is kept (the library shown on the page)."""
    import tempfile
    from contextlib import asynccontextmanager

    sessions: dict[str, Session] = {}

    @asynccontextmanager
    async def lifespan(_app):
        yield
        for s in sessions.values():
            s.stop.set()

    app = FastAPI(title="Badminton Analytics", version=__version__, lifespan=lifespan)
    library = os.path.join(os.path.abspath(data), "challenges")
    os.makedirs(library, exist_ok=True)
    cfg = dict(weights=weights, device=pick_device(device), library=library, yolo=yolo)
    samples = os.path.abspath(samples) if samples else None
    uploads = os.path.abspath(uploads) if uploads else tempfile.mkdtemp(prefix="badminton_uploads_")
    os.makedirs(uploads, exist_ok=True)
    calib_cache = {}

    def resolve(source: str):
        """-> (path or URL for OpenCV, is_file)."""
        kind, _, name = source.partition(":")
        if kind in ("sample", "upload") and name:
            root = samples if kind == "sample" else uploads
            path = os.path.join(root or "", os.path.basename(name))
            if not root or not os.path.isfile(path):
                raise HTTPException(404, f"unknown {kind}: {name}")
            return path, True
        if source.lower().startswith(URL_SCHEMES):
            return source, False
        if allow_local_paths and os.path.isfile(source):
            return source, True
        raise HTTPException(400, "source must be sample:<file>, upload:<id> or a stream URL")

    def calibration(source):
        """First frame + line mask + auto-detected court of a source (cached)."""
        if source not in calib_cache:
            path, is_file = resolve(source)
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise HTTPException(400, "cannot open video source")
            court, score, mask, frames = None, None, None, []
            try:
                if is_file:
                    court, score, frames, mask = calibrate_file(cap)
                else:
                    frames = [fr for ok, fr in (cap.read() for _ in range(60)) if ok][::3]
                    if frames:
                        court, score, _, mask = detect_court(frames)
            except RuntimeError:
                pass
            if not frames:                            # no court in the recording: its first frame, to mark the corners on
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, first = cap.read()
                frames = [first] if ok else []
            cap.release()
            if not frames:
                raise HTTPException(400, "no frames could be read from the source")
            if len(calib_cache) > 8:
                calib_cache.pop(next(iter(calib_cache)))
            calib_cache[source] = dict(frame=frames[0], mask=mask, court=court, score=score)
        return calib_cache[source]

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB_DIR, "index.html"))

    @app.get("/api/health")
    def health():
        return dict(status="ok", version=__version__, device=cfg["device"],
                    sessions=sum(s.thread.is_alive() for s in sessions.values()), max_sessions=max_sessions)

    @app.get("/api/samples")
    def list_samples():
        files = sorted(f for f in os.listdir(samples) if f.lower().endswith(VIDEO_EXT)) if samples else []
        return [dict(source=f"sample:{f}", name=f) for f in files]

    @app.post("/api/uploads")
    async def upload(file: UploadFile):
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in VIDEO_EXT:
            raise HTTPException(400, f"unsupported file type {ext or '?'}")
        name = uuid.uuid4().hex[:12] + ext
        size = 0
        with open(os.path.join(uploads, name), "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    f.close()
                    os.remove(os.path.join(uploads, name))
                    raise HTTPException(413, "file too large")
                f.write(chunk)
        return dict(source=f"upload:{name}", name=file.filename, bytes=size)

    @app.get("/api/frame")
    def frame(source: str, width: int = 1280):
        """A still of the source for the court-calibration view."""
        if width < 16:
            raise HTTPException(400, "width must be at least 16")
        fr = calibration(source)["frame"]
        if fr.shape[1] > width:
            fr = cv2.resize(fr, (width, int(fr.shape[0] * width / fr.shape[1])), interpolation=cv2.INTER_AREA)
        return Response(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), media_type="image/jpeg")

    @app.post("/api/court")
    def court(req: CourtRequest):
        """Auto-detect the court (court omitted) or check the given corners. Returns the corners,
        how well the court model agrees with the painted lines (0..1) and the projected lines."""
        cal = calibration(req.source)
        c = Court.coerce(req.court) if req.court else cal["court"]
        h, w = cal["frame"].shape[:2]
        if c is None:
            return dict(found=False, frame_size=[w, h], corners=None, score=None, lines=[])
        score = cal["score"] if not req.court else None
        if req.court and cal["mask"] is not None:
            score = float(_score(c, cv2.dilate(cal["mask"], np.ones((5, 5), np.uint8)) > 0, (h, w)))
        segs = [c.to_image([a, b]).ravel().round(1).tolist() for a, b in LINES]
        net = c.to_image([(0, NET_Y), (W, NET_Y)]).ravel().round(1).tolist()
        return dict(found=True, frame_size=[w, h], corners=c.corners, score=None if score is None else round(float(score), 3),
                    lines=segs, net=net)

    @app.post("/api/sessions")
    async def start(req: SessionRequest):
        if req.players not in (2, 4):
            raise HTTPException(400, "players must be 2 or 4")
        if req.court is not None and len(req.court) != 4:
            raise HTTPException(400, "court needs 4 corners")
        path, is_file = resolve(req.source)
        for sid in [k for k, s in sessions.items() if not s.thread.is_alive() and time.time() - s.created > 600]:
            sessions.pop(sid)
        if sum(s.thread.is_alive() for s in sessions.values()) >= max_sessions:
            raise HTTPException(429, f"{max_sessions} sessions already running; stop one first")
        sid = uuid.uuid4().hex[:10]
        sessions[sid] = Session(sid, req, path, is_file, cfg, asyncio.get_running_loop())
        return sessions[sid].describe()

    def get(sid) -> Session:
        if sid not in sessions:
            raise HTTPException(404, "no such session")
        return sessions[sid]

    @app.get("/api/sessions")
    def list_sessions():
        return [s.describe() for s in sessions.values()]

    @app.get("/api/sessions/{sid}")
    def status(sid: str):
        return get(sid).describe()

    @app.delete("/api/sessions/{sid}")
    def stop(sid: str):
        s = get(sid)
        s.stop.set()
        return dict(id=sid, status="stopping")

    @app.get("/api/sessions/{sid}/preview.mjpg")
    async def preview(sid: str):
        s = get(sid)

        async def frames():
            last = -1
            s.viewers += 1
            s.mjpeg_viewers += 1
            try:
                while s.thread.is_alive() or s.jpeg_seq != last:
                    if s.jpeg_seq != last and s.jpeg is not None:
                        last, data = s.jpeg_seq, s.jpeg
                        yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                    else:
                        await asyncio.sleep(0.008)
            finally:
                s.viewers -= 1
                s.mjpeg_viewers -= 1

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/sessions/{sid}/preview.mp4")
    async def preview_video(sid: str):
        s = get(sid)
        if s.video.exe is None:
            raise HTTPException(501, "no ffmpeg on the server: use preview.mjpg")

        async def fragments():
            q, header = s.video.subscribe(), None
            s.viewers += 1
            try:
                while (item := await q.get()) is not None:
                    if item[0] != header:
                        header = item[0]
                        yield header
                    yield item[1]
            finally:
                s.viewers -= 1
                s.video.unsubscribe(q)

        return StreamingResponse(fragments(), media_type="video/mp4", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def library_dir(sid, run):
        if not re.fullmatch(r"[0-9a-f]{6,32}", sid):
            raise HTTPException(404, "no such challenge")
        return os.path.join(library, sid, str(int(run)))

    @app.get("/api/challenges")
    def list_challenges():
        """Every saved challenge, newest first."""
        items = []
        for path in glob.glob(os.path.join(library, "*", "*", "challenge_*.json")):
            try:
                with open(path, encoding="utf-8") as f:
                    items.append(json.load(f))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda c: -c.get("saved_at", 0))

    @app.get("/api/highlights")
    def list_highlights():
        """Every saved replay, newest first."""
        items = []
        for path in glob.glob(os.path.join(library, "*", "*", "highlight_*.json")):
            try:
                with open(path, encoding="utf-8") as f:
                    items.append(json.load(f))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda c: -c.get("saved_at", 0))

    @app.delete("/api/highlights/{sid}/{run}/{number}")
    def delete_highlight(sid: str, run: int, number: int):
        files = glob.glob(os.path.join(library_dir(sid, run), f"highlight_{number:02d}.*"))
        if not files:
            raise HTTPException(404, "no such highlight")
        for f in files:
            os.remove(f)
        return dict(deleted=len(files))

    @app.get("/api/challenges/{sid}/{run}/{name}")
    def challenge_file(sid: str, run: int, name: str):
        path = os.path.join(library_dir(sid, run), os.path.basename(name))
        if not name.endswith((".jpg", ".mp4")) or not os.path.isfile(path):
            raise HTTPException(404, "no such evidence file")
        return FileResponse(path)

    @app.delete("/api/challenges/{sid}/{run}/{number}")
    def delete_challenge(sid: str, run: int, number: int):
        """Remove one saved challenge (number = its id + 1, as in the file name)."""
        d = library_dir(sid, run)
        files = glob.glob(os.path.join(d, f"challenge_{number:02d}.*"))
        if not files:
            raise HTTPException(404, "no such challenge")
        for f in files:
            os.remove(f)
        if not os.listdir(d):
            shutil.rmtree(d)
            if not os.listdir(os.path.dirname(d)):
                os.rmdir(os.path.dirname(d))
        return dict(deleted=len(files))

    @app.websocket("/api/sessions/{sid}/ws")
    async def ws(sock: WebSocket, sid: str):
        if sid not in sessions:
            await sock.close(code=4404)
            return
        s = sessions[sid]
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=600)
        await sock.send_json(dict(type="hello", **s.describe()))
        s.subs.add(q)
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if not s.thread.is_alive() and q.empty():
                        break
                    continue
                await sock.send_json(msg)
            await sock.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            s.subs.discard(q)

    return app


def serve(host="127.0.0.1", port=8000, **kw):
    import uvicorn
    # an open preview never ends by itself: without a limit, stopping the server waits for it forever
    uvicorn.run(create_app(**kw), host=host, port=port, log_level="info", timeout_graceful_shutdown=5)
