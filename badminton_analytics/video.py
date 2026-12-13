"""The annotated preview as H.264 in fragmented MP4: the same picture as the MJPEG preview for about
a twentieth of the bandwidth (1-2 Mbit/s instead of ~36 at 1280x720).

One ffmpeg per session, shared by all viewers and running only while there are any. Every fragment
starts with a key frame, so a viewer can join at any one, and one on a slow line can skip some."""
from __future__ import annotations

import asyncio
import struct
import subprocess
import threading

from .pipeline import find_ffmpeg

CODEC = "avc1.4d4028"           # main profile, level 4.0: what browsers are told to expect
FRAGMENT_S = 0.5
QUEUED = 6                      # fragments kept for a slow viewer; the oldest are skipped

_encoder = None


def encoder_args(exe):
    """Arguments of the H.264 encoder to use: the graphics card's when it really works, else x264."""
    global _encoder
    if _encoder is None:
        nv = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "vbr", "-cq", "27"]
        probe = [exe, "-loglevel", "quiet", "-f", "lavfi", "-i", "color=s=640x360:r=30", "-frames:v", "3", *nv, "-f", "null", "-"]
        try:
            ok = subprocess.run(probe, stdin=subprocess.DEVNULL, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        _encoder = nv if ok else ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-crf", "26",
                                  "-threads", "2", "-sc_threshold", "0"]
    return _encoder


class VideoStream:
    """write() frames from one thread; subscribe() / unsubscribe() on the event loop `loop`. A
    subscriber's queue yields (header, fragment) pairs - send the header once, before the first
    fragment and whenever it changes - and None at the end."""

    def __init__(self, loop, kbps=2500):
        self.loop, self.kbps = loop, int(kbps)
        self.exe = find_ffmpeg()
        self.subs = set()
        self.closed = self.exe is None
        self._last = None                   # newest (header, fragment): a viewer who joins starts with it
        self._proc, self._index = None, None
        self._lock = threading.Lock()       # _proc: the drawing thread and close()

    # ------------------------------------------------------------------ viewers (event loop)
    def subscribe(self):
        q = asyncio.Queue(maxsize=QUEUED)
        if self.closed:
            q.put_nowait(None)
            return q
        if self._last is not None:
            q.put_nowait(self._last)
        self.subs.add(q)
        return q

    def unsubscribe(self, q):
        self.subs.discard(q)

    def _send(self, item):
        def put():
            self._last = item if self.subs else None
            for q in list(self.subs):
                if q.full():
                    q.get_nowait()
                q.put_nowait(item)
        try:
            self.loop.call_soon_threadsafe(put)
        except RuntimeError:                # the server is shutting down
            pass

    # ------------------------------------------------------------------ frames (drawing thread)
    def write(self, img, index, fps):
        """img: BGR frame number `index`. Frames left out before it are filled with it, so the
        picture keeps real time."""
        with self._lock:
            if self.closed:
                return
            if not self.subs:
                self._stop()
                return
            if self._proc is None:
                self._start(img.shape[1], img.shape[0], fps)
            gap = index - self._index if self._index is not None else 1
            self._index = index
            proc = self._proc
        try:
            data = memoryview(img if img.flags.c_contiguous else img.copy()).cast("B")
            for _ in range(gap if 1 <= gap <= fps else 1):
                proc.stdin.write(data)
        except (OSError, ValueError):       # ffmpeg is gone: viewers fall back to MJPEG
            self.close()

    def _start(self, w, h, fps):
        cmd = [self.exe, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.5f}", "-i", "-",
               "-an", *encoder_args(self.exe), "-maxrate", f"{self.kbps}k", "-bufsize", f"{self.kbps}k", "-profile:v", "main",
               "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps * FRAGMENT_S))), "-bf", "0",
               "-movflags", "empty_moov+default_base_moof+frag_keyframe", "-flush_packets", "1", "-f", "mp4", "-"]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self._index = None
        threading.Thread(target=self._read, args=(self._proc,), daemon=True, name="preview-h264").start()

    def _stop(self):
        proc, self._proc, self._last = self._proc, None, None
        if proc is not None:
            proc.kill()
            try:
                proc.stdin.close()
            except OSError:
                pass

    def close(self):
        with self._lock:
            if self.closed and self._proc is None:
                return
            self.closed = True
            self._stop()
        self._send(None)

    # ------------------------------------------------------------------ ffmpeg's output
    def _read(self, proc):
        """Cuts the MP4 into its header (ftyp + moov) and fragments (moof + mdat)."""
        out = proc.stdout

        def exactly(n):
            data = bytearray()
            while len(data) < n:
                part = out.read(n - len(data))
                if not part:
                    raise EOFError
                data += part
            return bytes(data)

        header, moof = b"", b""
        try:
            while True:
                head = exactly(8)
                size, kind = struct.unpack(">I4s", head)
                if size == 1:
                    ext = exactly(8)
                    box = head + ext + exactly(struct.unpack(">Q", ext)[0] - 16)
                else:
                    box = head + exactly(size - 8)
                if kind in (b"ftyp", b"moov"):
                    header += box
                elif kind == b"moof":
                    moof = box
                elif kind == b"mdat":
                    if self._proc is proc:
                        self._send((header, moof + box))
        except (EOFError, OSError, ValueError):
            pass
        finally:
            out.close()
            proc.wait()
