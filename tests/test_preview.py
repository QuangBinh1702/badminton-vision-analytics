"""The preview must catch up after the analysis stalled, not keep dropping frames for good."""
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")


def test_preview_recovers_after_a_stall():
    from badminton_analytics.server import PREVIEW_QUEUE, Session
    s = Session.__new__(Session)                 # only what the preview thread uses, no session started
    s._render_q, s.stop = queue.Queue(maxsize=PREVIEW_QUEUE), threading.Event()
    s.jpeg, s.jpeg_seq, s.mjpeg_viewers = None, 0, 1
    s.video = SimpleNamespace(write=lambda img, index, fps: None)
    hud = SimpleNamespace(draw=lambda frame, update: frame)
    fps, img, dropped = 30.0, np.zeros((36, 64, 3), np.uint8), []
    t = threading.Thread(target=s._render_loop, args=([hud], fps), daemon=True)
    t.start()

    t0 = time.monotonic()
    late = 0.0
    for i in range(330):                         # 11 s of live video; at 1 s the analysis stalls for 1.5 s
        if i == 30:
            late = 1.5
        elif i > 30:
            late = max(0.0, late - 0.01)         # then catches up at ~1.4x
        wait = t0 + i / fps + late - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            s._render_q.put_nowait((img, SimpleNamespace(frame_index=i)))
        except queue.Full:
            dropped.append(i)
    shown_late = [i for i in dropped if i >= 240]
    s.stop.set()
    s._render_q.put(None)
    t.join(5)
    assert not shown_late, f"{len(shown_late)} of the last 90 preview frames dropped, long after the stall"
