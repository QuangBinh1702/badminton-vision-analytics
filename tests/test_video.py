"""The H.264 preview: a header, then fragments a decoder can read; nothing runs without viewers."""
import asyncio
import threading

import cv2
import numpy as np
import pytest

from badminton_analytics.video import VideoStream


def test_h264_preview_stream(tmp_path):
    async def run():
        stream = VideoStream(asyncio.get_running_loop(), kbps=1000)
        if stream.closed:
            pytest.skip("no ffmpeg")
        img = np.full((180, 320, 3), 90, np.uint8)
        stream.write(img, 0, 30.0)
        assert stream._proc is None                     # nobody is watching
        q, got = stream.subscribe(), []

        def feed():
            for i in range(90):
                stream.write(img, i, 30.0)
        t = threading.Thread(target=feed)
        t.start()
        for _ in range(3):
            got.append(await asyncio.wait_for(q.get(), 30))
        await asyncio.to_thread(t.join)
        stream.unsubscribe(q)
        stream.write(img, 90, 30.0)
        assert stream._proc is None                     # the last viewer left
        late = stream.subscribe()
        stream.close()
        while (item := await asyncio.wait_for(late.get(), 10)) is not None:
            pass
        return got

    got = asyncio.run(run())
    path = tmp_path / "p.mp4"
    path.write_bytes(got[0][0] + b"".join(f for _, f in got))
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n >= 30
