"""Identity scoring against hand labels and the labelling session."""
import json
import os
import sys

import cv2
import numpy as np

from badminton_analytics.identity_eval import (
    IdentityLabels,
    format_scores,
    load_labels,
    nearest_detection,
    save_labels,
    score_identity,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.label_players import Session, draw_tile, torso_point  # noqa: E402

FPS = 60.0


def _box(cx, top, w=40, h=100):
    return np.array([cx - w / 2, top, cx + w / 2, top + h], float)


def _records(per_frame):
    """per_frame: {frame: [box|None]*4}  ->  records list with empty records between detections."""
    n = max(per_frame) + 1
    rec = [[None] * 4 for _ in range(n)]
    for f, boxes in per_frame.items():
        rec[f] = [None if b is None else (b, np.zeros(2)) for b in boxes]
    return rec


def _labels(*rows):
    lab = IdentityLabels(fps=FPS)
    for t, pts in rows:
        for name, p in zip(lab.players, pts):
            lab.set(t, name, p)
    return lab


def test_correct_wrong_swap_missing_are_told_apart():
    a, b, c = _box(100, 50), _box(160, 50), _box(300, 50)
    # frame 60 (t=1s): P1 right, P2 holds P3's person (swap), P3 box elsewhere (wrong), P4 absent (missing)
    rec = _records({60: [a, c, b, None]})
    lab = _labels((1.0, [(100, 90), (160, 90), (300, 90), (500, 90)]))
    res = score_identity(rec, FPS, lab)
    assert res["P1"]["correct"] == 1
    assert res["P2"]["swap"] == 1 and res["P3"]["wrong"] == 0 and res["P3"]["swap"] == 1
    assert res["P4"]["missing"] == 1
    assert res["all"]["scored"] == 4
    assert {(t, n, k) for t, n, k in res["errors"]} == {(1.0, "P2", "swap"), (1.0, "P3", "swap"), (1.0, "P4", "missing")}


def test_hidden_players_are_not_scored_and_a_box_must_hold_the_point():
    rec = _records({60: [_box(100, 50), None, None, None]})
    lab = _labels((1.0, [(100, 200), None, None, None]))          # point below the box: wrong, not correct
    res = score_identity(rec, FPS, lab)
    assert res["all"]["scored"] == 1 and res["P1"]["wrong"] == 1
    lab = _labels((1.0, [(100, 90), None, None, None]))
    assert score_identity(rec, FPS, lab)["P1"]["correct"] == 1


def test_labels_are_judged_on_the_nearest_detection_not_on_an_empty_frame():
    rec = _records({54: [_box(100, 50), None, None, None], 66: [_box(400, 50), None, None, None]})
    assert nearest_detection(rec, 60, 3) is None                     # empty records between detections are no evidence
    assert nearest_detection(rec, 56, 3) == 54
    lab = _labels((56 / FPS, [(100, 90), None, None, None]))
    assert score_identity(rec, FPS, lab, window=0.1)["P1"]["correct"] == 1
    assert score_identity(rec, FPS, lab, window=0.0)["P1"]["missing"] == 1
    # frame_offset: record 0 is video frame 1000
    lab = _labels(((1000 + 54) / FPS, [(100, 90), None, None, None]))
    assert score_identity(rec, FPS, lab, frame_offset=1000)["P1"]["correct"] == 1


def test_labels_roundtrip_and_format(tmp_path):
    lab = _labels((1.0, [(1, 2), None, (3, 4), (5, 6)]), (0.5, [(7, 8), (9, 10), None, None]))
    p = tmp_path / "l.json"
    save_labels(lab, str(p))
    back = load_labels(str(p))
    assert [r["t"] for r in back.labels] == [0.5, 1.0]
    assert back.at(1.0)["P2"] is None and back.at(1.0)["P3"] == [3.0, 4.0]
    res = score_identity(_records({60: [_box(1, 0, 4, 10)] + [None] * 3}), FPS, back)
    assert "P1" in format_scores("x", res)


def test_session_overlay_and_labels_file(tmp_path):
    vid = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(30):
        w.write(np.full((48, 64, 3), 80, np.uint8))
    w.release()
    rec = [[None] * 4 for _ in range(30)]
    rec[10] = [(np.array([10, 5, 30, 45.0]), np.zeros(2)), None, None, None]
    out = str(tmp_path / "labels.json")
    s = Session(vid, out, records=rec, start=0.0, end=3.0, step=1.0)
    assert s.times == [0.0, 1.0, 2.0] and abs(s.fps - 10) < 1e-6
    assert s.guess(1.0)[0] == [10.0, 5.0, 30.0, 45.0] and s.guess(2.0)[0] is None
    assert torso_point(s.guess(1.0)[0]) == [20.0, 21.0]
    assert s.frame_jpeg(1.0)[:2] == b"\xff\xd8"
    s.set_label(1.0, "P1", (20, 21))
    s.set_label(1.0, "P2", None)
    saved = json.load(open(out))
    assert saved["labels"] == [{"t": 1.0, "P1": [20.0, 21.0], "P2": None}]
    tile = draw_tile(np.zeros((48, 64, 3), np.uint8), [0, 0, 64, 48], s.guess(1.0), s.labels.at(1.0))
    assert tile.shape == (48, 64, 3)
