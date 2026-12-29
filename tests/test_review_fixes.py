"""Regressions found in code review: each of these went wrong without any error."""
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from badminton_analytics import models
from badminton_analytics.court import Court
from badminton_analytics.players import Appearance, SlotTracker, _dedup_boxes, finalize_tracks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

CORNERS_IMG = [[622, 553], [1296, 554], [1411, 1015], [507, 1015]]


def _box(court, x, y, h, w=None, up=0.0):
    fx, fy = court.to_image([[x, y]])[0]
    w = w or 0.35 * h
    return [fx - w / 2, fy - up - h, fx + w / 2, fy - up]


# ------------------------------------------------------------------ tracker
def test_player_at_the_edge_of_the_picture_is_not_dropped():
    court = Court.coerce([[300, 500], [900, 500], [1500, 700], [-200, 700]])        # wider than the picture
    frame = np.full((720, 1280, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(2, court, fps=30)
    boxes = np.array([_box(court, 5.0, 11.0, 200), _box(court, 1.0, 2.0, 100)])
    for _ in range(24):
        t.update(frame, boxes, np.ones(2))
    assert t._known(0)
    x = 1279 - boxes[0][2]                                       # he moves until his box touches the edge
    for k in range(1, 13):
        at_edge = boxes + np.array([[x * min(k, 6) / 6, 0, x * min(k, 6) / 6, 0], [0, 0, 0, 0]])
        assert 0 < court.to_court([[at_edge[0][[0, 2]].mean(), at_edge[0][3]]])[0][0] < 6.1       # inside the lines
        out = t.update(frame, at_edge, np.ones(2))
        assert out[0] is not None, k


def test_far_player_inside_a_near_players_box_is_not_a_duplicate():
    near, far, twice = [100, 100, 300, 700], [150, 150, 220, 330], [105, 105, 298, 690]
    boxes, confs = np.array([near, far, twice], float), np.array([0.9, 0.5, 0.4])
    assert _dedup_boxes(boxes, confs, [0, 1, 2]) == [0]
    assert _dedup_boxes(boxes, confs, [0, 1, 2], sides=np.array([True, False, True])) == [0, 1]
    # nearly the same box twice stays one person, whatever side its lower edge falls on
    assert _dedup_boxes(boxes, confs, [0, 1, 2], sides=np.array([True, False, False])) == [0, 1]


def test_outsiders_are_still_learnt_after_a_scene_cut():
    t = SlotTracker(4, Court.coerce(CORNERS_IMG), fps=30)
    t._has_reid = True
    t.appearance = lambda frame, boxes: [np.eye(8, dtype=np.float32)[int(b[0]) % 8] for b in boxes]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    boxes = np.array([[1501.0, 300, 1540, 400]])
    xy, ours = np.array([[8.0, -5.0]]), [([0.0, 0, 5, 5], np.zeros(2))] * 4
    t._since = 9000
    t._remember_outsiders(frame, boxes, xy, ours)
    assert len(t._outsiders) == 1
    t.reset()
    t._since = 1
    t._remember_outsiders(frame, boxes + 1, xy, ours)
    assert len(t._outsiders) == 2                                # not only after another 9000 frames
    assert t._outsiders[0][1] == 1 and t._outsiders[1][1] <= 0   # and the newest first: the oldest are forgotten


def test_far_player_a_few_pixels_behind_the_baseline_starts_in_his_slot():
    court = Court.coerce(CORNERS_IMG)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    near = [_box(court, 1.5, 11.0, 250), _box(court, 4.5, 11.0, 250)]

    def start(*far, frames=62):
        boxes, t = np.array(near + list(far)), SlotTracker(4, court, fps=60)
        for _ in range(frames):
            out = t.update(frame, boxes, np.ones(len(boxes)))
        return out

    p3, late = _box(court, 1.5, 2.0, 125), _box(court, 4.5, 0.0, 125, up=6)
    assert -1.5 < court.to_court([[(late[0] + late[2]) / 2, late[3]]])[0][1] < -0.1
    assert np.allclose([r[0] for r in start(p3, late)[2:]], [p3, late])
    # not at once: the player inside the lines may only have been missed in this picture
    assert start(p3, late, frames=30)[3] is None
    # well behind the line is a spectator, and two players inside the lines come first
    spectator = _box(court, 4.5, 0.0, 125, up=20)
    assert start(p3, spectator)[3] is None
    p4 = _box(court, 5.0, 3.0, 125)
    assert np.allclose([r[0] for r in start(late, p3, p4)[2:]], [p3, p4])


def test_without_reid_somebody_elses_colours_do_not_take_a_slot_outside_the_lines():
    t = SlotTracker(2, Court.coerce(CORNERS_IMG))
    assert not t._has_reid and t.STEP_OUT_CONT == t.STEP_OUT == 0.85
    assert SlotTracker.STEP_OUT_CONT == 0.68                     # with the network: as measured


def test_weak_box_replacing_a_wrong_one_starts_from_before_it():
    court = Court.coerce(CORNERS_IMG)
    frame = np.full((1080, 1920, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(2, court, fps=30, local_detector=lambda crop: (np.zeros((0, 4)), np.zeros(0)))
    near, own, wrong = _box(court, 1, 11, 250), _box(court, 3.0, 2.0, 160), _box(court, 3.9, 2.0, 160)
    for _ in range(20):
        t.update(frame, np.array([near, own]), np.ones(2))
    t._has_reid, look = True, t.look[1]
    other = np.zeros_like(look)
    other[int(np.argmin(look))] = 1.0
    other = 0.75 * look + np.sqrt(1 - 0.75 ** 2) * other          # like him, but not enough (SAME)
    t.appearance = lambda fr, boxes: [other if abs(b[0] - wrong[0]) < 1 else look for b in np.asarray(boxes)]
    before = t._motion_state()
    # the same weak box, with and without the wrong strong one, must leave the slot in the same state
    t.update(frame, np.array([near, wrong]), np.ones(2), reserve=(np.array([own]), np.array([0.2])))
    assert t.events[-1][1] == "own_weak" and np.allclose(t.box[1], own)
    got = t._motion_state()
    t._restore_motion(1, before)
    t._kalman_update(1, court.to_court([[(own[0] + own[2]) / 2, own[3]]])[0], 1, noisy=True)
    for k in ("pos", "vel", "_P"):
        assert np.allclose(got[k][1], getattr(t, k)[1]), k


def test_distance_uses_the_camera_view_of_each_scene():
    rng = np.random.default_rng(0)
    n, fps = 240, 60
    far_view = Court.coerce(CORNERS_IMG)
    close = Court.coerce([[300, 300], [1600, 300], [1800, 1000], [100, 1000]])
    xy = np.c_[np.linspace(1, 5, n), 1.0 + rng.normal(0, 0.4, n)]
    rec = [[(np.array([0.0, 0, 50, 100]), p)] for p in xy]
    alone = [finalize_tracks(rec, fps, court=c)[0]["dist"][-1] for c in (far_view, close)]
    assert abs(alone[0] - alone[1]) > 0.02 * alone[0]            # the two views do give different answers
    both = Court.coerce(CORNERS_IMG)
    both.add_scene(n, close)
    d = finalize_tracks(rec + rec, fps, breaks=[n], court=both)[0]["dist"]
    assert d[n - 1] == pytest.approx(alone[0]) and d[-1] - d[n] == pytest.approx(alone[1])
    # live mode hands over a part of the stream only
    assert finalize_tracks(rec, fps, court=both, frame0=n)[0]["dist"][-1] == pytest.approx(alone[1])


# ------------------------------------------------------------------ models
class _FakeYolo:
    def __init__(self, path):
        self.path, self.task = path, "pose" if "pose" in os.path.basename(path) else "detect"


@pytest.fixture
def weights(tmp_path, monkeypatch):
    for name in ("TrackNet_best.pt", "yolo11n.pt", "yolo11n-pose.pt", "yolox_s.onnx", "rtmpose_s.onnx", "yolo26n-reid.onnx"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_FakeYolo))
    return tmp_path


def test_onnxruntime_is_declared():
    root = os.path.join(os.path.dirname(__file__), "..")
    for name in ("pyproject.toml", "requirements.txt"):
        with open(os.path.join(root, name), encoding="utf-8") as fh:
            assert "onnxruntime" in fh.read()


def test_without_onnxruntime_the_default_detector_is_yolo11(weights, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)        # import fails
    with pytest.warns(RuntimeWarning, match="onnxruntime is not installed"):
        det = models._default_detector(str(weights))
    assert det.model.path.endswith("yolo11n-pose.pt")
    with pytest.raises(ImportError, match="pip install onnxruntime"):
        models._default_detector(str(weights), yolo=str(weights / "yolox_s.onnx"))


def test_pose_option_with_a_pt_detector(weights):
    pt = str(weights / "yolo11n-pose.pt")
    assert models._default_detector(str(weights), yolo=pt).is_pose
    assert not models._default_detector(str(weights), yolo=pt, pose="none").is_pose
    with pytest.warns(RuntimeWarning, match="is not used"):
        models._default_detector(str(weights), yolo=pt, pose=str(weights / "rtmpose_s.onnx"))


@pytest.mark.parametrize("used, warns", [(["CPUExecutionProvider"], True),
                                         (["CUDAExecutionProvider", "CPUExecutionProvider"], False)])
def test_gpu_asked_for_but_not_used_is_reported(monkeypatch, recwarn, used, warns):
    import onnxruntime as ort
    from badminton_analytics.yolox_pose import _ort_session
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: SimpleNamespace(get_providers=lambda: used))
    _ort_session("x.onnx", "cuda")
    assert any("a GPU was asked for" in str(w.message) for w in recwarn) == warns
    recwarn.clear()
    _ort_session("x.onnx", "cpu")
    assert not len(recwarn)


def test_cached_results_know_the_networks_they_were_made_with(weights):
    key = lambda **k: models.models_key(str(weights), **k)
    first = key()
    assert key() == first and key(reid=str(weights / "yolo26n-reid.onnx")) == first     # the same file, named or not
    seen = {first, key(pose="none"), key(detector=lambda f: None), key(yolo=str(weights / "yolo11n.pt")),
            key(yolo=str(weights / "yolo11n-pose.pt")), key(yolo=str(weights / "yolo11n-pose.pt"), pose="none")}
    for name in ("yolox_s.onnx", "rtmpose_s.onnx", "yolo26n-reid.onnx", "TrackNet_best.pt"):
        (weights / name).write_bytes(b"trained again")
        seen.add(key())
    (weights / "rtmpose_s.onnx").unlink()
    seen.add(key())
    assert len(seen) == 11


# ------------------------------------------------------------------ evaluation tools
def test_harvested_detections_are_not_reused_for_other_settings(tmp_path, monkeypatch):
    import cv2
    import harvest_reid
    import badminton_analytics.yolox_pose as yp
    video = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(100):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    runs = []
    monkeypatch.setattr(yp, "YoloxDetector", lambda p: runs.append(p))
    monkeypatch.setattr(harvest_reid, "detect_sample", lambda det, frame, court: (np.zeros((0, 4)), np.zeros(0)))
    court = Court.coerce(CORNERS_IMG)
    a = SimpleNamespace(out=str(tmp_path), name="v", video=video, detector="none.onnx", redo=False, stride=1, start=0.0,
                        end=0.0, exclude=[])
    assert len(harvest_reid.stage1(a, court)["dets"]) == 100 and len(harvest_reid.stage1(a, court)["dets"]) == 100
    assert len(runs) == 1                                        # same question: from the file
    a.exclude = ["4-5"]
    times = [d[0] / 10 for d in harvest_reid.stage1(a, court)["dets"]]
    assert len(runs) == 2 and times and not any(4 <= t <= 5 for t in times)
    data = harvest_reid.stage1(a, court)
    assert len(runs) == 2
    data.pop("params")                                           # a file from before the settings were kept
    with open(tmp_path / "v_dets.pkl", "wb") as fh:
        pickle.dump(data, fh)
    harvest_reid.stage1(a, court)
    assert len(runs) == 3


def test_tool_caches_depend_on_the_content_of_the_networks(tmp_path):
    from sweep_identity import CachedAppearance
    from track_clip import CachedDetector, detector_tag
    net, pose = tmp_path / "net.onnx", tmp_path / "pose.onnx"
    net.write_bytes(b"aaaa"), pose.write_bytes(b"pppp")
    frame, answers = np.zeros((4, 4, 3), np.uint8), iter(range(10))
    det = SimpleNamespace(detect_far=lambda crop: next(answers))
    ask = lambda **k: CachedDetector(det, path, detector_tag(str(net), str(pose), **k))
    path = str(tmp_path / "memo.pkl")
    d = ask()
    assert d.detect_far(frame) == 0
    d.save()
    assert ask().detect_far(frame) == 0 and ask(conf=0.1).detect_far(frame) == 1
    looks = CachedAppearance(None, str(net), None).tag
    net.write_bytes(b"bbbb")                                     # trained again: same name, same size
    assert ask().detect_far(frame) == 2
    assert CachedAppearance(None, str(net), None).tag != looks


def test_reid_crops_are_cut_as_the_tracker_does(monkeypatch):
    from harvest_reid import look_crop
    frame = np.arange(200 * 200 * 3, dtype=np.uint32).reshape(200, 200, 3).astype(np.uint8)
    box, seen = np.array([[40.0, 20, 120, 180]]), []
    app = Appearance()
    app.net = SimpleNamespace(setInput=lambda b: None, forward=lambda: np.ones((1, 4), np.float32))
    import cv2
    monkeypatch.setattr(cv2.dnn, "blobFromImages", lambda crops, *a, **k: seen.extend(crops) or np.zeros((1, 3, 256, 128), np.float32))
    app(frame, box)
    assert seen[0].shape[1] == 80 * Appearance.CROP_W and np.array_equal(look_crop(frame, box[0]), seen[0])
