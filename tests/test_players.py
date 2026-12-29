"""Unit tests for player detection ROI, duplicate filtering, occlusion handling and track post-processing."""
import numpy as np
import pytest

from badminton_analytics.court import Court
from badminton_analytics.players import (
    SlotTracker,
    _dedup_boxes,
    court_roi,
    detect_in_court,
    finalize_tracks,
    recourt,
)

CORNERS_IMG = [[622, 553], [1296, 554], [1411, 1015], [507, 1015]]


def _local_tracker(local_detector, *, keep_records=True):
    court = Court.coerce(CORNERS_IMG)
    frame = np.full((1080, 1920, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(2, court, fps=30, local_detector=local_detector, keep_records=keep_records)
    boxes = np.array([[x - 25, y - 160, x + 25, y] for x, y in court.to_image([[1, 11], [4, 2]])])
    for _ in range(20):
        t.update(frame, boxes, np.ones(2))
    assert all(t._known(s) for s in range(2))
    assert t.n_searches == 0
    return t, frame, boxes


def _local_person(crop):
    assert crop.flags.c_contiguous
    h, w = crop.shape[:2]
    assert abs(h - 272) <= 1 and abs(w - 272) <= 1
    return np.float32([[111, 56, 161, 216]]), np.array([0.4])


@pytest.mark.parametrize("keep_records", [True, False])
def test_local_search_uses_predicted_position_and_preserves_identity(keep_records):
    t, frame, boxes = _local_tracker(_local_person, keep_records=keep_records)
    t.vel[1] = np.array([0.05, 0.0])
    before = t.looks[1]
    t.skip()
    t.skip()
    rec = t.update(frame, boxes[:1], np.ones(1))
    assert np.allclose(rec[0][0], boxes[0])
    assert np.allclose(rec[1][1], [4.15, 2], atol=0.05)
    assert t.miss[1] == 0 and t.looks[1] == before
    assert t.n_searches == t.n_recovered == 1
    assert len(t.records) == (23 if keep_records else 0)


def test_local_search_requires_appearance_and_expires_even_after_success():
    t, frame, boxes = _local_tracker(_local_person)
    stranger = frame.copy()
    stranger[:650] = (200, 190, 10)
    assert t.update(stranger, boxes[:1], np.ones(1))[1] is None
    assert t.n_searches == 1 and t.n_recovered == 0
    for _ in range(20):
        t.update(frame, boxes[:1], np.ones(1))
    # 30 fps: tries 1, 4, 7, 10, 13. The original observation expires after frame 15.
    assert t.n_searches == 5 and t.n_recovered == 4
    assert t.records[-1][1] is None
    t.reset()
    t.update(frame, boxes[:1], np.ones(1))
    assert t.n_searches == 5


def test_local_search_rejects_already_assigned_partner():
    def duplicate(crop):
        return np.float32([[165, 56, 215, 216]]), np.ones(1)

    court = Court.coerce(CORNERS_IMG)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    t = SlotTracker(4, court, fps=30, local_detector=duplicate)
    x, y = court.to_image([[2, 2]])[0]
    boxes = np.array([[x - 20, y - 160, x + 20, y], [x + 34, y - 160, x + 74, y]])
    for _ in range(10):
        t.update(frame, boxes, np.ones(2))
    t.skip()
    t.skip()
    rec = t.update(frame, boxes[1:], np.ones(1))
    assert rec[2] is None and rec[3] is not None
    assert t.n_searches == 1 and t.n_recovered == 0


def test_local_search_ignores_hidden_or_recalibrated_court():
    t, frame, boxes = _local_tracker(_local_person)
    t.court.hidden = True
    t.update(frame, boxes[:1], np.ones(1))
    t.change_court(Court.coerce(CORNERS_IMG))
    t.update(frame, boxes[:1], np.ones(1))
    assert t.n_searches == 0


def test_padding_alone_does_not_block_initial_far_player_appearance():
    court = Court.coerce([[1000, 448], [1574, 492], [1676, 998], [-14, 729]])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    t = SlotTracker(2, court, fps=60)
    # The near player's 20 px padding reaches the far player, but the bodies are separate.
    boxes = np.array([[896, 327, 1108, 640], [1111, 307, 1181, 497]])
    for _ in range(20):
        t.update(frame, boxes, np.ones(2))
    assert t.looks == [1, 5]
    assert t.ref_bh[0] is None and t.ref_bh[1] == pytest.approx(190)


def test_local_search_shares_budget_across_simultaneous_misses():
    def empty(crop):
        return np.empty((0, 4)), np.empty(0)

    t, frame, _ = _local_tracker(empty)
    for _ in range(4):
        t.update(frame, np.empty((0, 4)), np.empty(0))
    assert t.n_searches == 2 and t.n_recovered == 0
    assert min(t._last_search) > 0


def test_weak_proposals_only_recover_existing_tracks_without_extra_yolo():
    def unexpected_crop(_):
        pytest.fail("a matching weak proposal should avoid a second detection")

    t, frame, boxes = _local_tracker(unexpected_crop)
    x, y, _, _ = court_roi(t.court, frame.shape)

    class Detector:
        conf = 0.25
        court_crop = True

        def detect_candidates(self, image):
            return boxes - [x, y, x, y], np.array([0.9, 0.14])

    before = t.looks[1]
    for _ in range(2):
        rec = t.detect(frame, Detector())
        assert np.allclose(rec[1][0], boxes[1])
    assert t.looks[1] == before
    assert t.search_stats() == dict(attempts=0, recovered=0, weak_recovered=2)
    t.reset()
    assert t.detect(frame, Detector())[1] is None


def test_weak_proposal_cannot_replace_stranger_or_cross_net():
    t, frame, boxes = _local_tracker(_local_person)
    stranger = frame.copy()
    stranger[:650] = (200, 190, 10)
    reserve = (boxes[1:], np.array([0.2]))
    assert t.update(stranger, boxes[:1], np.ones(1), reserve=reserve)[1] is None
    assert t.n_searches == 1 and t.n_weak_recovered == 0
    assert t.update(frame, boxes[:1], np.ones(1), reserve=(boxes[:1], np.array([0.2])))[1] is None


def test_weak_box_without_clean_appearance_requires_recent_box_continuity():
    t, frame, boxes = _local_tracker(_local_person)
    t.look[1], t.looks[1], t.ref_bh[1] = None, 0, None
    for k in range(1, 9):
        rec = t.update(frame, boxes[:1], np.ones(1), reserve=(boxes[1:], np.array([0.19])))
        assert (rec[1] is not None) == (k <= 6)
    assert t.looks[1] == 0 and t.n_searches == 0


def test_custom_detector_gets_the_whole_frame_in_a_single_call():
    t, frame, boxes = _local_tracker(None)
    assert court_roi(t.court, frame.shape) is not None       # the built-in detectors only get this part
    calls = []

    def detector(image):
        calls.append(image.shape)
        return boxes, np.ones(2)

    assert np.allclose([r[0] for r in t.detect(frame, detector)], boxes)
    assert calls == [frame.shape]


def test_far_player_keeps_identity_when_occluded_by_opponent():
    court = Court.coerce(CORNERS_IMG)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    # Blue emerges where white was last seen, partially hidden behind a
    # near-side player. Both far players have only eight clear views so far.
    blue, white = np.array([1., 0.]), np.array([0.6, 0.8])

    class Features:
        net = True

        def __call__(self, image, boxes):
            return [blue for _ in boxes]

    t = SlotTracker(4, court, appearance=Features())
    t.look[2:], t.looks[2:] = [blue, white], [8, 8]
    for s, x in [(2, 2.), (3, 4.)]:
        t._kalman_init(s, np.array([x, 4.]))
        u, v = court.to_image([[x, 4.]])[0]
        t.box[s] = np.array([u - 25, v - 130, u + 25, v])
    far = t.box[3].copy()
    near = np.array([u - 40, v - 50, u + 40, v + 180])
    rec = t.update(frame, np.array([near, far]), np.ones(2))
    assert np.allclose(rec[2][0], far) and rec[3] is None


def test_early_identity_check_needs_reid_and_distinct_templates():
    t = SlotTracker(4, Court.coerce(CORNERS_IMG))
    t.look[2:], t.looks[2:] = [np.array([1., 0.]), np.array([0., 1.])], [8, 8]
    assert not t._distinct(2, 3)
    t._has_reid = True
    t.looks[2] = 7
    assert not t._distinct(2, 3)
    t.looks[2] = 8
    assert t._distinct(2, 3)
    t.look[3] = np.array([0.8, 0.6])
    assert not t._distinct(2, 3)


def test_dedup_boxes_drops_nested_and_high_iou_duplicates():
    boxes = np.float32([
        [500, 400, 600, 700],   # 0: full body, highest conf
        [510, 410, 590, 560],   # 1: upper-body sub-box inside 0
        [504, 405, 598, 695],   # 2: near-identical duplicate of 0
        [800, 420, 890, 700],   # 3: distinct second player
    ])
    confs = np.float32([0.92, 0.70, 0.65, 0.85])
    kept = _dedup_boxes(boxes, confs, [0, 1, 2, 3])
    assert kept == [0, 3]


def test_nested_partner_with_separate_head_and_feet_is_kept():
    boxes = np.float32([[973, 314, 1166, 731], [992, 300, 1074, 607], [990, 310, 1070, 729]])
    assert _dedup_boxes(boxes, [0.91, 0.41, 0.35], [0, 1, 2]) == [0, 1]


def test_lone_right_player_starts_in_right_slot_and_keeps_it():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=60)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    left, right = [[x - 30, y - 150, x + 30, y] for x, y in court.to_image([[1.4, 2], [4.5, 2]])]
    first = t.update(frame, np.array([right]), np.ones(1))
    assert first[2] is None and np.allclose(first[3][0], right)
    both = t.update(frame, np.array([right, left]), np.ones(2))
    assert np.allclose(both[2][0], left) and np.allclose(both[3][0], right)


def test_cut_off_feet_are_recovered_before_net_split_and_survive_recalibration():
    court = Court.coerce([[1000, 448], [1574, 492], [1676, 998], [-14, 729]])
    t = SlotTracker(4, court, fps=60)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    front = [801, 343, 1043, 752]
    back = [938, 302, 998, 617]
    t.update(frame, np.array([[746, 343, 876, 752], back]), np.ones(2))
    t.update(frame, np.array([front, back]), np.ones(2))
    cut = [938, 302, 998, 468]
    assert court.to_court([[968, 468]])[0, 1] < 6.7
    rec = t.update(frame, np.array([front, cut]), np.ones(2))
    assert rec[2:] == [None, None]
    assert np.allclose(rec[1][0], cut)
    assert np.allclose(rec[1][1], court.to_court([[968, 617]])[0], atol=0.1)

    new = Court.coerce(court.img_corners + [10, 5])
    t.change_court(new)
    assert t.ref_bh == [None] * 4
    assert np.allclose(recourt(rec, new, court)[1][1], new.to_court([[968, 617]])[0], atol=0.1)


def test_doubles_missing_partner_does_not_grab_duplicate_subbox():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]
    box = lambda x, y, w=36, h=160: (lambda p: [p[0] - w, p[1] - h, p[0] + w, p[1]])(img(x, y))
    far = [box(1.5, 2.0), box(4.5, 2.0)]
    p0, p1 = box(1.5, 11.0, w=45, h=220), box(4.5, 11.0, w=45, h=220)
    out = t.update(frame, np.array(far + [p0, p1]), np.ones(4))
    assert all(o is not None for o in out)

    # Next frame: p1 is occluded/missed, YOLO emits a nested upper-body box inside p0
    p0_sub = [p0[0] + 6, p0[1] + 8, p0[2] - 6, p0[1] + 120]
    out2 = t.update(frame, np.array(far + [p0, p0_sub]), np.float32([0.9, 0.9, 0.9, 0.6]))
    near_valid = [o for o in out2[:2] if o is not None]
    assert len(near_valid) == 1
    assert np.allclose(near_valid[0][0], p0)


def test_court_roi_and_detect_in_court_offset():
    # Wide camera view where court occupies the middle region
    wide_corners = [[760, 420], [1160, 420], [1280, 860], [640, 860]]
    court = Court.coerce(wide_corners)
    roi = court_roi(court, (1080, 1920, 3))
    assert roi is not None
    x0, y0, x1, y1 = roi
    assert 0 <= x0 < 640 and 1280 < x1 <= 1920
    assert 0 <= y0 < 420 and 860 < y1 <= 1080

    seen_shape = []

    def fake_detector(crop):
        seen_shape.append(crop.shape[:2])
        # return a box in crop coordinates
        return np.float32([[100, 120, 180, 320]]), np.float32([0.9])

    frame = np.zeros((1080, 1920, 3), np.uint8)
    boxes, confs = detect_in_court(fake_detector, frame, court)
    assert seen_shape[0] == (y1 - y0, x1 - x0)
    assert np.allclose(boxes[0], [x0 + 100, y0 + 120, x0 + 180, y0 + 320])
    assert confs[0] == pytest.approx(0.9)

    # Almost full-frame court should skip cropping
    full_court = Court.coerce([[120, 80], [1800, 80], [1880, 1020], [40, 1020]])
    assert court_roi(full_court, (1080, 1920, 3)) is None


@pytest.mark.parametrize("hold", [0, 5, 30])
def test_finalize_tracks_does_not_smooth_across_long_gaps(hold):
    # Segment 1: stationary at x=1.5 for 30 frames.
    # Gap: 45 frames (1.5 s > max_gap_s=1.0 s).
    # Segment 2: stationary at x=4.5 for 30 frames.
    rec = []
    for f in range(105):
        if f < 30:
            rec.append([((100, 100, 160, 300), np.array([1.5, 10.0]))])
        elif f < 75:
            rec.append([None])
        else:
            rec.append([((400, 100, 460, 300), np.array([4.5, 10.0]))])

    tr = finalize_tracks(rec, fps=30.0, max_gap_s=1.0, hold=hold)[0]
    assert tr["valid"][:30].all()
    assert not tr["valid"][30:75].any()
    assert tr["valid"][75:].all()
    # Edge frames right next to the long gap must stay at 1.5 and 4.5, not pulled toward the bridge
    assert tr["xy"][29, 0] == pytest.approx(1.5, abs=1e-3)
    assert tr["xy"][75, 0] == pytest.approx(4.5, abs=1e-3)
    assert tr["dist"][-1] == pytest.approx(0.0, abs=1e-3)


def test_occluded_feet_guard_keeps_court_position_stable():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def box(x, y, h=200, w=35):
        fx, fy = img(x, y)
        return [fx - w, fy - h, fx + w, fy]

    far = [box(1.5, 2.0, h=140), box(4.5, 2.0, h=140)]
    # Near pair: front at (3.0, 10.5), back at (3.1, 12.0) - learn ref height over a few clean frames
    for _ in range(4):
        near = [box(2.0, 10.5, h=200), box(4.0, 12.0, h=220)]
        out = t.update(frame, np.array(far + near), np.ones(4))
    slot_left = 0 if np.allclose(out[0][0], near[0]) else 1

    # Now left player moves behind right player at (3.8, 10.5), and its legs are cut off at y2 of (3.8, 8.2)
    fx, fy_true = img(3.8, 10.5)
    _, fy_cut = img(3.8, 8.2)
    top_left = fy_true - 200
    occluded_left = [fx - 35, top_left, fx + 35, fy_cut]
    right_box = box(3.85, 11.8, h=220)
    out2 = t.update(frame, np.array(far + [occluded_left, right_box]), np.ones(4))
    assert out2[slot_left] is not None
    # Visual box stays the detected box, while court_xy recovers near y=10.5 instead of jumping to y=8.2
    assert np.allclose(out2[slot_left][0], occluded_left)
    assert out2[slot_left][1][1] > 9.5


def test_appearance_uses_torch_when_opencv_fails_and_keeps_reid_thresholds():
    import os
    from badminton_analytics.players import Appearance

    reid_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights", "yolo26n-reid.onnx")
    if not os.path.exists(reid_path):
        pytest.skip("yolo26n-reid.onnx missing")

    app = Appearance(reid_path, device="cpu")
    assert app.gpu is not None or app.net is not None
    frame = np.full((720, 1280, 3), 120, np.uint8)
    boxes = np.float32([[100, 100, 180, 320], [300, 120, 380, 340]])
    feats = app(frame, boxes)
    assert len(feats) == 2 and all(f is not None and len(f) > 512 for f in feats)
    tracker = SlotTracker(4, Court.coerce(CORNERS_IMG), appearance=app)
    assert tracker.SWAP_VOTES == 3


def test_occluded_player_does_not_jump_to_outside_bystander():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    frame = np.full((1080, 1920, 3), 80, np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def person(x, y, h=170, w=32, col=(180, 60, 40)):
        fx, fy = img(x, y)
        b = [fx - w, fy - h, fx + w, fy]
        x1, y1, x2, y2 = map(int, b)
        frame[max(0, y1):min(1080, y2), max(0, x1):min(1920, x2)] = col
        return b

    # 4 active players inside the court + 1 bystander standing just outside the right sideline (0.2 m out)
    p1 = person(1.5, 11.0, h=220, col=(40, 40, 200))
    p2 = person(4.8, 11.0, h=220, col=(200, 120, 180))
    p3 = person(1.5, 2.0, h=140, col=(200, 100, 40))
    p4 = person(4.5, 2.0, h=140, col=(50, 50, 50))
    bystander = person(6.30, 3.8, h=150, col=(55, 55, 55))
    for _ in range(8):
        out = t.update(frame, np.array([p1, p2, p3, p4, bystander]), np.ones(5))
    slot_p4 = 2 if np.allclose(out[2][0], p4) else 3

    # P2 steps slightly left along camera line-of-sight and occludes P4 completely for 0.3 s
    p4_fx = img(4.5, 2.0)[0]
    p2_covering = [p4_fx - 45, 500, p4_fx + 45, img(4.5, 10.5)[1]]
    for _ in range(3):
        t.skip(); t.skip()
        out2 = t.update(frame, np.array([p1, p2_covering, p3, bystander]), np.ones(4))
        assert out2[slot_p4] is None

    # P4 emerges back inside the court and keeps its original slot
    t.skip(); t.skip()
    out3 = t.update(frame, np.array([p1, p2, p3, p4, bystander]), np.ones(5))
    assert out3[slot_p4] is not None and np.allclose(out3[slot_p4][0], p4)


def test_player_stepping_outside_sideline_to_save_shuttle_keeps_slot():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    frame = np.full((1080, 1920, 3), 80, np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def person(x, y, h=160, w=32, col=(60, 180, 60)):
        fx, fy = img(x, y)
        b = [fx - w, fy - h, fx + w, fy]
        x1, y1, x2, y2 = map(int, b)
        frame[max(0, y1):min(1080, y2), max(0, x1):min(1920, x2)] = col
        return b

    p1 = person(1.5, 11.0, h=220, col=(40, 40, 200))
    p2 = person(4.5, 11.0, h=220, col=(200, 120, 180))
    p3 = person(1.5, 2.5, h=140, col=(200, 100, 40))
    for _ in range(10):
        p4 = person(5.6, 3.0, h=140, col=(60, 180, 60))
        out = t.update(frame, np.array([p1, p2, p3, p4]), np.ones(4))
    slot_p4 = 2 if np.allclose(out[2][0], p4) else 3

    # P4 continuously runs across the right sideline to retrieve a wide shot, then steps back in
    for x in (5.95, 6.25, 6.45, 6.15, 5.80):
        t.skip(); t.skip()
        p4_move = person(x, 3.1, h=140, col=(60, 180, 60))
        out = t.update(frame, np.array([p1, p2, p3, p4_move]), np.ones(4))
        assert out[slot_p4] is not None and np.allclose(out[slot_p4][0], p4_move)


def test_net_occluded_far_player_keeps_court_y_without_partner_overlap():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=60)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def box(x, y, h=140, w=30):
        fx, fy = img(x, y)
        return [fx - w, fy - h, fx + w, fy]

    near = [box(1.5, 11.0, h=220), box(4.5, 11.0, h=220)]
    for _ in range(5):
        far = [box(2.0, 3.0, h=140), box(4.5, 2.5, h=140)]
        out = t.update(frame, np.array(near + far), np.ones(4))
    slot_p3 = 2 if np.allclose(out[2][0], far[0]) else 3

    # Net tape cuts off P3's legs (no overlapping player box), while P3's head stays at the same row
    fx, fy_true = img(2.0, 3.0)
    top_y = fy_true - 140
    net_cut = [fx - 30, top_y, fx + 30, top_y + 92]
    t.skip(); t.skip(); t.skip(); t.skip(); t.skip()
    out2 = t.update(frame, np.array(near + [net_cut, far[1]]), np.ones(4))
    assert out2[slot_p3] is not None
    assert np.allclose(out2[slot_p3][0], net_cut)
    assert out2[slot_p3][1][1] > 2.2


def test_weak_proposals_recover_truncated_and_expired_known_far_player():
    def local_empty(_):
        return np.empty((0, 4)), np.empty(0)

    t, frame, boxes = _local_tracker(local_empty)
    ref_h = t.ref_bh[1]
    # Let local_detector expire past reacquire_after=15 frames at 30 fps
    for _ in range(18):
        t.update(frame, boxes[:1], np.ones(1))
    assert t.n_searches == 5 and t.n_recovered == 0

    # A weak net-cut proposal (conf=0.16) reappears shifted 1.8m from pred and shorter (65% height)
    fx, fy_true = t.court.to_image([[4.8, 2.8]])[0]
    top_y = fy_true - ref_h
    weak_net_cut = np.array([[fx - 25, top_y, fx + 25, top_y + 0.65 * ref_h]])
    rec = t.update(frame, boxes[:1], np.ones(1), reserve=(weak_net_cut, np.array([0.16])))
    assert rec[1] is not None and np.allclose(rec[1][0], weak_net_cut[0])
    assert rec[1][1][1] > 2.2
    assert t.n_searches == 5 and t.n_weak_recovered == 1
    assert t.ref_bh[1] == pytest.approx(ref_h)


def test_reappearing_occluded_on_court_player_not_blocked_by_tight_step_gate():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=60)
    frame = np.full((1080, 1920, 3), 80, np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def person(x, y, h=160, w=30, col=(60, 180, 60)):
        fx, fy = img(x, y)
        b = [fx - w, fy - h, fx + w, fy]
        x1, y1, x2, y2 = map(int, b)
        frame[max(0, y1):min(1080, y2), max(0, x1):min(1920, x2)] = col
        return b

    p1 = person(1.5, 11.0, h=220, col=(40, 40, 200))
    p2 = person(4.5, 11.0, h=220, col=(200, 120, 180))
    p4 = person(4.5, 2.5, h=140, col=(50, 50, 50))
    for _ in range(10):
        p3 = person(2.4, 2.4, h=140, col=(30, 190, 220))
        out = t.update(frame, np.array([p1, p2, p3, p4]), np.ones(4))
    slot_p3 = 2 if np.allclose(out[2][0], p3) else 3

    # Foreground P1 covers P3's predicted spot; P3 steps 1.3m forward inside the court
    # (> step_out_gate=1.25m for 6 frames at 60fps) and reappears clearly inside lines.
    p3_fx = img(2.4, 2.4)[0]
    p1_front = [p3_fx - 50, 490, p3_fx + 50, img(2.4, 10.5)[1]]
    p3_next = person(2.6, 3.7, h=145, col=(30, 190, 220))
    for _ in range(5):
        t.skip()
    out2 = t.update(frame, np.array([p1_front, p2, p3_next, p4]), np.ones(4))
    assert out2[slot_p3] is not None and np.allclose(out2[slot_p3][0], p3_next)


def test_ref_bh_preserved_across_brief_miss_and_fixes_consecutive_truncated_frames():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=60, reacquire_after=30)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def box(x, y, h=130, w=28):
        fx, fy = img(x, y)
        return [fx - w, fy - h, fx + w, fy]

    near = [box(1.5, 11.0, h=220), box(4.5, 11.0, h=220)]
    for _ in range(6):
        far = [box(2.0, 2.5, h=130), box(3.3, 4.1, h=130)]
        out = t.update(frame, np.array(near + far), np.ones(4))
    slot_p4 = 2 if np.allclose(out[2][0], far[1]) else 3
    ref_h = t.ref_bh[slot_p4]
    assert ref_h == pytest.approx(130.0)

    # First truncated frame (legs cut by net) keeps height estimate near y=4.1
    fx, fy_true = img(3.3, 4.1)
    top_y = fy_true - 130
    cut1 = [fx - 25, top_y, fx + 25, top_y + 105]
    for _ in range(5):
        t.skip()
    out1 = t.update(frame, np.array(near + [far[0], cut1]), np.ones(4))
    assert out1[slot_p4][1][1] > 3.5

    # P4 disappears for 20 frames (> 2*gap), then reappears STILL truncated at the net
    for _ in range(3):
        for _ in range(5):
            t.skip()
        t.update(frame, np.array(near + [far[0]]), np.ones(3))
    fx2, fy2 = img(3.5, 4.0)
    top_y2 = fy2 - 130
    cut2 = [fx2 - 25, top_y2, fx2 + 25, top_y2 + 103]
    for _ in range(5):
        t.skip()
    out2 = t.update(frame, np.array(near + [far[0], cut2]), np.ones(4))
    assert t.ref_bh[slot_p4] == pytest.approx(ref_h)
    assert out2[slot_p4] is not None and out2[slot_p4][1][1] > 3.2


def test_pose_detector_uses_shoulder_anchor_when_ankles_hidden_and_racket_raised():
    court = Court.coerce(CORNERS_IMG)
    roi = court_roi(court, (1080, 1920))
    ox, oy = (roi[0], roi[1]) if roi else (0, 0)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]

    def mk_person(x, y, h=140, w=28, ank_conf=0.95, top_pad=0.0, sh_off=30.0):
        fx, fy = img(x, y)
        b = [fx - w, fy - h - top_pad, fx + w, fy]
        kp = np.zeros((17, 3), np.float32)
        kp[5] = [fx - 10, (fy - h) + sh_off, 0.95]
        kp[6] = [fx + 10, (fy - h) + sh_off, 0.95]
        kp[11] = [fx - 8, (fy - h) + 75.0, 0.95]
        kp[12] = [fx + 8, (fy - h) + 75.0, 0.95]
        kp[15] = [fx - 8, fy - 4.0, ank_conf]
        kp[16] = [fx + 8, fy - 4.0, ank_conf]
        return b, kp

    state = {"boxes": [], "kpts": []}

    class FakePoseDet:
        conf = 0.25
        court_crop = True
        is_pose = True

        def detect_pose_candidates(self, crop):
            bs = np.array(state["boxes"], np.float64) - [ox, oy, ox, oy]
            ks = np.array(state["kpts"], np.float32)
            ks[:, :, 0] -= ox
            ks[:, :, 1] -= oy
            return bs, np.ones(len(bs)), ks

        def detect_pose_local(self, crop):
            return np.empty((0, 4)), np.empty(0), np.empty((0, 17, 3), np.float32)

    det = FakePoseDet()
    t = SlotTracker(4, court, fps=60, local_detector=det.detect_pose_local)
    p1 = mk_person(1.5, 11.0, h=220)
    p2 = mk_person(4.5, 11.0, h=220)
    p4 = mk_person(4.5, 2.5, h=140)
    for _ in range(6):
        p3 = mk_person(2.0, 3.0, h=140)
        state["boxes"] = [p1[0], p2[0], p3[0], p4[0]]
        state["kpts"] = [p1[1], p2[1], p3[1], p4[1]]
        out = t.detect(frame, det)
    slot_p3 = 2 if np.allclose(out[2][0], p3[0]) else 3
    assert t.ref_sh_foot[slot_p3] == pytest.approx(110.0)

    # Net cuts P3 legs and P3 raises arm/racket overhead (box top jumps up 45px) while shoulders stay put
    fx, fy_true = img(2.0, 3.0)
    _, fy_cut = img(2.0, 1.2)
    b_cut = [fx - 28, fy_true - 140 - 45.0, fx + 28, fy_cut]
    kp_cut = p3[1].copy()
    kp_cut[[15, 16], 2] = 0.15
    state["boxes"] = [p1[0], p2[0], b_cut, p4[0]]
    state["kpts"] = [p1[1], p2[1], kp_cut, p4[1]]
    for _ in range(5):
        t.skip()
    out2 = t.detect(frame, det)
    assert out2[slot_p3] is not None
    assert out2[slot_p3][1][1] > 2.4
    assert t.ref_bh[slot_p3] == pytest.approx(140.0)
    assert t.ref_sh_foot[slot_p3] == pytest.approx(110.0)


def test_pose_far_roi_crop_merges_far_players_when_main_pass_misses_them():
    # Wide oblique court where far_roi height < 38% of court_roi height
    wide_court = Court.coerce([[540, 560], [1300, 560], [1600, 1020], [240, 1020]])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: wide_court.to_image([[x, y]])[0]

    def mk_box(x, y, h=110, w=25):
        fx, fy = img(x, y)
        b = [fx - w, fy - h, fx + w, fy]
        kp = np.zeros((17, 3), np.float32)
        kp[[5, 6, 11, 12, 15, 16], 0] = fx
        kp[[5, 6], 1] = fy - h + 20
        kp[[11, 12], 1] = fy - h + 55
        kp[[15, 16], 1] = fy - 4
        kp[[5, 6, 11, 12, 15, 16], 2] = 0.9
        return b, kp

    far_calls = []
    near_boxes = [mk_box(1.5, 11.0, h=200), mk_box(4.5, 11.0, h=200)]
    far_boxes = [mk_box(2.0, 3.0, h=110), mk_box(4.5, 2.5, h=110)]
    roi = court_roi(wide_court, frame.shape)
    ox, oy = (roi[0], roi[1]) if roi else (0, 0)

    class FakeFarPoseDet:
        conf = 0.25
        court_crop = True
        is_pose = True

        def detect_pose_candidates(self, crop):
            bs = np.array([b for b, _ in near_boxes], np.float64) - [ox, oy, ox, oy]
            ks = np.array([k for _, k in near_boxes], np.float32)
            ks[:, :, 0] -= ox
            ks[:, :, 1] -= oy
            return bs, np.array([0.9, 0.9]), ks

        def detect_pose_far(self, crop):
            far_calls.append(crop.shape)
            from badminton_analytics.players import far_roi
            fx0, fy0, _, _ = far_roi(wide_court, frame.shape)
            bs = np.array([b for b, _ in far_boxes], np.float64) - [fx0, fy0, fx0, fy0]
            ks = np.array([k for _, k in far_boxes], np.float32)
            ks[:, :, 0] -= fx0
            ks[:, :, 1] -= fy0
            return bs, np.array([0.75, 0.72]), ks

        def detect_pose_local(self, crop):
            return np.empty((0, 4)), np.empty(0), np.empty((0, 17, 3), np.float32)

    det = FakeFarPoseDet()
    t = SlotTracker(4, wide_court, fps=60, local_detector=det.detect_pose_local)
    out = t.detect(frame, det)
    assert len(far_calls) == 1
    assert all(r is not None for r in out)


def test_yolox_and_rtmpose_decoding_and_deferred_pose(monkeypatch):
    """Verify YOLOX stride decoding, RTMPose SimCC affine unprojection, deferred pose, and far_on_miss_only."""
    from types import SimpleNamespace
    from badminton_analytics.court import Court
    from badminton_analytics.players import SlotTracker, court_roi
    from badminton_analytics.yolox_pose import YoloxDetector

    pose_calls = []
    det_calls = []

    class FakeYoloxSession:
        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

        def run(self, _out, feed):
            det_calls.append(feed["images"].shape)
            raw = np.zeros((1, 8400, 6), dtype=np.float32)
            # Full 1280x720 scaled by 0.5 -> 640x360: x_img = 16*ax, y_img = 16*ay
            for ax, ay, bw, bh, oc, cc in (
                (40, 15, 30.0, 60.0, 0.9, 0.9),    # far on-court player (~640, foot ~300)
                (40, 32, 40.0, 80.0, 0.9, 0.95),   # near on-court player (~640, foot ~592)
                (5, 25, 30.0, 70.0, 0.85, 0.9),    # off-court spectator (x=80, far outside court)
            ):
                idx = ay * 80 + ax
                raw[0, idx, :4] = [0.0, 0.0, np.log(bw / 8.0), np.log(bh / 8.0)]
                raw[0, idx, 4], raw[0, idx, 5] = oc, cc
            return [raw]

    class FakeRtmposeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=["batch", 3, 256, 192])]

        def run(self, _out, feed):
            n = feed["input"].shape[0]
            pose_calls.append(n)
            sx = np.zeros((n, 17, 384), dtype=np.float32)
            sy = np.zeros((n, 17, 512), dtype=np.float32)
            sx[:, :, 192] = 0.85     # center x = 96 in 192px crop
            sy[:, :, 400] = 0.82     # lower half y = 200 in 256px crop
            return [sx, sy]

    def fake_session(path, **_kw):
        return FakeRtmposeSession() if "rtmpose" in path else FakeYoloxSession()

    monkeypatch.setattr("onnxruntime.InferenceSession", fake_session)

    det = YoloxDetector("yolox_s.onnx", pose="rtmpose_s.onnx")
    assert det.is_pose is True and det.defer_pose is True and det.far_on_miss_only is True

    # Test full-frame RTMPose crop unprojection directly
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    kpts = det.pose(dummy_frame, np.array([[500.0, 400.0, 600.0, 600.0]]))
    assert kpts.shape == (1, 17, 3)
    assert abs(kpts[0, 15, 0] - 550.0) < 1.5
    assert abs(kpts[0, 15, 2] - 0.82) < 1e-3

    # With both far and near players inside court, far_on_miss_only skips detect_far (det_calls == 1)
    # and deferred RTMPose only runs on the 2 on-court players, skipping the off-court spectator!
    monkeypatch.setattr(SlotTracker, "FAR_ALWAYS", 0)
    pose_calls.clear()
    det_calls.clear()
    court = Court([(450, 180), (830, 180), (960, 680), (320, 680)])
    t = SlotTracker(2, court, fps=60, local_detector=det.detect_pose_local)
    out = t.detect(dummy_frame, det)
    assert len(det_calls) == 1
    assert pose_calls == [2]
    assert all(r is not None for r in out)


def test_load_models_prefers_yolox_without_ultralytics(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from badminton_analytics.models import load_models

    for name in ("TrackNet_best.pt", "yolox_s.onnx", "rtmpose_s.onnx"):
        (tmp_path / name).write_bytes(b"stub")

    class FakeSession:
        def __init__(self, path):
            self.path = path

        def get_inputs(self):
            shape = [1, 3, 256, 192] if "rtmpose" in self.path else [1, 3, 640, 640]
            return [SimpleNamespace(name="x", shape=shape)]

    monkeypatch.setattr("onnxruntime.InferenceSession", lambda p, **_kw: FakeSession(p))
    monkeypatch.setattr("badminton_analytics.models.load_tracknet", lambda path, dev: object())
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    m = load_models(str(tmp_path), device="cpu", download=False)
    assert m.detector.is_pose is True

    m_nopose = load_models(str(tmp_path), device="cpu", download=False, pose="none")
    assert m_nopose.detector.is_pose is False


def test_shallow_far_roi_headroom_and_minor_ankle_cutoff_recovery():
    """Verify far_roi keeps headroom on flat perspective courts and recovers 10-20% ankle occlusion."""
    from badminton_analytics.players import SlotTracker, far_roi

    flat_court = Court.coerce([[735, 612], [1110, 620], [1712, 997], [161, 988]])
    fx0, fy0, fx1, fy1 = far_roi(flat_court, (1080, 1920, 3))
    # Far player head around y=515 must sit well inside far_roi top edge
    assert fy0 <= 500 and fx0 < 735 and fx1 > 1110 and fy1 > 690

    t = SlotTracker(4, flat_court, fps=60)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: flat_court.to_image([[x, y]])[0]

    def mk(x, y, h, w=20):
        px, py = img(x, y)
        return [px - w, py - h, px + w, py]

    p1 = mk(2.8, 10.9, 270, 45)
    p2 = mk(4.5, 9.2, 180, 55)
    p3 = mk(2.0, 4.1, 105, 22)
    p4_full = mk(4.55, 2.9, 96, 20)
    for _ in range(4):
        out = t.update(frame, np.array([p1, p2, p3, p4_full]), np.ones(4))
    slot_p4 = 2 if abs(out[2][1][0] - 4.55) < abs(out[3][1][0] - 4.55) else 3

    # P2 stands directly in front of P4's ankles, cutting 15% of P4's bottom (~15 px -> -3.5 m raw).
    p4_cut = [p4_full[0], p4_full[1], p4_full[2], p4_full[3] - 15]
    p2_cover = [p4_full[0] - 40, p4_cut[3] - 25, p4_full[2] + 40, p4_full[3] + 100]
    out2 = t.update(frame, np.array([p1, p2_cover, p3, p4_cut]), np.ones(4))
    assert out2[slot_p4] is not None
    assert 2.3 < out2[slot_p4][1][1] < 3.6









def _doubles_tracker():
    court = Court.coerce(CORNERS_IMG)
    frame = np.full((1080, 1920, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(4, court, fps=30)
    pts = court.to_image([[1.5, 11], [4.5, 11], [1.5, 2], [4.5, 2]])
    boxes = np.array([[x - 25, y - 160, x + 25, y] for x, y in pts])
    for _ in range(5):
        t.update(frame, boxes, np.ones(4))
    return t, court, boxes


def test_same_stranger_tells_neighbours_apart_in_the_picture():
    from badminton_analytics.players import _same_stranger
    a = np.array([825.0, 367, 869, 483])
    b = np.array([869.0, 386, 912, 484])             # touching neighbour, same floor line (metres: 0.6 apart)
    assert not _same_stranger(a, b)
    assert _same_stranger(a, a + np.array([3.0, 1, 3, 1]))       # the same person a detection later


def test_far_baseline_tolerance_only_for_boxes_continuing_a_far_slot():
    t, court, boxes = _doubles_tracker()
    base_y = court.to_image([[4.5, 0.0]])[0][1]
    near_baseline = np.array([boxes[3][0], boxes[3][1], boxes[3][2], base_y - 20])   # same head, legs hidden
    stranger = near_baseline + np.array([500.0, 0, 500, 0])
    for box, snapped in ((near_baseline, True), (stranger, False)):
        feet = np.array([[(box[0] + box[2]) / 2, box[3]]])
        raw = court.to_court(feet)
        assert raw[0, 1] < -0.5                               # 20 px above the line: outside the lines
        out = t._snap_far(raw, box[None])
        assert (out[0, 1] == 0.0) == snapped


def test_continuing_slot_check_ignores_slots_of_the_other_side():
    t, court, boxes = _doubles_tracker()
    near_box = boxes[0] + np.array([30.0, 0, 30, 0])
    assert t._continues_a_slot(near_box)                       # it continues the near player ...
    assert not t._continues_a_slot(near_box, slots=range(2, 4))   # ... and not a far one


def _doubles_tracker_persp(on):
    court = Court.coerce(CORNERS_IMG)
    frame = np.full((1080, 1920, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(4, court, fps=30, perspective_height=on)
    pts = court.to_image([[1.5, 11], [4.5, 11], [1.5, 2], [4.5, 2]])
    boxes = np.array([[x - 25, y - 160, x + 25, y] for x, y in pts])
    for _ in range(5):
        t.update(frame, boxes, np.ones(4))
    return t, court, boxes


def test_perspective_height_scales_reference_with_depth_and_is_off_by_default():
    t, court, _ = _doubles_tracker_persp(True)
    far, near = np.array([3.0, 1.0]), np.array([3.0, 5.0])
    assert t._px_per_m(near) > t._px_per_m(far)
    s = 3
    # a height measured where the slot was seen follows him in depth, in proportion to the pixel scale
    here = t.ref_xy[s]
    k = t._px_per_m(far) / t._px_per_m(here)
    assert t._ref_at(s, far) == pytest.approx(t.ref_bh[s] * k, rel=1e-6)
    # default: a fixed number of pixels, exactly as before
    t0, _, _ = _doubles_tracker_persp(False)
    assert t0._ref_at(s, far) == pytest.approx(t0.ref_bh[s])
    assert t0._floor_y(100.0, 160.0, 960.0, t0.pos[s]) == pytest.approx(260.0)


def test_floor_below_a_head_is_consistent_with_the_height_there():
    t, court, _ = _doubles_tracker_persp(True)
    s = 3
    cx, top = 960.0, 500.0
    foot = t._floor_y(top, t.ref_bh[s], cx, t.ref_xy[s])
    xy = court.to_court([[cx, foot]])[0]
    # fixed point: the height used equals the reference rescaled to the floor point found
    assert foot - top == pytest.approx(t.ref_bh[s] * t._scale_between(t.ref_xy[s], xy), rel=2e-2)


def test_hidden_player_keeps_last_box_for_a_moment_without_being_tracked(monkeypatch):
    monkeypatch.setattr(SlotTracker, "HOLD_S", 1.5)
    court = Court.coerce(CORNERS_IMG)
    frame = np.full((1080, 1920, 3), (20, 50, 210), np.uint8)
    t = SlotTracker(2, court, fps=30)
    boxes = np.array([[x - 25, y - 160, x + 25, y] for x, y in court.to_image([[1, 11], [4, 2]])])
    for _ in range(5):
        t.update(frame, boxes, np.ones(2))
    looks = t.looks[1]
    rec = t.update(frame, boxes[:1], np.ones(1))
    assert np.allclose(rec[1][0], boxes[1]) and t.held == {1}      # held, flagged ...
    assert t.miss[1] == 1 and t.looks[1] == looks                      # ... and still counted as lost, nothing learnt
    for _ in range(60):
        t.skip()
    rec = t.update(frame, boxes[:1], np.ones(1))                   # > 1.5 s later: let go
    assert rec[1] is None and t.held == set()
    rec = t.update(frame, boxes, np.ones(2))                       # seen again: the real box, not held
    assert np.allclose(rec[1][0], boxes[1]) and t.held == set()


def test_held_boxes_only_fill_what_cannot_be_interpolated():
    from badminton_analytics.players import Held
    at = lambda x: (np.array([x, 0., x + 10., 20.]), np.array([x / 100., 3.]))
    gone = lambda n: [[Held(at(100.))] for _ in range(n)]
    seen = [[at(100.)] for _ in range(5)]
    back = [[at(200.)] for _ in range(5)]
    short = finalize_tracks(seen + gone(19) + back, fps=30)[0]           # hidden 0.7 s: moves over smoothly
    assert short["valid"].all() and abs(short["box"][14, 0] - 150) < 8
    long = finalize_tracks(seen + gone(45) + [[None]] * 60 + back, fps=30)[0]    # too long: held, then nobody
    assert long["valid"][:50].all() and abs(long["box"][40, 0] - 100) < 1 and not long["valid"][50:110].any()


def _pose(box, torso, hips_at=0.55):
    """Keypoints of an upright person in `box` whose shoulder-to-hip length is `torso` px."""
    k = np.zeros((17, 3), np.float32)
    cx, h = (box[0] + box[2]) / 2, box[3] - box[1]
    sh = box[1] + 0.2 * h
    for i, y in ((5, sh), (6, sh), (11, sh + torso), (12, sh + torso), (15, box[3]), (16, box[3])):
        k[i] = (cx, y, 0.9)
    return k


def test_small_torso_means_standing_further_back_not_hidden_legs():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    at = np.array([3.0, 1.0])
    t.ref_torso[2] = (40.0, at)
    raw = np.array([3.0, -7.0])                      # where the short box ends on the floor
    box = np.array([900.0, 400.0, 940.0, 500.0])
    shrink = t._px_per_m(raw, 12.0) / t._px_per_m(at, 12.0)
    assert shrink < 0.9
    assert t._stands_far(2, raw, at, _pose(box, 40.0 * shrink))        # a spectator, seen whole
    assert not t._stands_far(2, raw, at, _pose(box, 40.0))             # our player, legs hidden
    assert not t._stands_far(2, raw, at, None)                         # no pose: as before
    assert not t._stands_far(3, raw, at, _pose(box, 20.0))             # torso not learnt yet: as before


def test_people_outside_the_lines_are_remembered_and_not_taken_for_a_player():
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    t._has_reid = True
    unit = lambda i: np.float32([0.6, 0.74] + [0.302 if j == i else 0.0 for j in range(6)])     # one stranger, varying a bit
    player, stranger = np.float32([1] + [0] * 7), unit(5)
    t.look = [player] * 4
    looks = {}
    t.appearance = lambda frame, boxes: [looks[tuple(b)] for b in boxes]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = [(np.array([10.0 * i, 0, 10.0 * i + 5, 50]), np.zeros(2)) for i in range(4)]
    boxes = np.array([[600.0 + 60 * i, 400, 640 + 60 * i, 500] for i in range(6)])
    xy = np.array([[3.0, -5.0]] * 5 + [[3.0, 3.0]])                    # the last one is on the court
    for i, b in enumerate(boxes):
        looks[tuple(b)] = unit(i)
    t._since = 100
    t._remember_outsiders(frame, boxes, xy, out[:3] + [None])          # one of ours is missing: learn nothing
    assert not t._outsiders and not t._is_outsider(stranger, 0.6)
    t._remember_outsiders(frame, boxes, xy, out)
    assert len(t._outsiders) == 5
    t._remember_outsiders(frame, boxes, xy, out)                       # once a second is enough
    assert len(t._outsiders) == 5
    assert t._is_outsider(stranger, float(stranger @ player))
    assert not t._is_outsider(player, 1.0)


def test_held_box_is_released_when_nobody_hides_that_spot(monkeypatch):
    monkeypatch.setattr(SlotTracker, "HOLD_S", 1.5)
    t = SlotTracker(4, Court.coerce(CORNERS_IMG), fps=30)
    t.box[2], t.pos[2] = np.array([900.0, 400.0, 940.0, 500.0]), np.array([3.0, 2.0])
    front = np.array([880.0, 420.0, 960.0, 700.0])
    t.miss[2] = 6
    assert t._hold([None] * 4, [])[2] is not None                      # a missed detection or two
    t.miss[2] = 30
    assert t._hold([None] * 4, [front])[2] is not None                 # hidden behind somebody
    assert t._hold([None] * 4, [])[2] is None                          # an empty spot
    assert t._hold([None] * 4, [front + [300, 0, 300, 0]])[2] is None


def test_distance_of_a_far_player_is_not_made_of_pixel_jitter():
    court = Court.coerce(CORNERS_IMG)
    fps, n = 60, 1200
    rng = np.random.default_rng(1)
    tt = np.arange(n) / fps
    for y0, lo, hi in ((2.0, 0.8, 1.25), (11.0, 0.85, 1.1)):
        true = np.stack([3 + 1.5 * np.sin(tt * 0.9), y0 + 0.8 * np.sin(tt * 1.3)], 1)
        px = court.to_image(true) + np.stack([rng.normal(0, 1.5, n), rng.normal(0, 2.5, n)], 1)
        xy = court.to_court(px)
        rec = [[(np.array([p[0] - 20, p[1] - 100, p[0] + 20, p[1]]), q)] if i % 6 == 0 else [None] for i, (p, q) in enumerate(zip(px, xy))]
        length = np.linalg.norm(np.diff(true, axis=0), axis=1).sum()
        calm = finalize_tracks(rec, fps, hold=5, court=court)[0]
        plain = finalize_tracks(rec, fps, hold=5)[0]
        assert lo < calm["dist"][-1] / length < hi
        assert np.allclose(calm["xy"], plain["xy"])                    # only the distance, not where he is drawn
        assert calm["dist"][-1] <= plain["dist"][-1]
