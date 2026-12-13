"""Challenge (in/out) logic on synthetic tracks: no weights or video needed."""
import os

import cv2
import numpy as np
import pytest

from badminton_analytics.challenge import (LandingDetector, apply_refinement, call_for, describe, floor_uncertainty,
                                           judge, measure_to_line, refine_touchdown, render_evidence)
from badminton_analytics.court import Court

COURT = Court.coerce([[622, 553], [1296, 554], [1411, 1015], [507, 1015]])
FPS, WH = 30.0, (1920, 1080)


def test_judge_lines():
    # hitter on the near side (0) -> the far half counts; singles side lines at 0.46 m
    assert judge([3.0, 3.0], 0, 2)["call"] == "in"
    side = judge([0.30, 3.0], 0, 2)
    assert (side["call"], side["line"]) == ("out", "sideline")
    assert side["margin_m"] == pytest.approx(-0.14, abs=1e-3)              # 16 cm outside, minus half a line
    assert judge([0.30, 3.0], 0, 4)["call"] == "in"                         # doubles: wide tramline is in
    assert judge([3.0, -0.01], 0, 2)["call"] == "in"                        # touching the back line is in
    long = judge([3.0, -0.30], 0, 2)
    assert (long["call"], long["line"]) == ("out", "baseline")
    assert judge([3.0, 8.0], 0, 2)["line"] == "net"                         # fell on the hitter's own side
    assert judge([3.0, 13.0], 1, 2)["call"] == "in"                         # far-side hitter -> near half


def test_uncertainty_is_measured_across_the_deciding_line():
    near_corner = COURT.to_image([[0.6, 13.0]])[0]
    side = floor_uncertainty(COURT, near_corner, 3.75, "sideline")
    back = floor_uncertainty(COURT, near_corner, 3.75, "baseline")
    assert 0.02 < side < 0.04 < back                # a pixel is worth far less sideways than in depth
    far = floor_uncertainty(COURT, COURT.to_image([[0.6, 0.4]])[0], 3.75, "baseline")
    assert far > 1.5 * back                         # and depth is worst at the far end
    close = call_for(COURT, COURT.to_image([[0.47, 3.0]])[0], 0, 2, 3.75)   # 3 cm inside the side line
    assert close["call"] == "in" and close["confident"] is False


def _blob_frames(bottom, n=20, land=12, wh=(1280, 720)):
    """Noisy floor; from frame `land` on a bright shuttle-sized blob whose lower edge is at `bottom`."""
    rng = np.random.default_rng(1)
    base = np.full((wh[1], wh[0], 3), (90, 150, 60), np.float32)
    frames = []
    for i in range(n):
        f = base + rng.normal(0, 3, base.shape)
        if i >= land:
            k = 8                                          # draw 8x oversampled, then shrink: sub-pixel edges
            x0, y0 = int(bottom[0]) - 20, int(bottom[1]) - 30
            big = np.zeros((40 * k, 40 * k), np.float32)
            # +0.5: pixel i of the small image is the average of big pixels i*k .. i*k+k-1
            cv2.ellipse(big, (int((bottom[0] - x0 + 0.5) * k), int((bottom[1] - 5.0 - y0 + 0.5) * k)), (int(3.5 * k), 5 * k), 0, 0, 360, 1.0, -1)
            a = cv2.resize(big, (40, 40), interpolation=cv2.INTER_AREA)[..., None]
            f[y0:y0 + 40, x0:x0 + 40] = f[y0:y0 + 40, x0:x0 + 40] * (1 - a) + 240 * a
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


@pytest.mark.parametrize("bottom", [(400.0, 666.0), (400.4, 666.6), (861.25, 380.3)])
def test_refinement_finds_the_lower_edge_to_a_fraction_of_a_pixel(bottom):
    frames = _blob_frames(bottom)
    coarse = [bottom[0] + 2.5, bottom[1] - 7.0]            # where TrackNet's blob centre would be, a pixel off
    fine = refine_touchdown(frames, 12, coarse)
    assert fine is not None and abs(fine[0] - bottom[0]) < 0.5 and abs(fine[1] - bottom[1]) < 0.6
    assert refine_touchdown(frames[:12] + frames[:8], 12, coarse) is None          # no shuttle there -> keep coarse


def _line_scene(margin_m, where_y=12.6, baseline=False, wh=(1280, 720), k=8, n=20, land=12):
    """720p frames of a floor with one painted 4 cm line (the singles side line, or the near back
    line) drawn 8x oversampled from the court model, and from frame `land` a shuttle whose lower
    edge sits margin_m inside (+) or outside (-) the line's outer edge. -> frames, court, bottom."""
    court = Court.coerce([[421.8, 369.9], [858.4, 370.4], [942.0, 677.2], [335.4, 677.0]])       # the 720p sample's court
    if baseline:
        strip = [[0.0, 13.36], [6.1, 13.36], [6.1, 13.40], [0.0, 13.40]]                          # outer edge y = 13.40
        target = [3.6, 13.40 - margin_m]
    else:
        strip = [[0.46, 9.0], [0.50, 9.0], [0.50, 13.4], [0.46, 13.4]]                            # outer edge x = 0.46
        target = [0.46 + margin_m, where_y]
    bottom = court.to_image([target])[0]
    x0, y0, size = int(bottom[0]) - 110, int(bottom[1]) - 110, 220
    big = np.zeros((size * k, size * k), np.float32)
    poly = ((court.to_image(strip) - [x0, y0] + 0.5) * k).astype(np.int32)
    cv2.fillPoly(big, [poly], 1.0)
    line = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    big[:] = 0
    cv2.ellipse(big, (int((bottom[0] - x0 + 0.5) * k), int((bottom[1] - 3.0 - y0 + 0.5) * k)), (int(2.5 * k), 3 * k), 0, 0, 360, 1.0, -1)
    blob = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(3)
    frames = []
    for i in range(n):
        f = np.full((wh[1], wh[0], 3), (95, 160, 70), np.float32)
        roi = f[y0:y0 + size, x0:x0 + size]                 # may be cut off by the bottom of the frame
        la, ba = line[:roi.shape[0], :, None], blob[:roi.shape[0], :, None]
        roi[:] = roi * (1 - la) + 235 * la
        if i >= land:
            roi[:] = roi * (1 - ba) + 250 * ba
        frames.append(np.clip(cv2.GaussianBlur(f, (0, 0), 0.7) + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8))
    return frames, court, bottom


@pytest.mark.parametrize("margin_cm,baseline", [(12.0, False), (-9.0, False), (3.0, False), (-2.0, False), (0.8, False),
                                                (20.0, True), (2.5, True), (-1.5, True)])
def test_distance_to_the_painted_line_is_measured_in_the_image(margin_cm, baseline):
    """Known answer at 720p with a shuttle 5 px wide. Clear of the line the distance is recovered
    to a few millimetres (side line), and a calibration that is 3 px off changes nothing because
    the painted line itself is used. Touching the line, white on white, it is worse - and says so:
    the error always stays within the reported uncertainty, and a confident call is never wrong."""
    frames, court, bottom = _line_scene(margin_cm / 100, baseline=baseline)
    line = "baseline" if baseline else "sideline"
    fine = refine_touchdown(frames, 12, [bottom[0] + 1.5, bottom[1] - 3.0])
    results = []
    for shift in ([0, 0], [3, -2]):
        off = Court.coerce(court.img_corners + np.float32(shift))
        m = measure_to_line(frames, 12, fine, off, line, 1, 2)
        assert m is not None
        ld = apply_refinement(dict(slot=1, shuttle_xy=[0, 0]), fine, off, 2, m)
        results.append(ld["margin_m"])
        assert ld["method"] == "line" and abs(ld["margin_m"] * 100 - margin_cm) <= ld["uncertainty_m"] * 100
        if ld["confident"]:
            assert ld["call"] == ("in" if margin_cm >= 0 else "out")
    assert abs(results[0] - results[1]) < 0.002                                   # calibration does not matter
    if abs(margin_cm) >= 9 and not baseline:
        assert not ld["on_line"] and abs(ld["margin_m"] * 100 - margin_cm) < 0.4 and ld["uncertainty_m"] < 0.016
    if abs(margin_cm) < 4:
        assert ld["on_line"]


def test_no_line_in_sight_keeps_the_model_based_call():
    frames = _blob_frames((400.0, 666.0))                   # plain floor, no painted line
    assert measure_to_line(frames, 12, [400.0, 666.0], COURT, "sideline", 1, 2) is None


def _scene(land_court, n=150, hit_frame=40, rest_from=70, vanish_at=None, apex=False):
    """One hit by the far player (slot 1), then the shuttle flies to land_court and stays there."""
    players = []
    for cxy in ([3.05, 11.0], [3.05, 2.5]):
        fx, fy = COURT.to_image([cxy])[0]
        players.append(dict(valid=np.ones(n, bool), xy=np.tile(cxy, (n, 1)), box=np.tile([fx - 40, fy - 200, fx + 40, fy], (n, 1))))
    start = np.array([1000.0, 300.0])
    end = COURT.to_image([land_court])[0]
    sh = np.full((n, 2), np.nan, np.float32)
    for i in range(hit_frame, n):
        t = min(1.0, (i - hit_frame) / (rest_from - hit_frame))
        sh[i] = start + (end - start) * t
    if apex:                                 # hangs within a few px for 0.27 s mid-flight, then flies on
        mid = (hit_frame + rest_from) // 2
        later = sh[mid:-8].copy()
        sh[mid:mid + 8] = sh[mid] + np.linspace(0, 6, 8)[:, None] * [0.3, 1.0]
        sh[mid + 8:] = later                 # everything after happens 8 frames later
    if vanish_at:
        sh[vanish_at:] = np.nan
    hit = dict(id=0, frame=hit_frame, slot=1, rally=0)
    return sh, players, [hit]


def _detector():
    return LandingDetector(COURT, 2, ["Near", "Far"], FPS, WH)


def _scan(sh, players, hits, det=None):
    return [item for kind, item in (det or _detector()).scan(sh, players, hits, 0, len(sh)) if kind == "landing"]


@pytest.mark.parametrize("point,call", [([5.50, 12.90], "in"), ([5.95, 12.0], "out"), ([3.0, 13.80], "out"), ([3.0, 9.0], "in")])
def test_landing_found_and_called(point, call):
    sh, players, hits = _scene(point)
    found = _scan(sh, players, hits)
    assert len(found) == 1
    ld = found[0]
    assert ld["frame"] == 70 and ld["call"] == call and not ld["estimated"] and ld["player"] == "Far"
    assert ld["court_xy"] == pytest.approx(point, abs=0.02)
    assert describe(ld)[0].startswith("IN" if call == "in" else "OUT")


def test_shuttle_hanging_at_the_top_of_a_lift_is_not_a_landing():
    sh, players, hits = _scene([5.5, 12.9], apex=True)
    assert [(ld["frame"], ld["kind"]) for ld in _scan(sh, players, hits)] == [(78, "rest")]


def test_no_landing_without_a_hit_or_in_a_players_hands():
    sh, players, hits = _scene([5.5, 12.9])
    assert _scan(sh, players, []) == []
    hand = COURT.to_image([[3.05, 11.0]])[0] - [0, 120]                      # waist height of the near player
    sh2, players2, hits2 = _scene([5.5, 12.9])
    for i in range(40, 150):                                                 # carried slowly to the hand, then held
        t = min(1.0, (i - 40) / 30)
        sh2[i] = (hand + [60, -40]) * (1 - t) + hand * t
    assert _scan(sh2, players2, hits2) == []


def test_lost_track_gives_an_estimated_landing():
    sh, players, hits = _scene([5.5, 12.9], vanish_at=66)                    # disappears just before touching down
    found = _scan(sh, players, hits)
    assert len(found) == 1 and found[0]["estimated"] and found[0]["frame"] == 65
    assert describe(found[0])[0].endswith("?")


def test_streaming_scans_equal_one_whole_scan():
    sh, players, hits = _scene([5.95, 12.0])
    whole = _scan(sh, players, hits)
    det, got, seen_at = _detector(), [], None
    for lo in range(0, len(sh), 8):                                         # frames become final 8 at a time
        new = [it for kind, it in det.scan(sh, players, hits, lo, min(lo + 8, len(sh))) if kind == "landing"]
        if new:
            seen_at = lo + 8
        got += new
    assert got == whole and len(det.landings) == 1
    assert seen_at - whole[0]["frame"] <= 9 + det.w                         # reported about 1 s after touchdown


def test_touchdown_counts_even_if_the_shuttle_is_dragged_away_afterwards():
    """As in the Japan Open 2022 sample: it lands, then the player pulls it in with the racket."""
    sh, players, hits = _scene([0.61, 13.06], n=150)
    for i in range(72, 150):
        sh[i] = sh[71] + [min(i - 72, 22) * 1.0, min(i - 72, 12) * 0.5]       # ~1 px per frame for a while
    ld = _scan(sh, players, hits)[0]
    assert ld["frame"] == 70 and ld["call"] == "in" and ld["line"] == "sideline"
    assert ld["court_xy"] == pytest.approx([0.61, 13.06], abs=0.02)


def test_first_contact_counts_when_the_shuttle_slides_on():
    """As in the Denmark Open sample: it hits the floor inside the back line at speed and slides
    out of the court. The landing is the contact (in), placed between two frames - not the end
    of the slide (out)."""
    sh, players, hits = _scene([3.6, 12.4], n=150, hit_frame=40, rest_from=70)       # contact 1 m inside
    contact = sh[70].copy()
    v = (sh[70] - sh[69])                                                             # incoming, ~25 px per frame
    for i in range(70, 150):                                                         # then slides on, slowing down
        k = i - 70
        sh[i] = contact + v / np.linalg.norm(v) * (9.0 * k - 0.12 * k * k if k < 37 else 9.0 * 37 - 0.12 * 37 * 37)
    sh[110:] = np.nan                                                                # and out of the picture
    ld = _scan(sh, players, hits)[0]
    assert ld["kind"] == "skid" and ld["call"] == "in" and ld["line"] == "baseline" and not ld["estimated"]
    assert abs(ld["frame"] - 70) <= 1 and np.linalg.norm(np.array(ld["shuttle_xy"]) - contact) < 6
    assert ld["court_xy"][1] < 13.4 < COURT.to_court([sh[105]])[0][1]                 # contact inside, slide ends outside


def test_shuttle_passing_a_player_before_landing_is_not_a_hit():
    """A 'hit' 4 frames before a touchdown on that player's own side is withdrawn; the call goes
    to the real last hitter (here: far player, shuttle lands in the near half -> in)."""
    sh, players, hits = _scene([0.61, 13.06])
    phantom = dict(id=1, frame=66, slot=0, rally=0)                          # near player "hits" as it flies past
    hits.append(phantom)
    events = _detector().scan(sh, players, hits, 0, len(sh))
    assert [k for k, _ in events] == ["hit_removed", "landing"] and events[0][1] is phantom
    assert hits == [hits[0]] and events[1][1]["hit_id"] == 0 and events[1][1]["player"] == "Far"
    assert events[1][1]["call"] == "in"


def test_shuttle_starting_to_drop_is_not_a_hit():
    """As in the Denmark Open sample: the far player digs the shuttle out at the net, it hangs
    over the tape and drops back on his side. The "hit" seen when it starts to fall is withdrawn,
    so the fault is his: it did not cross the net."""
    court_pt = COURT.to_image([[1.5, 6.3]])[0]                          # 40 cm on the far side of the net
    sh, players, hits = _scene([1.5, 6.3], n=170, hit_frame=40, rest_from=62)
    top = court_pt - [0, 110]
    for i in range(40, 60):                                             # pops up from the far player's racket...
        sh[i] = top + [0, 30] - np.array([0, 30]) * min(1.0, (i - 40) / 8)
    for i in range(60, 80):                                             # ...hangs...
        sh[i] = top + [0.2 * (i - 60), 0.1 * (i - 60)]
    for i in range(80, 170):                                            # ...and drops straight down
        sh[i] = sh[79] + (court_pt - sh[79]) * min(1.0, ((i - 79) / 14) ** 1.5)
    hits[0].update(slot=1, frame=40)
    hits.insert(0, dict(id=5, frame=20, slot=0, rally=0))               # the near player's shot before it
    ghost = dict(id=7, frame=80, slot=0, rally=0)                       # "hit" where the fall begins
    hits.append(ghost)
    events = _detector().scan(sh, players, hits, 0, len(sh))
    assert [k for k, _ in events] == ["hit_removed", "landing"] and events[0][1] is ghost
    ld = events[1][1]
    assert (ld["slot"], ld["call"], ld["line"]) == (1, "out", "net") and "không qua lưới" in describe(ld)[1]
    over = dict(ld, call="in")
    assert "qua lưới" in describe(over)[1] and "không" not in describe(over)[1]


def test_evidence_files(tmp_path):
    sh, players, hits = _scene([5.5, 12.9])
    ld = _scan(sh, players, hits)[0]
    frames = [np.full((1080, 1920, 3), 90, np.uint8) for _ in range(20)]
    paths = render_evidence(frames, list(sh[58:78]), 12, ld, COURT, 2, str(tmp_path / "c01"), FPS)
    still = cv2.imread(paths["image"])
    assert still.shape == (1080, 1920, 3) and os.path.getsize(paths["video"]) > 10_000
    cap = cv2.VideoCapture(paths["video"])
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 20 * 3 + int(2.5 * FPS) and cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280
