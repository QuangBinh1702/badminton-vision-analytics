"""Fast tests: no model weights or video needed."""
import numpy as np
import pytest
import torch

from badminton_analytics.court import CORNERS, Court, L, W
from badminton_analytics.events import detect_hits
from badminton_analytics.live import default_names
from badminton_analytics.shuttle import NET_H, NET_W, SEQ_LEN, ShuttleStream, _blob_center, clean_trajectory, court_shuttle

CORNERS_IMG = [[622, 553], [1296, 554], [1411, 1015], [507, 1015]]


def test_court_roundtrip_and_coerce():
    court = Court.coerce("622,553,1296,554,1411,1015,507,1015")
    assert np.allclose(court.to_image(CORNERS), CORNERS_IMG, atol=1e-3)
    pts = np.array([[1.0, 2.0], [W / 2, L / 2], [5.5, 13.0]])
    assert np.allclose(court.to_court(court.to_image(pts)), pts, atol=1e-6)
    assert np.allclose(Court.coerce(CORNERS_IMG).H, court.H)
    with pytest.raises(ValueError):
        Court.coerce([[0, 0], [1, 1]])


def test_default_names():
    assert default_names("An; Bình", 2) == ["An", "Bình"]
    assert default_names("A,B;C", 4) == ["A", "B", "C", "P4"]
    assert default_names(None, 2) == ["P1", "P2"]


class FakeNet(torch.nn.Module):
    """Stands in for TrackNet: heatmap k = red channel of frame k, scaled by the window's first
    frame so that overlapping windows disagree and averaging is actually exercised."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        fr = x[:, 3:].reshape(x.shape[0], SEQ_LEN, 3, NET_H, NET_W)
        return fr[:, :, 0] * (0.6 + 0.4 * fr[:, :1, 1])


def _clip(n, seed=0):
    rng = np.random.default_rng(seed)
    frames = np.zeros((n, NET_H, NET_W, 3), np.uint8)
    for i in range(n):
        if i % 7 != 3:                                   # shuttle invisible now and then
            x, y = rng.integers(10, NET_W - 10), rng.integers(10, NET_H - 10)
            frames[i, y - 2:y + 3, x - 2:x + 3, 0] = 255
        frames[i, :, :, 1] = rng.integers(0, 255)
    return frames


def _reference(frames, model, stride):
    """The original whole-clip algorithm: accumulate every window, then pick blobs."""
    n = len(frames)
    starts = list(range(0, max(1, n - SEQ_LEN + 1), stride))
    if starts[-1] + SEQ_LEN < n:
        starts.append(n - SEQ_LEN)
    acc, cnt = np.zeros((n, NET_H, NET_W), np.float32), np.zeros(n)
    bg = torch.zeros(3, NET_H, NET_W)
    for s in starts:
        idx = [min(s + k, n - 1) for k in range(SEQ_LEN)]
        fr = torch.from_numpy(frames[idx]).float().permute(0, 3, 1, 2) / 255.0
        out = model(torch.cat([bg[None], fr], 0).reshape(1, -1, NET_H, NET_W))[0].detach().numpy()
        for k, fi in enumerate(idx):
            acc[fi] += out[k]
            cnt[fi] += 1
    return [_blob_center(acc[i] / cnt[i]) for i in range(n)]


@pytest.mark.parametrize("n", [1, 5, 8, 9, 16, 23, 40])
@pytest.mark.parametrize("stride", [8, 4, 3])
def test_shuttle_stream_matches_whole_clip(n, stride):
    frames, model = _clip(n, seed=n), FakeNet()
    stream = ShuttleStream(model, (NET_W, NET_H), np.zeros((NET_H, NET_W, 3)), stride=stride, exact_tail=True)
    got = []
    for f in frames:
        got += stream.push(f)
    got += stream.flush()
    ref = _reference(frames, model, stride)
    assert len(got) == n
    for (xy, conf), r in zip(got, ref):
        if r is None:
            assert np.isnan(xy[0])
        else:
            assert np.allclose(xy, r[:2]) and conf == pytest.approx(r[2])


def test_shuttle_stream_live_mode_is_prompt():
    """Without exact_tail a frame is returned as soon as its window has run."""
    stream = ShuttleStream(FakeNet(), (NET_W, NET_H), np.zeros((NET_H, NET_W, 3)))
    counts = [len(stream.push(f)) for f in _clip(24)]
    assert counts == ([0] * 7 + [8]) * 3


def test_clean_trajectory_drops_outlier_and_fills_gap():
    xy = np.stack([np.arange(30) * 10.0, np.full(30, 500.0)], 1).astype(np.float32)
    xy[12] = [1800, 50]            # jump
    xy[20:23] = np.nan             # short gap
    out, interp = clean_trajectory(xy, float(np.hypot(1920, 1080)))
    assert np.allclose(out[:, 0], np.arange(30) * 10.0, atol=1e-3)
    assert interp[12] and interp[20:23].all() and interp.sum() == 4


def _rally(n_hits=6, fps=30.0, period=24):
    """Synthetic rally: the shuttle flies between two standing players and reverses at each."""
    court = Court.coerce(CORNERS_IMG)
    feet = court.to_image([[3.05, 11.0], [3.05, 2.5]])            # near, far
    heights = [260.0, 150.0]
    n = period * (n_hits + 1)
    players = []
    for (fx, fy), hgt, cxy in zip(feet, heights, [[3.05, 11.0], [3.05, 2.5]]):
        players.append(dict(valid=np.ones(n, bool), xy=np.tile(cxy, (n, 1)),
                            box=np.tile([fx - 40, fy - hgt, fx + 40, fy], (n, 1))))
    contact = [np.array([feet[s][0], feet[s][1] - heights[s] * 0.8]) for s in (0, 1)]
    sh = np.zeros((n, 2), np.float32)
    for i in range(n):
        seg, t = divmod(i, period)
        a, b = contact[seg % 2], contact[(seg + 1) % 2]
        sh[i] = a + (b - a) * (t / period)
    return sh, players, fps, period


def test_hits_alternate_and_get_speeds():
    sh, players, fps, period = _rally()
    hits = detect_hits(sh, players, fps, 1080)
    assert len(hits) == 6
    assert [h["frame"] for h in hits] == [period * (k + 1) for k in range(6)]
    assert [h["slot"] for h in hits] == [1, 0, 1, 0, 1, 0]
    assert all("speed_kmh" in h for h in hits[:-1]) and "speed_kmh" not in hits[-1]
    assert all(h["dist_m"] == pytest.approx(8.5, abs=0.6) for h in hits[:-1])
    assert [h["id"] for h in hits] == list(range(6))


def test_missed_hit_is_inferred():
    """Hide the shuttle around one hit: the alternation rule restores it."""
    sh, players, fps, period = _rally()
    sh[period * 3 - 2: period * 3 + 3] = np.nan            # a far-side hit (slot 1) goes unseen
    hits = detect_hits(sh, players, fps, 1080)
    assert [h["slot"] for h in hits] == [1, 0, 1, 0, 1, 0]
    assert [h["inferred"] for h in hits] == [False, False, True, False, False, False]


def _court_picture(corners, size=(720, 1280)):
    """A synthetic camera picture: green floor, the court's white lines."""
    img = np.full(size + (3,), (60, 140, 60), np.uint8)
    Court(np.float32(corners)).draw(img, (255, 255, 255), 4)
    return img


def test_court_per_scene():
    from badminton_analytics.court import scene_court
    a = [[420, 260], [860, 260], [1010, 660], [270, 660]]
    b = [[470, 300], [830, 300], [960, 640], [340, 640]]             # another camera position
    court = Court(np.float32(a))
    assert court.at(500) is court and court.fit([_court_picture(a)]) > 0.95
    assert scene_court(court, [_court_picture(a)])[0] is None        # same camera after the cut: kept
    found, fit = scene_court(court, [_court_picture(b)], fast=True)
    assert fit > 0.9 and np.abs(np.float32(found.corners) - np.float32(b)).max() < 3
    assert scene_court(court, [np.full((720, 1280, 3), 90, np.uint8)]) == (None, None)     # a close-up: nothing fits
    court.add_scene(300, found)
    assert court.at(299) is court and court.at(300) is found and court.at(10_000) is found
    assert np.allclose(court.at(300).to_court([b[0]])[0], [0, 0], atol=0.05)
    assert court.fresh().scenes == () and court.fresh().corners == court.corners


def test_speed_ignores_a_jump_behind_the_back_line():
    """Feet in the air project behind the baseline; the distance flown is measured from the court."""
    from badminton_analytics.events import set_flight
    on_line = dict(court_xy=[3.0, 0.0], height_m=2.4, slot=1)
    jumping = dict(court_xy=[3.0, -1.2], height_m=2.4, slot=1)
    for h in (on_line, jumping):
        set_flight(h, [3.0, 10.0], 1.0, 0.4)
    assert jumping["dist_m"] - on_line["dist_m"] == pytest.approx(0.3, abs=0.02)


def test_gpu_shrink_is_pixel_identical_to_cv2():
    from badminton_analytics.shuttle import NetPrep, cut_gray, to_net_rgb
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    rng = np.random.default_rng(1)
    for h, w in ((1080, 1920), (720, 1280), (700, 1250), (2160, 3840)):   # 700x1250: falls back to cv2
        frame = rng.integers(0, 256, (h, w, 3), np.uint8)
        small, grey = NetPrep("cuda")(frame)
        assert np.array_equal(small, to_net_rgb(frame))
        assert np.abs(grey - cut_gray(frame)).max() <= 1.0


def test_detection_rate():
    from badminton_analytics.players import detect_due, detect_stride
    assert detect_stride(30) == 6 and detect_stride(25) == 5 and detect_stride(60) == 12 and detect_stride(29.97) == 6
    assert detect_stride(30, players=4) == 3 and detect_stride(30, 0) == 1 and detect_stride(30, 10) == 3
    # the rhythm restarts at a cut: the first frame of every scene is detected
    assert [i for i in range(20) if detect_due(i, 0, 6)] == [0, 6, 12, 18]
    assert [i for i in range(14, 30) if detect_due(i, 14, 6)] == [14, 20, 26]


def test_sparse_detections_are_interpolated_and_held_at_the_ends():
    from badminton_analytics.players import finalize_tracks
    n, stride = 40, 6
    path = lambda f: np.array([3.0 + 2.0 * np.sin(f / 8.0), 4.0])
    rec = [[((0, 0, 10, 10), path(f))] if f % stride == 0 else [None] for f in range(n)]
    tr = finalize_tracks(rec, 30, hold=stride - 1)[0]
    assert tr["valid"].all()                         # frames after the last detection (36) keep it
    dense = finalize_tracks([[((0, 0, 10, 10), path(f))] for f in range(n)], 30)[0]
    assert tr["dist"][-1] == pytest.approx(dense["dist"][-1], rel=0.05)
    assert np.abs(tr["xy"][:36, 0] - dense["xy"][:36, 0]).max() < 0.05


def test_tracker_detects_in_between_when_partners_overlap():
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    assert t.wants_detection()                       # nobody assigned yet
    frame = np.zeros((1080, 1920, 3), np.uint8)
    far = [court.to_image([[1.5, 2.0]])[0], court.to_image([[4.5, 2.0]])[0]]
    near = [court.to_image([[1.5, 11.0]])[0], court.to_image([[4.5, 11.0]])[0]]
    box = lambda p, w=40: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]]
    t.update(frame, np.array([box(p) for p in far + near]), np.ones(4))
    assert t.init_done and not t.wants_detection()
    t.skip(); t.skip()
    assert t.gap == 3
    close = [court.to_image([[2.6, 2.0]])[0], court.to_image([[3.2, 2.0]])[0]]   # the far pair side by side
    t.update(frame, np.array([box(p) for p in close + near]), np.ones(4))
    assert t.gap == 1 and not t.wants_detection()    # at risk: every other frame at 30 fps, not each one
    t.skip()
    assert t.wants_detection()


def test_partner_hidden_behind_keeps_its_name():
    """Doubles: the partner at the back is half hidden, so its box ends above its feet and its court
    position lands on its partner's spot (and the front one's on the back spot). Same kit: the
    names must follow the boxes in the picture, not swap."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img = lambda x, y: court.to_image([[x, y]])[0]
    def box(x, y, top):                                      # feet at court (x, y), head at image row top
        fx, fy = img(x, y)
        return [fx - 30, top, fx + 30, fy]
    near = [box(1.5, 11.0, 700), box(4.5, 11.0, 700)]
    front, back = (2.9, 3.0), (3.2, 1.6)
    top_f, top_b = img(*front)[1] - 170, img(*back)[1] - 150
    t.update(frame, np.array(near + [box(*front, top_f), box(*back, top_b)]), np.ones(4))
    slot_front = 2 if img(*front)[0] < img(*back)[0] else 3
    # next frame: same people, same place in the picture, but the feet points are swapped
    seen_front = box(front[0], 1.7, top_f)                   # its box now ends higher: looks further back
    seen_back = box(back[0], 2.9, top_b)                     # its box reaches down to the partner's feet
    out = t.update(frame, np.array(near + [seen_front, seen_back]), np.ones(4))
    assert out[slot_front] is not None and np.allclose(out[slot_front][0], seen_front)
    assert np.allclose(out[5 - slot_front][0], seen_back)


def test_passer_by_does_not_take_a_hidden_players_name():
    """A near player is hidden for a while; meanwhile someone walks past just outside the sideline.
    The slot must stay empty, not follow the passer-by, and take back its player inside the court."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30, reacquire_after=5)
    frame = np.full((1080, 1920, 3), (200, 60, 30), np.uint8)    # the players' kit everywhere...
    box = lambda x, y, w=40: (lambda p: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]])(court.to_image([[x, y]])[0])
    far = [box(1.5, 2.0), box(4.5, 2.0)]
    t.update(frame, np.array(far + [box(1.5, 11.0), box(4.5, 11.0)]), np.ones(4))
    right = 1 if court.to_image([[4.5, 11.0]])[0][0] > court.to_image([[1.5, 11.0]])[0][0] else 0
    def stranger(b):                                      # ...but the passer-by wears red
        f = frame.copy()
        x1, y1, x2, y2 = map(int, b)
        f[max(0, y1):y2, max(0, x1):x2] = (30, 30, 220)
        return f
    t.update(frame, np.array(far + [box(1.5, 11.0), box(4.5, 11.0)]), np.ones(4))
    for k in range(12):                                   # the right-hand player hidden, a stranger at x = 6.5 m
        s = box(6.5, 10.5 - 0.1 * k)
        out = t.update(stranger(s), np.array(far + [box(1.5, 11.0), s]), np.ones(4))
        assert out[right] is None
    s = box(6.5, 9.0)
    out = t.update(stranger(s), np.array(far + [box(1.5, 11.0), s, box(4.3, 11.2)]), np.ones(5))
    assert out[right] is not None and np.allclose(out[right][0], box(4.3, 11.2))


def _kit_frame(people):
    """A frame where each (box, BGR colour) person wears that colour."""
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    for b, col in people:
        x1, y1, x2, y2 = map(int, b)
        frame[max(0, y1):y2, max(0, x1):x2] = col
    return frame


def test_partners_names_swapped_are_swapped_back():
    """Two partners in different kits; after an occlusion the tracker holds them the wrong way round
    (each slot sits where the other player is). Their looks put the names back."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    box = lambda x, y, w=40: (lambda p: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]])(court.to_image([[x, y]])[0])
    RED, BLUE, G1, G2 = (40, 40, 220), (220, 60, 40), (60, 200, 60), (200, 200, 200)
    near = [(box(1.5, 11.0), G1), (box(4.5, 11.0), G2)]
    a, b = box(1.5, 2.0), box(4.5, 2.0)
    for _ in range(24):                                       # learn who is who
        people = near + [(a, RED), (b, BLUE)]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    red = 2 if np.allclose(out[2][0], a) else 3
    t.pos[2], t.pos[3] = t.pos[3], t.pos[2]                  # the occlusion got them crossed
    t.box[2], t.box[3] = t.box[3], t.box[2]
    for _ in range(6):
        people = near + [(a, RED), (b, BLUE)]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    assert np.allclose(out[red][0], a) and np.allclose(out[5 - red][0], b)


def test_returning_player_gets_its_own_name_back():
    """A player leaves the picture for a moment while a stranger in other clothes walks onto the
    court nearer to where the player was. The name waits and goes back to the player."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30, reacquire_after=5)
    box = lambda x, y, w=40: (lambda p: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]])(court.to_image([[x, y]])[0])
    far = [(box(1.5, 2.0), (60, 200, 60)), (box(4.5, 2.0), (200, 200, 200))]
    left, right = (box(1.5, 11.0), (40, 40, 220)), (box(4.5, 11.0), (220, 60, 40))
    for _ in range(24):
        people = far + [left, right]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    slot = 0 if np.allclose(out[0][0], right[0]) else 1
    stranger = (box(4.0, 10.0), (30, 220, 230))
    for _ in range(12):                                      # ours gone, the stranger on court
        people = far + [left, stranger]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
        assert out[slot] is None
    back = (box(5.6, 12.6), right[1])                        # back, further away than the stranger
    people = far + [left, stranger, back]
    out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(5))
    assert out[slot] is not None and np.allclose(out[slot][0], back[0])


def test_player_away_long_gets_the_name_back():
    """Away longer than the tracker waits: the name follows the one on court meanwhile, but goes back
    to the player as soon as he is back."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30, reacquire_after=5, reseed_s=0.5)
    box = lambda x, y, w=40: (lambda p: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]])(court.to_image([[x, y]])[0])
    far = [(box(1.5, 2.0), (60, 200, 60)), (box(4.5, 2.0), (200, 200, 200))]
    left, right = (box(1.5, 11.0), (40, 40, 220)), (box(4.5, 11.0), (220, 60, 40))
    for _ in range(24):
        people = far + [left, right]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    slot = 0 if np.allclose(out[0][0], right[0]) else 1
    other = (box(4.0, 10.0), (30, 220, 230))
    for _ in range(30):                                      # ours away for a second, someone else on court
        people = far + [left, other]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    assert out[slot] is not None and np.allclose(out[slot][0], other[0])
    back = (box(5.6, 12.6), right[1])
    people = far + [left, other, back]
    out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(5))
    assert np.allclose(out[slot][0], back[0])


def test_names_follow_looks_after_a_scene_cut():
    """The camera is bumped (a scene cut): positions are forgotten, but each name goes back to the
    one who looks like its player, even if they now stand the other way round."""
    from badminton_analytics.players import SlotTracker
    court = Court.coerce(CORNERS_IMG)
    t = SlotTracker(4, court, fps=30)
    box = lambda x, y, w=40: (lambda p: [p[0] - w, p[1] - 3 * w, p[0] + w, p[1]])(court.to_image([[x, y]])[0])
    far = [(box(1.5, 2.0), (60, 200, 60)), (box(4.5, 2.0), (200, 200, 200))]
    RED, BLUE = (40, 40, 220), (220, 60, 40)
    for _ in range(24):
        people = far + [(box(1.5, 11.0), RED), (box(4.5, 11.0), BLUE)]
        out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    red = 0 if np.allclose(out[0][0], box(1.5, 11.0)) else 1
    t.reset()
    people = far + [(box(1.2, 11.5), BLUE), (box(4.8, 11.5), RED)]
    out = t.update(_kit_frame(people), np.array([p for p, _ in people]), np.ones(4))
    assert np.allclose(out[red][0], box(4.8, 11.5)) and np.allclose(out[1 - red][0], box(1.2, 11.5))


def test_shuttle_of_the_next_court_is_ignored():
    """A camera that also sees the next court: its shuttle (the bigger blob, listed first) flies there
    the whole time and never comes near our players, so only ours is kept."""
    n = 60
    ours = np.stack([np.linspace(900, 1100, n), 400 - 200 * np.sin(np.linspace(0, np.pi, n))], 1)
    theirs = np.stack([np.linspace(100, 400, n), np.full(n, 250.0)], 1)
    blobs = [np.float32([theirs[i], ours[i]]) for i in range(n)]
    box = np.tile([850.0, 380.0, 950.0, 640.0], (n, 1))             # the player who hits ours at the start
    tracks = [dict(box=box, valid=np.ones(n, bool))]
    out = court_shuttle(blobs, tracks, float(np.hypot(1920, 1080)), 30.0)
    assert np.allclose(out, ours)
    alone = court_shuttle(blobs, [dict(box=box, valid=np.zeros(n, bool))], float(np.hypot(1920, 1080)), 30.0)
    assert np.allclose(alone, theirs)                                  # no player tracked yet: the biggest blob, as before


def test_manual_court_of_another_video_is_reported():
    from badminton_analytics.pipeline import check_manual_court
    right = Court([(736, 613), (1111, 620), (1712, 997), (161, 988)])
    wrong = Court([(671, 439), (1225, 456), (1854, 989), (24, 939)])
    img = np.full((1080, 1920, 3), (90, 120, 30), np.uint8)
    img = right.draw(img, (255, 255, 255), 5)
    said = []
    assert check_manual_court(right, [img] * 3, said.append) > 0.7 and not said
    assert check_manual_court(wrong, [img] * 3, said.append) < 0.5 and "WARNING" in said[0]
    assert check_manual_court(right, [], said.append) is None
