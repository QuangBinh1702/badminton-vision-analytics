"""Shot types, highlight choice, replay and summary rendering: no weights or video needed."""
import os

import cv2
import numpy as np
import pytest

from badminton_analytics.events import SHOT_LABELS, classify_shot, set_flight
from badminton_analytics.highlights import (awards, highlight_frames, pick_highlights, public_awards, render_highlight,
                                            summary_card)


@pytest.mark.parametrize("xy,height,dest,dest_h,flight,first,expected", [
    ([3.0, 12.5], 1.0, [2.5, 4.5], 1.2, 1.2, True, "serve"),        # low, opens the rally
    ([3.0, 12.0], 2.6, [3.5, 3.5], 0.6, 0.35, False, "smash"),      # overhead from the back, 87 km/h average
    ([3.0, 12.0], 2.4, [3.0, 1.0], 2.2, 1.3, False, "clear"),       # back court to back court, slow and high
    ([3.0, 11.5], 2.3, [2.0, 5.2], 0.4, 1.0, False, "drop"),        # back court to just over the net
    ([2.0, 8.0], 0.6, [3.0, 5.6], 0.5, 0.7, False, "net"),          # forecourt to forecourt
    ([2.0, 8.2], 0.5, [4.0, 1.2], 2.0, 1.2, False, "lift"),         # forecourt up to the back
    ([3.0, 10.0], 1.4, [3.0, 3.2], 1.2, 0.45, False, "drive"),      # flat and fast, shoulder height
])
def test_classify_shot(xy, height, dest, dest_h, flight, first, expected):
    assert classify_shot(xy, height, dest, dest_h, flight, first) == expected
    assert expected in SHOT_LABELS


def test_set_flight_fills_speed_shot_and_target():
    hit = dict(court_xy=[3.0, 12.0], height_m=2.6)
    set_flight(hit, [3.5, 3.5], 0.0, 0.35)                          # as when the shuttle lands: height 0
    assert hit["shot"] == "smash" and hit["target_xy"] == [3.5, 3.5] and hit["speed_kmh"] > hit["avg_kmh"] > 80
    set_flight(hit, [3.5, 3.5], 0.0, 0.01)                          # impossible flight time: nothing is kept
    assert "shot" not in hit and "speed_kmh" not in hit


def _hit(i, frame, slot, speed=None, shot=None, rally=0):
    h = dict(id=i, frame=frame, slot=slot, rally=rally, shuttle_xy=[300.0, 200.0])
    if speed is not None:
        h.update(speed_kmh=speed, shot=shot)
    return h


def test_pick_highlights_prefers_smashes_and_winners():
    hits = [_hit(0, 100, 0, 200, "drive"), _hit(1, 400, 1, 170, "smash"), _hit(2, 700, 0, 150, "clear"),
            _hit(3, 720, 1, 149, "drive"), _hit(4, 1000, 0)]
    assert [h["id"] for h in pick_highlights(hits)] == [1, 0, 2]            # 170 * 1.3 beats 200; 720 is too close to 700
    won = [dict(hit_id=0, call="in", slot=0)]
    assert [h["id"] for h in pick_highlights(hits, won, limit=1)] == [0]    # 200 * 1.15 beats 221
    assert pick_highlights([_hit(0, 10, 0)]) == []                          # nothing with a speed: no replay
    weak = [_hit(0, 100, 0, 300, "smash"), _hit(1, 400, 1, 400, "serve"), _hit(2, 700, 0, 90, "clear")]
    assert [h["id"] for h in pick_highlights(weak)] == [0]                  # not the serve, not a shot far below the best


def test_awards_count_points_for_both_ways_of_winning():
    hits = [_hit(0, 10, 0, 120, "net"), _hit(1, 40, 1, 300, "smash"), _hit(2, 70, 0, 90, "drop"), _hit(3, 99, 1, 80, "clear"),
            _hit(4, 130, 0, 60, "clear"), _hit(5, 160, 1, 70, "clear"), _hit(6, 190, 0, 50, "net"), _hit(7, 220, 1, 90, "drop")]
    players = [dict(distance_m=30.0), dict(distance_m=45.0)]
    a = awards(hits, players, ["An", "Bình"], [dict(call="in", slot=0), dict(call="out", slot=0), dict(call="out", slot=0)])
    assert a["wins"] == [1, 2] and a["mvp"] == 1                    # An's winner; An's two errors are Bình's points
    assert [row[1] for row in a["rows"]] == ["Bình", "Bình", "An"]  # ran most, hit hardest, softest hands


def test_awards_trust_only_what_was_seen():
    players = [dict(distance_m=10.0), dict(distance_m=12.0)]
    hits = [_hit(0, 10, 0, 120, "net"), _hit(1, 40, 1, 150, "clear"), dict(_hit(2, 70, 0, 400, "smash"), inferred=True),
            dict(_hit(3, 99, 1, 420, "smash"), speed_provisional=True)]
    a = awards(hits, players, ["An", "Bình"])
    assert a["fastest"] == [120, 150] and a["shots"] == [1, 2]      # a guessed hit: not at all; a provisional speed: not its speed
    assert [row[0] for row in a["rows"]] == ["CHẠY NHIỀU NHẤT", "CÚ ĐÁNH MẠNH NHẤT"]     # 1-2 shots each: no "softest hands"
    assert a["mvp"] == 1                                            # no line calls: more of everything


def test_awards_doubles_share_the_points_the_other_side_gives_away():
    players = [dict(distance_m=d) for d in (20.0, 25.0, 30.0, 18.0)]
    hits = [_hit(i, 10 + 30 * i, s, 100, "clear") for i, s in enumerate([0, 2, 1, 3, 0, 2])]
    a = awards(hits, players, ["A", "B", "C", "D"], [dict(call="out", slot=2), dict(call="in", slot=0)])
    assert a["wins"] == [2, 1, 0, 0] and a["mvp"] == 0              # C's error is a point for A and B; A's own winner
    p = public_awards(hits, players, ["A", "B", "C", "D"], [dict(call="out", slot=2), dict(call="in", slot=0)])
    assert p["mvp"]["name"] == "A" and p["mvp"]["wins"] == 2
    assert p["most_distance"] == dict(slot=2, name="C", value=30.0, unit="m", label="CHẠY NHIỀU NHẤT", text="30 m")
    assert p["hardest_hit"]["value"] == 100 and "best_touch" not in p


def _clip(n=20, wh=(640, 360)):
    rng = np.random.default_rng(0)
    frames = [rng.integers(40, 90, (wh[1], wh[0], 3), dtype=np.uint8) for _ in range(n)]
    states = [dict(box=[280.0, 120.0, 340.0, 260.0], shuttle=[300.0 + 4 * i, 110.0 + 2 * i]) for i in range(n)]
    return frames, states


def test_replay_is_slow_motion_with_a_beat_at_contact(tmp_path):
    frames, states = _clip()
    hit = dict(_hit(3, 500, 1, 286.0, "smash"), time_s=16.6)
    out = list(highlight_frames(frames, states, 8, hit, "Bình", (640, 360), 30.0))
    assert len(out) == 20 * 3 + 5 * 3 + int(0.35 * 30)             # every frame 3x, the 5 around contact 6x, plus the hold
    assert all(f.shape == (360, 640, 3) and f.dtype == np.uint8 for f in out)
    # the spotlight leaves the hitter's surroundings brighter than the far corner
    assert out[40][130:230, 270:370].mean() > 1.3 * out[40][20:70, 20:90].mean()
    paths = render_highlight(frames, states, 8, hit, "Bình", str(tmp_path / "h01"), 30.0)
    assert os.path.getsize(paths["video"]) > 5_000 and cv2.imread(paths["image"]).shape[:2] == (360, 640)
    cap = cv2.VideoCapture(paths["video"])
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == len(out)


def test_replay_copes_with_an_untracked_hitter_and_an_unknown_shot():
    frames, states = _clip(12)
    for s in states:
        s.update(box=None, shuttle=None)
    out = list(highlight_frames(frames, states, 5, dict(id=0, frame=5, slot=0), "An", (640, 360), 30.0))
    assert len(out) > 12 * 3


def test_summary_card():
    stats = dict(fps=30.0, frames=900, players=[dict(distance_m=30.0), dict(distance_m=45.0)],
                 hits=[_hit(0, 10, 0, 120, "net"), _hit(1, 40, 1, 300, "smash")], challenges=[dict(call="in", slot=1)])
    bg = np.full((720, 1280, 3), 120, np.uint8)
    card = summary_card(bg, stats, ["An", "Bình"], [np.full((200, 80, 3), 200, np.uint8), None])
    assert card.shape == bg.shape and abs(float(card.mean()) - float(bg.mean())) > 20      # darkened, with panels


def test_smash_sets_off_a_burst_under_the_player_while_play_goes_on():
    """In-play effect: the frames right after a smash differ from a plain HUD around the hitter's
    feet, the effect ends within a second, and other shots do not set it off."""
    from badminton_analytics.court import Court
    from badminton_analytics.render import HUD, Overlay
    court = Court.coerce([[622, 553], [1296, 554], [1411, 1015], [507, 1015]])
    players = [dict(valid=True, court_xy=[3.0, 10.5], box=[900.0, 640.0, 990.0, 900.0], distance_m=5.0),
               dict(valid=True, court_xy=[3.0, 3.0], box=[930.0, 470.0, 1000.0, 640.0], distance_m=6.0)]

    def run(kind):
        ov = Overlay(HUD((1920, 1080), court, ["An", "Bình"]), 30.0)
        out = []
        for i in range(40):
            shot = (1, "SMASH" if kind == "smash" else "PHÔNG CẦU", kind) if i == 5 else None
            out.append(ov.draw(np.full((1080, 1920, 3), 60, np.uint8), i, i / 30, players, [960.0, 500.0 + i], (), 1, 200.0, None, shot))
        return out

    smash, clear = run("smash"), run("clear")
    feet = (slice(600, 760), slice(760, 1180))                       # under the far player
    assert np.abs(smash[8][feet].astype(int) - clear[8][feet].astype(int)).mean() > 4       # burst + word
    assert (smash[8][feet][..., 2] > 200).sum() > 500                # plenty of amber/yellow pixels
    assert np.array_equal(smash[38][feet], clear[38][feet])          # gone again after 0.9 s
    assert np.array_equal(clear[8][feet], run("drop")[8][feet])      # only a smash sets it off


def test_one_highlight_per_rally_chosen_over_the_whole_rally():
    from badminton_analytics.highlights import best_of_rally, rally_highlights
    hits = [dict(_hit(i, 100 + 40 * i, 0, 120 + i), rally=0) for i in range(5)] + [dict(_hit(9, 900, 1, 90), rally=1)]
    hits[1].update(speed_kmh=250.0, shot="smash")
    hits += [dict(_hit(10, 1500, 0, 180, "smash"), rally=2), dict(_hit(11, 1540, 1, 60), rally=2)]
    assert [h["id"] for h in rally_highlights(hits)] == [1, 10]        # rally 1: two shots... no smash: no replay
    assert best_of_rally([hits[5]]) is None
    assert best_of_rally([dict(_hit(0, 10, 0, 150, "serve"), rally=0)]) is None


def test_live_recorder_finds_the_best_shot_of_a_long_rally_with_bounded_memory(tmp_path):
    """A 60 s rally whose best shot comes 3 s in: it is still the one replayed, with its own
    frames, while the recorder never holds more than about ten seconds of video."""
    from types import SimpleNamespace
    from badminton_analytics.highlights import HighlightRecorder
    fps = 30.0
    rec = HighlightRecorder(SimpleNamespace(names=["A", "B"], fps=fps), str(tmp_path))
    done = []
    rec._render = lambda hit, items, k, number: done.append((hit["id"], [it[0] for it in items], k))
    shots = {90 + 45 * i: dict(_hit(i, 90 + 45 * i, i % 2, 100.0 + (i * 37) % 60), rally=0) for i in range(38)}
    shots[90].update(speed_kmh=320.0, shot="smash")                     # the best one, at 3 s
    shots[135].update(speed_kmh=290.0, shot="smash")
    most = 0
    for f in range(1900):
        ev = []
        if f in shots:
            ev.append(dict(shots[f], type="hit", speed_provisional=True))
        if f - 45 in shots:                                             # final once the next shot has been played
            ev.append(dict(shots[f - 45], type="hit_update"))
        if f == 1850:
            ev.append(dict(type="landing", rally=0, hit_id=37, call="out", frame=1840))
        rec.feed_encoded(b"j", SimpleNamespace(frame_index=f, shuttle_xy=None, players=[dict(box=None), dict(box=None)], events=ev))
        most = max(most, rec.held_frames())
    rec.close()
    assert [d[0] for d in done] == [0]
    frames, k = done[0][1], done[0][2]
    assert frames[k] == 90 and frames[0] == 90 - 27 and frames[-1] == 90 + 33
    assert most <= 10.5 * fps
    assert rec.held_frames() <= 6 * fps and not rec.kept                # the rally's snippets are let go


def test_speed_tag_rides_with_the_shuttle():
    """The shot's speed is drawn next to the shuttle, follows it, counts up to the value, changes
    colour with speed and goes away when the shot is old or the shuttle is out of sight."""
    from badminton_analytics.court import Court
    from badminton_analytics.render import HUD, Overlay, speed_colour
    court = Court.coerce([[622, 553], [1296, 554], [1411, 1015], [507, 1015]])
    players = [dict(valid=False, court_xy=[0, 0], box=[0, 0, 1, 1], distance_m=0.0)] * 2
    ov = Overlay(HUD((1920, 1080), court, ["An", "Bình"]), 30.0)
    seen = []
    for i in range(120):
        xy = [400.0 + 8 * i, 600.0 - 2 * i] if i < 40 or i >= 50 else None       # out of sight for a third of a second
        speed = None if i < 10 else 180.0 if i < 100 else 320.0
        blank = np.full((1080, 1920, 3), 60, np.uint8)
        out = ov.draw(blank.copy(), i, i / 30, players, xy, [dict(court_xy=[3, 3], shuttle_xy=xy, frame=i)] if i in (10, 100) else (), 1, speed)
        tag = ov._speed_tag.__self__._tag_pos
        seen.append((None if tag is None else tag.copy(), ov._tag_alpha, ov._tag_val, out))
    assert seen[5][0] is None                                             # no speed yet: no tag
    pos, alpha, val, img = seen[30]
    assert alpha == 1.0 and val == 180.0
    assert np.hypot(*(pos - [400 + 8 * 30, 600 - 2 * 30])) < 160          # close to the shuttle...
    assert np.hypot(*(seen[30][0] - seen[20][0])) > 60                    # ...and moving with it
    x, y = int(pos[0]), int(pos[1])
    assert (img[y - 26:y + 26, x - 80:x + 80] > 240).all(-1).sum() > 150  # white digits on the pill
    assert seen[11][2] < 180.0 and seen[11][1] < 1.0                      # counts up and fades in
    assert seen[49][1] < 0.3 and seen[56][1] > 0.9                        # fades while unseen, back with the shuttle
    assert seen[75][1] == 0.0                                             # an old shot: faded out (1.8 s after it appeared)
    assert seen[110][2] > 300 and seen[110][1] == 1.0                     # the next shot brings it back
    assert speed_colour(90) != speed_colour(180) != speed_colour(320)
