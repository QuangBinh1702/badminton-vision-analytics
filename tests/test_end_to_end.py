"""Slow tests on the sample clip: need weights/ and samples/ (skipped when absent)."""
import os

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = os.path.join(ROOT, "samples", "test_japan_open_2024.mp4")
WEIGHTS = os.path.join(ROOT, "weights")
needs_assets = pytest.mark.skipif(
    not (os.path.exists(VIDEO) and os.path.exists(os.path.join(WEIGHTS, "TrackNet_best.pt"))),
    reason="sample video or weights missing")


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    from badminton_analytics import analyze_video
    out = tmp_path_factory.mktemp("offline") / "out.mp4"
    return analyze_video(VIDEO, str(out), names="Near;Far", render=False, highlights=False, weights=WEIGHTS, log=lambda m: None)


@pytest.fixture(scope="module")
def offline_every_frame(tmp_path_factory):
    from badminton_analytics import analyze_video
    out = tmp_path_factory.mktemp("offline_full") / "out.mp4"
    return analyze_video(VIDEO, str(out), names="Near;Far", render=False, highlights=False, detect_fps=0, weights=WEIGHTS,
                         log=lambda m: None)


@needs_assets
def test_offline_reference_numbers(offline_every_frame):
    """Numbers of the original script on this clip (regression guard for the refactor), with the
    person detector run on every frame as it originally was."""
    offline = offline_every_frame
    assert offline["player_stride"] == 1
    assert offline["court_fit"] == pytest.approx(1.0, abs=0.01)
    assert [h["frame"] for h in offline["hits"]] == [30, 66, 79, 89, 122, 139, 167, 192, 240, 262, 293, 305, 334,
                                                      366, 388, 418, 444, 474, 490]
    # 41.03 before the tracker knew its players by their looks: a few boxes now differ (-0.1 m)
    assert [p["distance_m"] for p in offline["players"]] == pytest.approx([28.4, 40.93], abs=0.05)
    assert offline["hits"][10]["speed_kmh"] == pytest.approx(361.3, abs=1.0)
    assert offline["challenges"] == []          # the clip ends before the shuttle lands; no false landings mid-rally


@needs_assets
def test_sparse_person_detection_matches_every_frame(offline, offline_every_frame):
    """Default: players detected 5 times a second (every 6th frame here), the shuttle on every
    frame. Same hits, hitters and speeds as detecting players on every frame; distances within a
    few per cent (the path between two detections is interpolated)."""
    assert offline["player_stride"] == 6 and offline["detections_per_s"] < 6
    assert offline["frames"] == offline_every_frame["frames"]
    assert [h["slot"] for h in offline["hits"]] == [h["slot"] for h in offline_every_frame["hits"]]
    assert all(abs(a["frame"] - b["frame"]) <= 2 for a, b in zip(offline["hits"], offline_every_frame["hits"]))
    for a, b in zip(offline["hits"], offline_every_frame["hits"]):
        assert a.get("speed_kmh") == pytest.approx(b.get("speed_kmh"), abs=20.0)
    for a, b in zip(offline["players"], offline_every_frame["players"]):
        assert a["distance_m"] == pytest.approx(b["distance_m"], rel=0.06) and a["tracked_pct"] > 99


@needs_assets
def test_live_engine_agrees_with_offline(offline):
    from badminton_analytics import LiveAnalyzer, load_models
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    live = LiveAnalyzer(wh, fps, offline["court_corners"], names="Near;Far", models=load_models(WEIGHTS))
    updates, n = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        u = live.push(frame, tag=n)
        n += 1
        assert (u is None) == (n <= live.latency_frames)          # fixed latency, one update per frame
        if u:
            assert u.tag == u.frame_index == n - 1 - live.latency_frames
            updates.append(u)
    updates += live.flush()
    assert [u.frame_index for u in updates] == list(range(n))

    hits = live.summary()["hits"]
    assert live.summary()["awards"]["mvp"]["name"] in ("Near", "Far")      # the API carries the awards, as the card shows them
    assert [(h["frame"], h["player"], h["inferred"]) for h in hits] == \
           [(h["frame"], h["player"], h["inferred"]) for h in offline["hits"]]
    for a, b in zip(hits, offline["hits"]):
        assert a.get("speed_kmh") == pytest.approx(b.get("speed_kmh"), abs=2.0)
    dist = [p["distance_m"] for p in updates[-1].players]
    assert dist == pytest.approx([p["distance_m"] for p in offline["players"]], abs=0.2)
    # what a consumer sees adds up: every hit announced exactly once, counters consistent
    # speeds do not wait for the next hit to be final: most are on the very update that reports the hit,
    # as a provisional value that the final one then confirms
    first, provisional = {}, {}
    for u in updates:
        for e in u.events:
            if e["type"] in ("hit", "hit_update") and "speed_kmh" in e:
                first.setdefault(e["id"], u.frame_index - e["frame"])
                if e.get("speed_provisional"):
                    provisional.setdefault(e["id"], e["speed_kmh"])
    final = {h["id"]: h["speed_kmh"] for h in hits if "speed_kmh" in h}
    void = {h["id"] for h in hits if h.get("speed_unmeasured")}      # flight known but not timed: no speed after all
    last = {e["id"]: e for u in updates for e in u.events if e["type"] in ("hit", "hit_update")}
    assert all(last[i].get("speed_unmeasured") and "speed_kmh" not in last[i] for i in void & set(first))
    assert set(first) - void == set(final) and np.mean([lag == 0 for lag in first.values()]) >= 0.6
    assert max(first.values()) <= 1.2 * fps
    assert np.median([abs(provisional[i] - final[i]) for i in provisional if i in final]) < 1.0
    assert len(set(provisional) - set(final)) <= 0.25 * len(provisional)     # a preview rarely turns out void
    assert not any("speed_provisional" in h for h in hits)
    announced = [e["id"] for u in updates for e in u.events if e["type"] == "hit"]
    assert sorted(announced) == list(range(len(hits))) and updates[-1].n_hits == len(hits)
    assert updates[-1].max_speed_kmh == pytest.approx(max(h.get("speed_kmh", 0) for h in hits))
    assert not any(e["type"] == "landing" for u in updates for e in u.events)
    seen = np.mean([u.shuttle_xy is not None for u in updates])
    assert seen > 0.9


@needs_assets
def test_shot_types_replays_and_summary(tmp_path):
    """The whole show on the short clip: typed shots, three replay clips, and an annotated video
    that ends with the best replay and the summary card."""
    from badminton_analytics import analyze_video
    out = tmp_path / "show.mp4"
    stats = analyze_video(VIDEO, str(out), names="Chou;Lanier", duration=11, weights=WEIGHTS, log=lambda m: None)
    typed = [h for h in stats["hits"] if "shot" in h]
    assert len(typed) >= len(stats["hits"]) - 1 and {h["shot"] for h in typed} <= {"serve", "smash", "clear", "drop", "drive", "net", "lift"}
    assert stats["hits"][0]["shot"] == "serve"
    assert stats["awards"]["mvp"]["name"] in ("Chou", "Lanier") and stats["awards"]["hardest_hit"]["unit"] == "km/h"
    best = stats["highlights"][0]                                  # the 361 km/h winner-type shot at 9.7 s
    assert best["frame"] == 293 and best["shot"] == "smash" and best["speed_kmh"] > 300
    assert 1 <= len(stats["highlights"]) <= 3 and all(h["shot"] != "serve" for h in stats["highlights"])
    for h in stats["highlights"]:
        assert os.path.getsize(h["video"]) > 50_000 and os.path.exists(h["image"])
    cap = cv2.VideoCapture(str(out))
    frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), stats["fps"]
    assert frames > stats["frames"] + 4 * fps + 2 * 3 * fps        # the clip, a replay of ~2 s at a third speed, 4 s of card
    assert os.path.exists(str(tmp_path / "show_summary.jpg"))


VIDEO2 = os.path.join(ROOT, "samples", "test_jo2022_singles.mp4")


@pytest.mark.skipif(not (os.path.exists(VIDEO2) and os.path.exists(os.path.join(WEIGHTS, "TrackNet_best.pt"))),
                    reason="second sample video or weights missing")
def test_real_landing_is_called_the_same_offline_and_live(tmp_path):
    """Japan Open 2022 sample: the rally ends with the shuttle dropping just inside the near-left
    singles side line next to the receiving player (checked by eye on the frames)."""
    from badminton_analytics import analyze_stream, analyze_video
    off = analyze_video(VIDEO2, str(tmp_path / "o.mp4"), render=False, highlights=False, weights=WEIGHTS, log=lambda m: None)
    assert len(off["hits"]) == 27 and off["hits"][-1]["frame"] == 948 and off["hits"][-1]["slot"] == 1
    assert len(off["challenges"]) == 1
    ld = off["challenges"][0]
    assert (ld["frame"], ld["call"], ld["line"], ld["slot"], ld["estimated"]) == (992, "in", "sideline", 1, False)
    assert 0.10 < ld["margin_m"] < 0.25 and os.path.getsize(ld["video"]) > 50_000 and os.path.exists(ld["image"])
    # re-measured on the full-resolution frame: lower edge of the shuttle, a few px below TrackNet's centre
    assert ld["refined"] and ld["confident"] and ld["uncertainty_m"] < 0.02
    # measured in the image against the painted line: ~16.6 px from its outer edge, clear of the line
    assert ld["method"] == "line" and not ld["on_line"] and 15.5 < ld["margin_px"] < 17.5 and ld["uncertainty_px"] < 1.0
    assert 1.0 < ld["shuttle_xy"][1] - ld["coarse_shuttle_xy"][1] < 6.0 and abs(ld["shuttle_xy"][0] - ld["coarse_shuttle_xy"][0]) < 2.0

    events = []
    live = analyze_stream(VIDEO2, court=off["court_corners"], challenges=str(tmp_path / "live"), weights=WEIGHTS,
                          on_update=lambda u: events.extend(u.events), log=lambda m: None)
    # the cold-started live background sees the serve (frame 21) that whole-clip analysis misses
    assert [h["frame"] for h in live["hits"] if h["frame"] > 60] == [h["frame"] for h in off["hits"]]
    assert len(live["challenges"]) == 1
    lv = live["challenges"][0]
    assert (lv["frame"], lv["call"], lv["line"], lv["slot"]) == (992, "in", "sideline", 1)
    assert lv["method"] == "line" and lv["margin_m"] == pytest.approx(ld["margin_m"], abs=0.005)   # JPEG buffer vs file
    assert os.path.getsize(lv["video"]) > 50_000
    kinds = [e["type"] for e in events]
    assert kinds.count("hit") - kinds.count("hit_removed") == len(live["hits"]) and kinds.count("landing") == 1
    assert kinds.count("hit_removed") == 1


VIDEO3 = os.path.join(ROOT, "samples", "test_6rallies_odense.mp4")


@pytest.mark.skipif(not (os.path.exists(VIDEO3) and os.path.exists(os.path.join(WEIGHTS, "TrackNet_best.pt"))),
                    reason="third sample video or weights missing")
def test_six_rallies_edited_together(tmp_path):
    """Denmark Open sample: six rallies cut together, each ending with the shuttle on the floor.
    Checked by eye: 1 in (bounces and skids near the far left corner), 2 in (hits the floor a metre
    inside the near back line, then slides out of the court and the picture), 3 and 4 out (long,
    far end), 5 out (wide), 6 a fault at the net: the far player digs the shuttle out at the tape,
    it pops up and drops back on his own side (the broadcast score goes from 7-1 to 7-2)."""
    from badminton_analytics import analyze_stream, analyze_video
    off = analyze_video(VIDEO3, str(tmp_path / "o.mp4"), render=False, highlights=False, weights=WEIGHTS, log=lambda m: None)
    assert off["cuts"] == [150, 373, 822, 953, 1091]
    assert all(p["tracked_pct"] > 95 for p in off["players"])            # the far player is found again after each cut
    calls = [(c["call"], c["line"], c["slot"]) for c in off["challenges"]]
    assert calls == [("in", "sideline", 0), ("in", "baseline", 1), ("out", "baseline", 0), ("out", "baseline", 0),
                     ("out", "sideline", 0), ("out", "net", 1)]
    frames = [c["frame"] for c in off["challenges"]]
    assert all(abs(f - g) <= 2 for f, g in zip(frames, [121, 345, 795, 922, 1064, 1202]))
    second = off["challenges"][1]                # the first contact counts, not where the slide ended (0.9 m out)
    assert second["kind"] == "skid" and 0.6 < second["margin_m"] < 1.2 and second["confident"]
    assert [c["rally"] for c in off["challenges"]] == [0, 1, 2, 3, 4, 5]
    first = off["challenges"][0]                 # seen to bounce half a metre inside: a plain IN, no question mark
    assert first["kind"] == "bounce" and not first["estimated"] and first["confident"] and first["margin_m"] > 0.3
    # far back line: the shuttle touches down ~7 px (0.4 m) beyond it, then skids on to rest 16 px out.
    # The contact is what counts; that it moves between frames widens the uncertainty, but not past the margin
    third = off["challenges"][2]
    assert -0.65 < third["margin_m"] < -0.25 and third["spread_px"] > 5 and third["confident"]
    assert 0.15 < third["uncertainty_m"] < 0.35
    assert not any(h["frame"] in (909, 950) for h in off["hits"])       # "hits" around a shuttle already down
    # the shuttle starting to drop from where it hung over the net is not a hit by the near player
    assert [h["frame"] for h in off["hits"]][-1] == 1169 and off["hits"][-1]["slot"] == 1
    last = off["challenges"][-1]
    assert -0.6 < last["margin_m"] < -0.15 and last["confident"]

    live = analyze_stream(VIDEO3, court=off["court_corners"], challenges=str(tmp_path / "live"), weights=WEIGHTS,
                          log=lambda m: None)
    # live started cold (causal background, a slightly different shuttle track) agrees on every landing,
    # the first rally's bounce-and-skid included: the blob by the far player scooping the shuttle up stays
    # put, so it is not taken for the shuttle (court_shuttle) and no late "hit" swallows the landing
    solid = off["challenges"]
    assert [(c["call"], c["line"], c["slot"]) for c in live["challenges"]] == [(c["call"], c["line"], c["slot"]) for c in solid]
    assert all(abs(a["frame"] - b["frame"]) <= 2 for a, b in zip(live["challenges"], solid))
    assert live["cuts"] == off["cuts"]
    assert all(os.path.exists(c["image"]) and os.path.getsize(c["video"]) > 20_000 for c in live["challenges"])


@needs_assets
def test_server_api(tmp_path):
    from fastapi.testclient import TestClient
    from badminton_analytics.server import create_app
    client = TestClient(create_app(samples=os.path.dirname(VIDEO), weights=WEIGHTS, data=str(tmp_path)))
    assert client.get("/api/health").json()["status"] == "ok"
    src = next(s["source"] for s in client.get("/api/samples").json() if s["source"].endswith(os.path.basename(VIDEO)))
    court = client.post("/api/court", json={"source": src}).json()
    assert court["found"] and court["score"] > 0.9 and len(court["lines"]) == 12
    bad = client.post("/api/court", json={"source": src, "court": [[600, 540], [1300, 560], [1400, 1010], [500, 1010]]}).json()
    assert bad["score"] < court["score"]
    assert client.get("/api/frame", params={"source": src}).headers["content-type"] == "image/jpeg"
    assert client.post("/api/sessions", json={"source": "/etc/passwd"}).status_code == 400
    assert client.post("/api/sessions", json={"source": "sample:../weights/yolo11n.pt"}).status_code == 404
    assert "Badminton Analytics" in client.get("/").text

    # challenge library: saved evidence is listed, served and deletable without any session
    d = tmp_path / "challenges" / "abc123" / "1"
    d.mkdir(parents=True)
    (d / "challenge_01.jpg").write_bytes(b"jpg")
    (d / "challenge_01.mp4").write_bytes(b"mp4")
    (d / "challenge_01.json").write_text('{"id": 0, "session": "abc123", "run": 1, "call": "in", "saved_at": 5}')
    assert [c["call"] for c in client.get("/api/challenges").json()] == ["in"]
    assert client.get("/api/challenges/abc123/1/challenge_01.mp4").content == b"mp4"
    assert client.get("/api/challenges/abc123/1/challenge_01.json").status_code == 404
    assert client.get("/api/challenges/..%2F..%2Fweights/1/x.jpg").status_code == 404
    assert client.delete("/api/challenges/abc123/1/1").json() == {"deleted": 3}
    assert client.get("/api/challenges").json() == [] and not (tmp_path / "challenges" / "abc123").exists()


@needs_assets
def test_stopped_session_frees_its_slot(tmp_path):
    """Stopping a session in mid-run must end its thread and free its slot: a start made while all
    slots are busy waits in line ("queued") and begins as soon as the slot is free."""
    import time
    from fastapi.testclient import TestClient
    from badminton_analytics.server import create_app
    with TestClient(create_app(samples=os.path.dirname(VIDEO), weights=WEIGHTS, data=str(tmp_path), max_sessions=1)) as client:
        body = {"source": "sample:" + os.path.basename(VIDEO)}
        sid = client.post("/api/sessions", json=body).json()["id"]
        for _ in range(120):                                  # let it get well into the clip
            if client.get(f"/api/sessions/{sid}").json()["totals"].get("frames", 0) > 60:
                break
            time.sleep(0.25)
        again = client.post("/api/sessions", json=body)
        assert again.status_code == 200
        wid = again.json()["id"]
        time.sleep(1.0)
        waiting = client.get(f"/api/sessions/{wid}").json()
        assert waiting["status"] == "queued" and waiting["queue_position"] == 1
        assert client.get("/api/health").json()["queued"] == 1
        client.delete(f"/api/sessions/{sid}")
        for _ in range(120):
            if client.get(f"/api/sessions/{sid}").json()["status"] == "stopped":
                break
            time.sleep(0.25)
        assert client.get(f"/api/sessions/{sid}").json()["status"] == "stopped"
        for _ in range(120):                                  # the one in line takes the slot
            if client.get(f"/api/sessions/{wid}").json()["status"] != "queued":
                break
            time.sleep(0.25)
        assert client.get(f"/api/sessions/{wid}").json()["status"] in ("calibrating", "running")
        client.delete(f"/api/sessions/{wid}")
        for _ in range(120):
            if client.get(f"/api/sessions/{wid}").json()["status"] == "stopped":
                break
            time.sleep(0.25)


DOUBLES = os.path.join(ROOT, "samples", "test_doubles_2rallies_1080p.mp4")


@pytest.mark.skipif(not (os.path.exists(DOUBLES) and os.path.exists(os.path.join(WEIGHTS, "TrackNet_best.pt"))),
                    reason="doubles sample or weights missing")
def test_doubles_clip_with_two_camera_positions(tmp_path):
    """Two rallies from different matches edited together: the second scene gets its own court,
    offline from the cut and live within half a second of it, and four players are tracked."""
    from badminton_analytics import analyze_stream, analyze_video
    off = analyze_video(DOUBLES, str(tmp_path / "o.mp4"), players=4, render=False, challenges=False, highlights=False,
                        weights=WEIGHTS, log=lambda m: None)
    assert off["cuts"] == [724] and [c["frame"] for c in off["courts"]] == [0, 724]
    assert all(c["fit"] > 0.9 for c in off["courts"])
    shift = np.abs(np.float32(off["courts"][0]["corners"]) - np.float32(off["courts"][1]["corners"])).max()
    assert shift > 40                                                  # really another camera position
    second = [h for h in off["hits"] if h["frame"] > 724]
    assert len(second) >= 8
    for h in second:                                                   # everyone stands on their own half, on the court
        assert (h["court_xy"][1] < 6.7) == (h["slot"] >= 2) and -0.5 < h["court_xy"][1] < 13.9
    assert all(p["tracked_pct"] > 85 for p in off["players"])
    live = analyze_stream(DOUBLES, players=4, weights=WEIGHTS, log=lambda m: None)
    assert len(live["courts"]) == 2 and 724 <= live["courts"][1]["frame"] <= 790      # how soon depends on the machine
    assert np.abs(np.float32(live["courts"][1]["corners"]) - np.float32(off["courts"][1]["corners"])).max() < 3
    assert abs(len(live["hits"]) - len(off["hits"])) <= 3
