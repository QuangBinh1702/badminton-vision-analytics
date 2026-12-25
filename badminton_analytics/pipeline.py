"""File in -> annotated video + stats JSON.

analyze_video   whole-clip analysis (the reference: sees the entire clip before deciding).
analyze_stream  the same file or a stream URL through the live engine, frame by frame; use it to
                rehearse a live integration or for recordings of any length.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .challenge import ChallengeRecorder, LandingDetector, describe, sequence_events, write_challenges
from .court import SCENE_SPANS, CameraFollower, Court, scene_court, scene_frames
from .court_auto import find_court, paint_masks, verify
from .events import SHOT_LABELS, HitSequencer, hit_candidates, hit_scores
from .highlights import (PRE_S, POST_S, HighlightRecorder, highlight_frames, pick_highlights, public_awards,
                         rally_highlights, render_highlight, shot_score, summary_card)
from .live import LiveAnalyzer, LiveRenderer, analysis_step, default_names, player_state, public_hit
from .models import load_models
from .players import SlotTracker, detect_due, detect_stride, finalize_tracks, reacquire_frames, recourt
from .render import HUD, Overlay
from .shuttle import CutDetector, NetPrep, ShuttleStream, clean_trajectory, court_shuttle, gap_frames, median_background

SCHEMA_VERSION = 4
TRACKER_CACHE_VERSION = 4


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_ffmpeg():
    """System ffmpeg, else the one shipped by the optional imageio-ffmpeg package, else None."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def finish_video(tmp, out, source=None, start=0.0, log=_log, audio_s=None, threads=None):
    """Re-encode OpenCV's mp4v output to H.264 (+ the source's audio). Without ffmpeg the mp4v
    file is kept as is: fine for VLC, not playable in browsers.
    audio_s: seconds of source audio to lay under the start of the video (the footage itself);
    whatever was appended after it - replay, summary card - plays silent instead of being cut off.
    threads: cap the encoder's threads (clips cut while a live analysis is running)."""
    exe = find_ffmpeg()
    if exe is None:
        os.replace(tmp, out)
        log("ffmpeg not found: output left as MPEG-4 Part 2 without audio (pip install imageio-ffmpeg to fix)")
        return
    cmd = [exe, "-v", "error", "-y", "-i", tmp]
    if source and os.path.exists(str(source)):
        cmd += ["-ss", str(start)] + (["-t", f"{audio_s:.3f}"] if audio_s else []) + ["-i", str(source)]
        cmd += ["-map", "0:v", "-map", "1:a?", "-c:a", "aac"] + ([] if audio_s else ["-shortest"])
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"]
    cmd += (["-threads", str(threads)] if threads else []) + [out]
    subprocess.run(cmd, check=True)
    os.remove(tmp)


def sample_frames(cap, f0, f1, count=25, seek=None):
    """`count` frames spread evenly over frames f0..f1 of a seekable video.
    seek=None reads short clips in one sequential pass (faster than 25 keyframe seeks, and frame
    exact); seek=True always seeks, as the original script did."""
    wanted = np.linspace(f0, max(f0, f1 - 1), count).astype(int)
    frames = []
    if not seek and (seek is False or f1 - f0 <= 2000):
        pick = set(int(i) for i in wanted)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for i in range(f0, int(wanted[-1]) + 1):
            if not cap.grab():
                break
            if i in pick:
                frames.append(cap.retrieve()[1])
        return frames
    for i in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    return frames


def calibrate_file(cap, detector=None):
    """Court of a recording, from its first 10 s: the camera may be moved later on, and frames from
    all over the file then blur into a court that fits none of them. Only if the opening shows no
    convincing court (titles, a close-up) the whole file is sampled too.
    -> (Court, fit, frames used, line mask); raises RuntimeError when there is none."""
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    head = min(n, int(10 * fps))
    best = None
    for end in [head] + ([n] if n > head else []):
        frames = sample_frames(cap, 0, end)
        if not frames:
            continue
        court, fit, info = find_court(frames, detector=detector)
        if court is None:
            continue
        court.trusted, court.method = bool(info.get("trusted")), info.get("method")
        if best is None or (court.trusted and not best[0].trusted) or fit > best[1] + 0.05:
            best = (court, float(fit), frames, None)
        if best[0].trusted:
            break
    if best is None:
        raise RuntimeError("court not found - pass corners manually (--court)")
    bg = np.median(np.stack(best[2]), axis=0).astype(np.uint8)
    mask = np.zeros(bg.shape[:2], np.uint8)
    for m in paint_masks(bg).values():
        mask |= m
    return best[:3] + (mask,)


def replay_window(cap, f0, hit, tracks, sh_xy, fps, cuts=()):
    """Frames and per-frame state around a shot, kept inside its scene. -> (frames, states, contact index)."""
    n = len(sh_xy)
    a = max(hit["frame"] - int(PRE_S * fps), max((c for c in cuts if c <= hit["frame"]), default=0))
    b = min(hit["frame"] + int(POST_S * fps), min((c for c in cuts if c > hit["frame"]), default=n) - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + a)
    frames = []
    for _ in range(a, b + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    tr = tracks[hit["slot"]]
    states = [dict(box=tr["box"][f] if tr["valid"][f] else None, shuttle=None if np.isnan(sh_xy[f, 0]) else sh_xy[f])
              for f in range(a, a + len(frames))]
    return frames, states, hit["frame"] - a


MIN_MANUAL_SUPPORT = 0.6    # measured on 5 club videos: right corners 0.77-0.97, another video's corners at most 0.45


def check_manual_court(court, frames, log=_log):
    """Warn when corners given by hand do not lie on the painted lines - typically the court file of
    another video, which ruins player tracking without any error. -> support 0..1, None if not measurable."""
    if not frames:
        return None
    _, support = verify(court, frames)
    if support < MIN_MANUAL_SUPPORT:
        log(f"WARNING: the court corners given do not match the lines in this video (match {support:.2f}, normally "
            f"above {MIN_MANUAL_SUPPORT}) - is it the court of another video? Players will be lost or mixed up. "
            "Check *_court_check.jpg, or leave out --court to detect the court automatically")
    return support


def _follow(tracker, court, moves, moved, at):
    """The camera was moved (no cut): from frame `at` on the court is `moved` - as LiveAnalyzer._use_court."""
    court.add_scene(at, moved)
    moves.append((at, moved.corners))
    old = tracker.court
    tracker.change_court(moved)
    for i in range(at, len(tracker.records)):
        tracker.records[i] = recourt(tracker.records[i], moved, old)


def _court_after_cut(video, frame, n_left, current, base_fit):
    """Offline: the court of the scene starting at absolute `frame`, if it is not `current`'s.
    -> (Court, fit) or (None, None)."""
    cap = cv2.VideoCapture(video)
    try:
        for span in SCENE_SPANS:
            frames = []
            for off in scene_frames(min(span, max(2, n_left - 1))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame + off)
                ok, fr = cap.read()
                if ok:
                    frames.append(fr)
            if not frames:
                break
            found, fit = scene_court(current, frames, base_fit)
            if found is not None:
                return found, fit
            if fit is not None or span >= n_left:           # still the same court / nothing more to look at
                break
    finally:
        cap.release()
    return None, None


def analyze_video(video, out=None, *, players=2, names=None, court=None, start=0.0, duration=None,
                  stride=8, detect_fps=None, render=True, challenges=True, highlights=True, reuse=False, weights=None, device=None,
                  detector=None, yolo=None, pose=None, tracknet=None, log=_log, local_search=True, perspective_height=False, reid=None):
    """Whole-clip analysis of a fixed-camera recording.

    Writes <out stem>_stats.json and <out stem>_court_check.jpg, plus the annotated video `out`
    (default <video>_analysed.mp4) unless render=False. Returns the stats dict.
    names: near side first, each side left to right ("Near;Far" or "A,B;C,D" or a list).
    court: None = auto-detect; else corners / "x,y,..." / JSON path (see Court.coerce).
    challenges: for every landing, write an annotated still and a slow-motion clip into
           <out stem>_challenges/ (the in/out calls themselves are always in the stats).
    highlights: write a slow-motion replay of each rally's best shot (chosen over the whole rally)
           into <out stem>_highlights/, and close the annotated video with the best of them
           followed by a summary card.
    detect_fps: person detections per second (default None: 5 for singles, 10 for doubles; 0 = every
           frame). The output video keeps the source frame rate: positions in between are
           interpolated, and the shuttle is tracked on every frame.
    reuse: reuse detections cached by a previous run (<out stem>_cache.pkl) to redo events/rendering.
    local_search: recover recent misses from weak detections and small crops when supported.
    perspective_height: judge a player's height in the picture by where he stands (see SlotTracker);
           better on our labelled clips (eval/identity/README.md), off until more footage is labelled.
    """
    out = out or os.path.splitext(video)[0] + "_analysed.mp4"
    stem = os.path.splitext(out)[0]
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(start * fps)
    f1 = total if duration is None else min(total, f0 + int(duration * fps))
    pstride = detect_stride(fps, detect_fps, players)
    log(f"video {wh[0]}x{wh[1]} @ {fps:.2f} fps, frames {f0}..{f1}, players detected every {pstride} frame(s)")

    # ---------------------------------------------------------------- 1. court
    court = Court.coerce(court)
    cscore = None
    if court is None:
        court, cscore, info = find_court(sample_frames(cap, f0, f1, seek=True))
        if court is None:
            raise RuntimeError("court not found - pass corners manually (--court)")
        court.trusted, court.method = bool(info.get("trusted")), info.get("method")
        log(f"court: auto-detected ({court.method}), score {cscore:.2f}")
        if not court.trusted:
            log("WARNING: the court found may be wrong – check *_court_check.jpg and pass court corners if it is")
    else:
        log("court: manual corners")
        check_manual_court(court, sample_frames(cap, f0, f1, count=9, seek=True), log)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ok, first = cap.read()
    # OpenCV's imwrite can garble Vietnamese filenames on Windows.
    cv2.imencode(".jpg", court.draw(first.copy(), (0, 0, 255), 2))[1].tofile(stem + "_court_check.jpg")

    courts = [dict(frame=0, corners=court.corners, fit=cscore)]     # one per camera position
    cache = stem + "_cache.pkl"
    # Records contain court coordinates and slot assignments. Old caches
    # without calibration metadata cannot safely be reused after a correction.
    model_key = yolo
    if yolo and detector is None and os.path.isfile(yolo):
        from .models import _sha256
        model_key = (os.path.abspath(yolo), _sha256(yolo))
    pose_key = pose
    if pose and detector is None and os.path.isfile(pose):
        from .models import _sha256
        pose_key = (os.path.abspath(pose), _sha256(pose))
    reid_key = reid
    if reid and os.path.isfile(reid):
        from .models import _sha256
        reid_key = (os.path.abspath(reid), _sha256(reid))
    cache_key = (os.path.abspath(video), os.stat(video).st_mtime_ns, f0, f1, players, stride, pstride, court.corners,
                 local_search, detector is None, model_key, TRACKER_CACHE_VERSION, pose_key, bool(perspective_height), reid_key)
    cached, n_det = None, None
    if reuse and os.path.exists(cache):
        with open(cache, "rb") as fh:
            cached = pickle.load(fh)
        if len(cached) != 8 or cached[5] != cache_key:
            log("cache missing metadata or video, court or tracking settings changed: analysing again")
            cached = None
    if cached is not None:
        records, sh_xy, n, cuts, scenes, _, search_stats, moves = cached
        for at, corners, fit in scenes:
            courts.append(dict(frame=at, corners=corners, fit=fit))
        for at, corners in sorted(moves + [(c["frame"], c["corners"]) for c in courts[1:]]):
            court.add_scene(at, Court(np.float32(corners)))          # camera moves and new scenes, in order
        log("loaded cached players + shuttle track")
    else:
        models = load_models(weights, device, yolo=yolo, pose=pose, tracknet=tracknet, detector=detector, reid=reid)
        prep = NetPrep(models.device)                       # TrackNet input + cut-detector thumbnail, as live does
        # ------------------------------------------------------------ 2. background for TrackNet
        step = max(1, (f1 - f0) // 300)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        bg_frames = []
        for i in range(f1 - f0):
            if not cap.grab():
                break
            if i % step == 0:
                bg_frames.append(prep(cap.retrieve()[1])[0])
        bg = median_background(bg_frames)
        del bg_frames

        # ------------------------------------------------------------ 3. players + shuttle, one pass
        tracker = SlotTracker(players, court, reacquire_after=reacquire_frames(fps), fps=fps,
                              appearance=getattr(models, "appearance", None),
                              local_detector=getattr(models.detector, "detect_local", None) if local_search else None,
                              perspective_height=perspective_height)
        scene0 = 0                                          # detection rhythm restarts at every cut
        stream = ShuttleStream(models.tracknet, wh, bg, stride=stride, exact_tail=True, all_blobs=True)
        raw, cuts, cutter = [], [], CutDetector()
        base_fit = cscore
        follower, follow_every = CameraFollower(), max(8, int(round(0.5 * fps)))   # as LiveAnalyzer
        moves = []
        pool = ThreadPoolExecutor(max_workers=1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        t0 = time.time()
        for fi in range(f0, f1):
            ok, fr = cap.read()
            if not ok:
                break
            small = pool.submit(prep, fr)                   # resize (CPU: in parallel with the detector)
            if cutter.push(fr, small.result()[1]):
                cuts.append(fi - f0)
                scene0 = fi - f0
                tracker.reset()
                found, fit = _court_after_cut(video, fi, f1 - fi, tracker.court, base_fit)
                if found is not None:                       # the camera shows the court elsewhere from here on
                    court.add_scene(fi - f0, found)
                    courts.append(dict(frame=fi - f0, corners=found.corners, fit=round(fit, 3)))
                    tracker.court, base_fit = found, fit
                    log(f"frame {fi - f0}: new camera position, court detected again (line agreement {fit:.2f})")
                follower.reset()
            elif (fi - f0) % follow_every == 0 and fi - f0 - scene0 >= follow_every:
                moved = follower.check(fr, tracker.court)
                if isinstance(moved, Court) and not tracker.court.hidden:
                    at = max(scene0, fi - f0 - follow_every // 2)   # the move happened between two checks
                    _follow(tracker, court, moves, moved, at)
                    log(f"frame {fi - f0}: camera moved, court moved along")
            if detect_due(fi - f0, scene0, pstride) or tracker.wants_detection():
                tracker.detect(fr, models.detector)
            else:
                tracker.skip()
            raw += stream.push(small.result()[0])
            if (fi - f0) % 200 == 0:
                log(f"tracking: frame {fi - f0}/{f1 - f0}")
        raw += stream.flush()
        pool.shutdown()
        records, n = tracker.records, len(tracker.records)
        n_det = tracker.n_updates
        search_stats = tracker.search_stats()
        if tracker.n_searches or tracker.n_weak_recovered:
            log(f"player recovery: {tracker.n_weak_recovered} from weak detections, "
                f"{tracker.n_recovered} from {tracker.n_searches} local searches")
        own = court_shuttle([r[2] for r in raw], finalize_tracks(records, fps, breaks=cuts, hold=pstride - 1),
                            float(np.hypot(*wh)), fps, cuts)
        sh_xy, _ = clean_trajectory(own, float(np.hypot(*wh)), max_gap=gap_frames(fps), breaks=cuts)
        dt = time.time() - t0
        log(f"tracking done in {dt:.0f}s ({n / max(dt, 1e-6):.1f} fps on {models.device}), "
            f"shuttle visible in {np.mean(~np.isnan(sh_xy[:, 0])) * 100:.0f}% of frames")
        with open(cache, "wb") as fh:
            scenes = [(c["frame"], c["corners"], c["fit"]) for c in courts[1:]]
            pickle.dump((records, sh_xy, n, cuts, scenes, cache_key, search_stats, moves), fh)

    # ---------------------------------------------------------------- 4. events
    if cuts:
        log(f"scene cuts at frames {cuts}: each part is treated as its own rally")
    tracks = finalize_tracks(records, fps, breaks=cuts, hold=pstride - 1, court=court)
    names = default_names(names, players)
    score = hit_scores(sh_xy, fps, wh[1], breaks=cuts)
    seq, lands = HitSequencer(players, fps, frame_h=wh[1]), LandingDetector(court, players, names, fps, wh)
    events = sequence_events(seq, lands, score, hit_candidates(score, sh_xy, tracks, fps), sh_xy, tracks, 0, n,
                             cuts=cuts, final=True)
    hits, landings = seq.hits, lands.landings
    for kind, h in events:
        if kind == "hit_removed":
            log(f"frame {h['frame']}: not a hit by {names[h['slot']]} after all (withdrawn once the landing was seen)")
    log(f"hits: {len(hits)}  speeds: {[round(h['speed_kmh']) for h in hits if 'speed_kmh' in h]}")

    log(f"landings: {[(ld['frame'], ld['call'], ld['margin_m']) for ld in landings]}")
    if challenges and landings:
        write_challenges(video, landings, sh_xy, court, players, stem + "_challenges", fps, f0)
    stats = dict(
        schema_version=SCHEMA_VERSION, video=os.path.basename(video), fps=fps, frames=n, frame_size=list(wh),
        player_stride=pstride, detect_fps=round(fps / pstride, 2),
        detections_per_s=None if n_det is None else round(n_det * fps / max(n, 1), 2),
        local_search=search_stats,
        court_fit=cscore, court_corners=court.corners, courts=courts, cuts=cuts,
        players=[dict(name=names[k], distance_m=round(float(p["dist"][-1]), 2),
                      tracked_pct=round(float(p["valid"].mean() * 100), 1)) for k, p in enumerate(tracks)],
        hits=[public_hit(h, names, fps) for h in hits],
        challenges=landings,
        shuttle=dict(visible_pct=round(float(np.mean(~np.isnan(sh_xy[:, 0])) * 100), 1),
                     xy=[None if np.isnan(p[0]) else [round(float(p[0]), 1), round(float(p[1]), 1)] for p in sh_xy]),
    )
    stats["awards"] = public_awards(stats["hits"], stats["players"], names, landings)
    picks = rally_highlights(stats["hits"], landings) if highlights else []
    stats["highlights"] = []
    for j, hit in enumerate(picks):
        os.makedirs(stem + "_highlights", exist_ok=True)
        frames, states, k = replay_window(cap, f0, hit, tracks, sh_xy, fps, cuts)
        if k < len(frames):
            paths = render_highlight(frames, states, k, hit, names[hit["slot"]],
                                     os.path.join(stem + "_highlights", f"highlight_{j + 1:02d}"), fps)
            stats["highlights"].append(dict(hit, number=j + 1, **paths))
    if picks:
        log(f"highlights (best of each rally): {[(h['rally'], h['frame'], h.get('shot'), round(h['speed_kmh'])) for h in picks]}")
    winners = {ld["hit_id"] for ld in landings if ld["call"] == "in"}
    picks = sorted(picks, key=lambda h: -shot_score(h, winners)) or (pick_highlights(stats["hits"], landings, limit=1) if highlights else [])
    with open(stem + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- 5. render
    if render:
        t0 = time.time()
        overlay = Overlay(HUD(wh, court, names, max(float(p["dist"][-1]) for p in tracks) * 1.1), fps)
        tmp = stem + "_noaudio.mp4"
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, wh)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        hit_frames = {h["frame"]: h for h in hits}
        calls = {ld["frame"]: (*describe(ld), ld["shuttle_xy"]) for ld in landings}
        n_hits, speed = 0, None
        for i in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            new = [hit_frames[i]] if i in hit_frames else []
            shot = None
            for h in new:
                n_hits += 1
                speed = h.get("speed_kmh", speed)
                if h.get("shot"):
                    shot = (h["slot"], SHOT_LABELS[h["shot"]], h["shot"])
            state = [player_state(k, names[k], p["valid"][i], p["xy"][i], p["box"][i], p["dist"][i])
                     for k, p in enumerate(tracks)]
            vw.write(overlay.draw(fr, i, i / fps, state, sh_xy[i], new, n_hits, speed, calls.get(i), shot))
        if highlights and hits:                             # outro: the best shot again, then the summary
            last = fr
            if picks:
                frames, states, k = replay_window(cap, f0, picks[0], tracks, sh_xy, fps, cuts)
                if k < len(frames):
                    for frame in highlight_frames(frames, states, k, picks[0], names[picks[0]["slot"]], wh, fps):
                        vw.write(frame)
                    last = frames[k]
            thumbs = []
            for tr in tracks:
                f = picks[0]["frame"] if picks and tr["valid"][picks[0]["frame"]] else int(np.argmax(tr["valid"]))
                x1, y1, x2, y2 = (int(v) for v in tr["box"][f]) if tr["valid"][f] else (0, 0, 0, 0)
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + f)
                ok, shot_frame = cap.read()
                thumbs.append(shot_frame[max(0, y1):y2, max(0, x1):x2] if ok and y2 > y1 and x2 > x1 else None)
            card = summary_card(last, stats, names, thumbs)
            cv2.imwrite(stem + "_summary.jpg", card)
            for _ in range(int(4 * fps)):
                vw.write(card)
        vw.release()
        finish_video(tmp, out, video, start, log, audio_s=n / fps)
        log(f"render done in {time.time() - t0:.0f}s -> {out}")
    cap.release()
    return stats


def analyze_stream(source, out=None, *, jsonl=None, challenges=None, highlights=None, players=2, names=None, court=None,
                   calib_s=3.0,
                   latency_s=1.3, player_stride=None, detect_fps=None, max_frames=None, weights=None, device=None,
                   detector=None, on_update=None, log=_log, local_search=True, yolo=None, pose=None, perspective_height=False, reid=None):
    """Run the live engine over a file or stream URL (rtsp://, rtmp://, http://, device index).

    out: annotated video (drawn `latency` behind, as a live overlay would be). jsonl: one update per
    line, exactly what a live consumer receives. on_update(update): callback per frame.
    challenges: directory for the still + clip of every landing (in/out evidence).
    highlights: directory for the replay of each rally's best shot.
    court=None auto-calibrates on the first calib_s seconds (those frames are then analysed too
    when the source is a seekable file, and skipped on a live stream). Returns the summary dict.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    court = Court.coerce(court)
    cscore, calib = None, []
    if court is None:
        for _ in range(max(8, int(calib_s * fps))):
            ok, fr = cap.read()
            if not ok:
                break
            calib.append(fr)
        calib = calib[::max(1, len(calib) // 25)]
        court, cscore = Court.detect(calib)
        log(f"court: auto-detected on the first {calib_s:.0f}s ({court.method}), score {cscore:.2f}")
        if not court.trusted:
            log("WARNING: the court found may be wrong – pass court corners (--court) if it is")
        if isinstance(source, str) and os.path.exists(source):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    step = analysis_step(fps)
    fps = fps / step                       # 50/60 fps sources are analysed at 25/30 fps

    live = LiveAnalyzer(wh, fps, court, players, names, latency_s=latency_s, player_stride=player_stride, detect_fps=detect_fps,
                        models=load_models(weights, device, detector=detector, yolo=yolo, pose=pose, reid=reid), local_search=local_search,
                        perspective_height=perspective_height)
    live.seed_background(calib)
    del calib
    hud = LiveRenderer(live) if out else None
    stem = os.path.splitext(out)[0] if out else None
    vw = cv2.VideoWriter(stem + "_noaudio.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, wh) if out else None
    jf = open(jsonl, "w", encoding="utf-8") if jsonl else None
    proofs = {}
    rec = ChallengeRecorder(live, challenges, on_ready=lambda ld: proofs.__setitem__(ld["id"], ld)) if challenges else None

    replays = []
    hl = HighlightRecorder(live, highlights, on_ready=replays.append) if highlights else None

    def handle(u):
        if rec:
            rec.feed(u.tag, u)
        if hl:
            hl.feed(u.tag, u)
        if jf:
            jf.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")
        if vw:
            vw.write(hud.draw(u.tag, u))
        if on_update:
            on_update(u)

    t0, n, k = time.time(), 0, 0
    while max_frames is None or k < max_frames:
        k += 1
        if (k - 1) % step:                 # skipped frame: decoded (needed for the next ones), not converted
            if not cap.grab():
                break
            continue
        ok, fr = cap.read()
        if not ok:
            break
        u = live.push(fr, tag=fr if vw or rec or hl else None)
        n += 1
        if u:
            handle(u)
        if n % 300 == 0:
            log(f"frame {n}: {n / (time.time() - t0):.1f} fps, hits {live.n_hits}")
    for u in live.flush():
        handle(u)
    dt = time.time() - t0
    cap.release()
    if rec:
        rec.close()
    if hl:
        hl.close()
    if jf:
        jf.close()
    if vw:
        vw.release()
        finish_video(stem + "_noaudio.mp4", out, source if isinstance(source, str) else None, 0.0, log)
    summary = dict(live.summary(), schema_version=SCHEMA_VERSION, court_fit=cscore, frame_size=list(wh),
                   processing_fps=round(n / max(dt, 1e-6), 1), device=live.models.device)
    summary["challenges"] = [proofs.get(ld["id"], ld) for ld in live.landing.landings]
    summary["highlights"] = sorted(replays, key=lambda h: h["number"])
    log(f"{n} frames in {dt:.0f}s ({summary['processing_fps']} fps on {summary['device']}), hits {len(summary['hits'])}")
    return summary
