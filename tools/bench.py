"""Benchmark: run the offline analysis on a fixed set of clips and print one table of metrics.

usage: python tools/bench.py --out bench/<name>.json [--only NAME ...]
       python tools/bench.py --compare bench/A.json bench/B.json

Metrics per clip (no hand labels of hits exist yet, so hit counts are reported, not scored):
  court_err_cm   mean distance (court metres) between the court found and the hand-fitted court in
                 bench/courts/<clip>.json, over the 30 line intersections of the court (lower = better)
  tracked_pct    mean share of frames each player slot is tracked
  shuttle_pct    share of frames with the shuttle located
  hits, hits_per_min, speed_pct (hits with a speed), cuts (scene cuts declared), fps (tracking speed)
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLIPS = [  # name, file, players, start s, duration s
    ("huu_chinh", "samples/cặp Hữu Chính vs double Huy.mp4", 4, 90, 40),
    ("huy_nho", "samples/Huy nhỏ + Trung vs cặp Tuấn Anh.mp4", 4, 90, 40),
    ("huy_quan", "samples/Huy + Quân vs Trinh + Trung.mp4", 4, 90, 40),
    ("img5931", "samples/IMG_5931.MOV", 4, 90, 40),
    ("img5933", "samples/IMG_5933.MOV", 4, 90, 40),
    ("pengo", "samples/test_pengo.mp4", 4, 0, 40),
    ("jo2024", "samples/test_japan_open_2024.mp4", 2, 0, None),
    ("jo2022", "samples/test_jo2022_singles.mp4", 2, 0, None),
    ("doubles", "samples/test_doubles_2rallies_1080p.mp4", 4, 0, None),
    ("odense", "samples/test_6rallies_odense.mp4", 2, 0, None),
]


def court_error_cm(found_corners, label_path):
    from badminton_analytics.court import LINES, Court
    if not os.path.exists(label_path):
        return None
    ref = Court.load(label_path)
    got = Court(np.float32(found_corners))
    xs = sorted({p[0] for a, b in LINES for p in (a, b)})
    ys = sorted({p[1] for a, b in LINES for p in (a, b)})
    pts = np.float64(list(itertools.product(xs, ys)))
    back = got.to_court(ref.to_image(pts))
    return float(np.linalg.norm(back - pts, axis=1).mean() * 100)


def metrics(name, stats, elapsed):
    fps = stats["fps"]
    n = stats["frames"]
    hits = stats["hits"]
    sh = stats.get("shuttle") or {}
    vis = sh.get("visible_pct") if isinstance(sh, dict) else None
    if vis is None and isinstance(sh, list):
        vis = 100.0 * sum(p is not None for p in sh) / max(1, len(sh))
    err = court_error_cm(stats["court_corners"], os.path.join("bench", "courts", name + ".json"))
    return dict(
        court_err_cm=None if err is None else round(min(err, 9999), 1),
        tracked_pct=round(float(np.mean([p["tracked_pct"] for p in stats["players"]])), 1) if stats["players"] else 0.0,
        shuttle_pct=None if vis is None else round(float(vis), 1),
        hits=len(hits), hits_per_min=round(len(hits) / (n / fps / 60), 1),
        speed_pct=round(100.0 * sum(h.get("speed_kmh") is not None for h in hits) / max(1, len(hits)), 1),
        cuts=len(stats.get("cuts") or []), seconds=round(elapsed, 1), **feature_metrics(hits, stats.get("awards")))


def feature_metrics(hits, awards):
    """What the effects show: shot types, speeds past what a player can hit (no radar here, so
    a ceiling of plausibility, not accuracy), the fastest one (it is on the summary card), MVP."""
    speeds = [h["speed_kmh"] for h in hits if h.get("speed_kmh") is not None and not h.get("speed_provisional")]
    return dict(shot_pct=round(100.0 * sum(bool(h.get("shot")) for h in hits) / max(1, len(hits)), 1),
                over300=sum(s > 300 for s in speeds), max_kmh=round(max(speeds), 0) if speeds else None,
                mvp=(awards or {}).get("mvp", {}).get("name"))


def run(out, only):
    from badminton_analytics.pipeline import analyze_video
    res = {}
    os.makedirs("bench/runs", exist_ok=True)
    for name, path, players, start, dur in CLIPS:
        if only and name not in only:
            continue
        t = time.time()
        try:
            st = analyze_video(path, f"bench/runs/{name}.mp4", players=players, start=start, duration=dur,
                               render=False, challenges=False, highlights=False, log=lambda *a: None)
        except RuntimeError as e:             # no court found: the honest outcome for some camera positions
            res[name] = dict(court_err_cm=None, error=str(e), seconds=round(time.time() - t, 1))
            print(name, res[name], flush=True)
            continue
        res[name] = metrics(name, st, time.time() - t)
        print(name, res[name], flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


def run_live(out, only, mode, from_start=False):
    """The path the server takes: LiveAnalyzer fed frame by frame. mode "file": court from
    calibrate_file (as for an upload); "stream": court from the window's first 3 s (as for a URL)."""
    import cv2
    from badminton_analytics.court import Court
    from badminton_analytics.live import LiveAnalyzer, analysis_step
    from badminton_analytics.models import load_models
    from badminton_analytics.pipeline import calibrate_file
    res = {}
    models = None
    for name, path, players, start, dur in CLIPS:
        if only and name not in only:
            continue
        t = time.time()
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        f0 = int(start * fps)
        n_src = int((dur or 1e9) * fps)
        calib = []
        try:
            if mode == "file":
                court, _, calib, _ = calibrate_file(cap)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                calib = [fr for ok, fr in (cap.read() for _ in range(int(3 * fps))) if ok]
                calib = calib[::max(1, len(calib) // 25)]
                court, _ = Court.detect(calib)
        except RuntimeError:
            res[name] = dict(court_err_cm=None, error="no court")
            print(name, res[name], flush=True)
            continue
        t_cal = time.time() - t
        skip = 0
        if from_start:                      # as a session plays an upload: from its start, scored on the window only
            skip, n_src = f0 // analysis_step(fps), n_src + f0
            f0 = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        models = models or load_models()
        step = analysis_step(fps)
        live = LiveAnalyzer(wh, fps / step, court, players, models=models)
        live.seed_background(calib)
        ups = []
        k = 0
        while k < n_src:
            k += 1
            if (k - 1) % step:
                if not cap.grab():
                    break
                continue
            ok, fr = cap.read()
            if not ok:
                break
            u = live.push(fr)
            if u:
                ups.append(u)
        ups += live.flush()
        cap.release()
        st = live.summary()
        ups = ups[skip:]
        hits = [h for h in st["hits"] if h["frame"] >= skip]
        n = max(1, len(ups))
        used = live.court.at(skip + len(ups) // 2)       # the court in use mid-window (the camera may have moved)
        err = None if used.hidden else court_error_cm(used.corners, os.path.join("bench", "courts", name + ".json"))
        res[name] = dict(
            court_err_cm=None if err is None else round(min(err, 9999), 1), trusted=bool(getattr(court, "trusted", True)),
            tracked_pct=round(100.0 * np.mean([[p["valid"] for p in u.players] for u in ups]), 1),
            shuttle_pct=round(100.0 * sum(u.shuttle_xy is not None for u in ups) / n, 1),
            hits=len(hits), hits_per_min=round(len(hits) / (n / st["fps"] / 60), 1),
            speed_pct=round(100.0 * sum(h.get("speed_kmh") is not None for h in hits) / max(1, len(hits)), 1),
            cuts=len(st.get("cuts") or []), moves=len(st.get("courts") or []) - 1, calib_s=round(t_cal, 1),
            seconds=round(time.time() - t, 1), **feature_metrics(hits, st.get("awards")))
        res[name]["tracked_pct"] = float(res[name]["tracked_pct"])
        print(name, res[name], flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    keys = ["court_err_cm", "tracked_pct", "shuttle_pct", "hits", "hits_per_min", "speed_pct", "shot_pct", "over300",
            "max_kmh", "cuts"]
    print("| clip | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for name in A:
        if name in B:
            print(f"| {name} | " + " | ".join(f"{A[name].get(k)} → {B[name].get(k)}" for k in keys) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--live", choices=["file", "stream"], help="measure the live engine (the server's path) instead")
    ap.add_argument("--from-start", action="store_true", help="--live: play from the file's start, score the window only")
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.live:
        run_live(a.out, a.only, a.live, a.from_start)
    else:
        run(a.out, a.only)
