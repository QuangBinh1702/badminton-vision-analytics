"""Command line: badminton-analytics {analyze,live,serve,court,weights}

  analyze match.mp4 --names "Bình;Nam"           whole clip -> annotated video + stats JSON
  live rtsp://camera/stream --jsonl out.jsonl    live engine on a stream or file
  serve --samples ./videos                       HTTP/WebSocket service + demo page
  court match.mp4 court.json                     auto-detect the court once, save the corners
  weights                                        download the model weights

--names : near side (closest to camera) first, then ';', then far side; each side left->right
          as seen in the image. Singles: --players 2 --names "Near;Far".
--court : corners "x,y,x,y,x,y,x,y" in order far-left, far-right, near-right, near-left (outer
          doubles lines) or a JSON file from `court` / tools/pick_court.py. Default: auto-detect.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _common(p):
    p.add_argument("--yolo", help="custom detection weights (.onnx or .pt), class 0 = person")
    p.add_argument("--pose", default=None, help="custom RTMPose weights (.onnx) or 'none' to disable pose")
    p.add_argument("--reid", default=None, help="custom person re-identification network (.onnx, e.g. from training/reid_finetune.py)")
    p.add_argument("--no-local-search", action="store_true",
                   help="disable recovery using weak detections and extra crops for recently lost players")
    p.add_argument("--perspective-height", action="store_true",
                   help="judge a player's picture height by where he stands (fewer lost/swapped players on our labelled clips; off by default until more footage is labelled)")
    p.add_argument("--players", type=int, default=2, choices=[2, 4])
    p.add_argument("--names", default="")
    p.add_argument("--court", default=None)
    p.add_argument("--weights", default=None, help="directory with model weights")
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda when available)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="badminton-analytics", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="whole-clip analysis of a recording")
    p.add_argument("video")
    p.add_argument("--out", default=None)
    _common(p)
    p.add_argument("--stride", type=int, default=8, help="TrackNet window stride (8 = fastest)")
    p.add_argument("--detect-fps", type=float, default=None, help="person detections per second (default 5 singles / 10 doubles; 0 = every frame); the video keeps its own fps")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--reuse", action="store_true", help="reuse cached detections (*_cache.pkl) – fast re-runs")
    p.add_argument("--no-render", action="store_true", help="stats JSON only, no annotated video")
    p.add_argument("--no-challenges", action="store_true", help="skip the in/out evidence stills and clips")
    p.add_argument("--no-highlights", action="store_true", help="skip the replay clips and the summary outro")

    p = sub.add_parser("live", help="run the live engine on a stream URL or a file")
    p.add_argument("source")
    p.add_argument("--out", default=None, help="annotated video")
    p.add_argument("--jsonl", default=None, help="write one update per line (what a live consumer receives)")
    p.add_argument("--summary", default=None, help="write the final totals as JSON")
    p.add_argument("--challenges", default=None, help="directory for in/out evidence (still + clip per landing)")
    p.add_argument("--highlights", default=None, help="directory for the replay of each rally's best shot")
    _common(p)
    p.add_argument("--latency", type=float, default=1.3, help="seconds between a frame and its result")
    p.add_argument("--detect-fps", type=float, default=None, help="person detections per second (default 5 singles / 10 doubles; 0 = every frame); the video keeps its own fps")
    p.add_argument("--player-stride", type=int, default=None, help="detect players every N-th frame (overrides --detect-fps)")
    p.add_argument("--max-frames", type=int, default=None)

    p = sub.add_parser("serve", help="HTTP/WebSocket service and demo page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--samples", default=None, help="directory of demo videos offered on the page")
    p.add_argument("--uploads", default=None, help="directory for uploaded videos (default: temp dir)")
    p.add_argument("--data", default="badminton_data", help="where challenge evidence is kept (the library on the page)")
    p.add_argument("--allow-local-paths", action="store_true", help="let API callers open any file path here")
    p.add_argument("--max-sessions", type=int, default=2)
    p.add_argument("--yolo", help="custom detection weights (.onnx or .pt), class 0 = person")
    p.add_argument("--pose", default=None, help="custom RTMPose weights (.onnx) or 'none' to disable pose")
    p.add_argument("--weights", default=None)
    p.add_argument("--device", default=None)

    p = sub.add_parser("court", help="auto-detect the court and save its corners")
    p.add_argument("video")
    p.add_argument("out_json")

    p = sub.add_parser("weights", help="download model weights")
    p.add_argument("--dir", default=None)

    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        from .pipeline import analyze_video
        analyze_video(a.video, a.out, players=a.players, names=a.names, court=a.court, start=a.start,
                      duration=a.duration, stride=a.stride, detect_fps=a.detect_fps, render=not a.no_render, challenges=not a.no_challenges, highlights=not a.no_highlights,
                      reuse=a.reuse, local_search=not a.no_local_search, perspective_height=a.perspective_height,
                      weights=a.weights, device=a.device, yolo=a.yolo, pose=a.pose, reid=a.reid)
    elif a.cmd == "live":
        from .pipeline import analyze_stream
        source = int(a.source) if a.source.isdigit() else a.source
        summary = analyze_stream(source, a.out, jsonl=a.jsonl, challenges=a.challenges, highlights=a.highlights, players=a.players, names=a.names, court=a.court,
                                 latency_s=a.latency, player_stride=a.player_stride, detect_fps=a.detect_fps, max_frames=a.max_frames,
                                 weights=a.weights, device=a.device, yolo=a.yolo, pose=a.pose, local_search=not a.no_local_search,
                                 perspective_height=a.perspective_height, reid=a.reid)
        if a.summary:
            with open(a.summary, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=1)
    elif a.cmd == "serve":
        from .models import ensure_weights
        from .server import serve
        ensure_weights(a.weights)
        serve(a.host, a.port, samples=a.samples, uploads=a.uploads, data=a.data, weights=a.weights, device=a.device,
              yolo=a.yolo, pose=a.pose, allow_local_paths=a.allow_local_paths, max_sessions=a.max_sessions)
    elif a.cmd == "court":
        import cv2
        from .court import Court
        from .pipeline import sample_frames
        cap = cv2.VideoCapture(a.video)
        frames = sample_frames(cap, 0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not frames:
            sys.exit(f"cannot read {a.video}")
        court, score = Court.detect(frames)
        court.save(a.out_json)
        check = os.path.splitext(a.out_json)[0] + "_check.jpg"
        cv2.imwrite(check, court.draw(frames[0].copy(), (0, 0, 255), 2))
        print(f"line agreement {score:.2f} -> {a.out_json} (look at {check}; if the lines are off, "
              f"click the corners with tools/pick_court.py or on the demo page)")
    elif a.cmd == "weights":
        from .models import ensure_weights
        print(ensure_weights(a.dir))


if __name__ == "__main__":
    main()
