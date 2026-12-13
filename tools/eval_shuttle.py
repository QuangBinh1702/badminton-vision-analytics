"""Evaluate shuttle tracking against TrackNet-style labels (Frame,Ball,x,y normalised).
Metric follows the TrackNetV3 paper: a prediction is correct if within `tol` px
(measured at 512x288, default 4 px) of a visible label.

usage: python tools/eval_shuttle.py VIDEO LABELS.csv --ckpt weights/TrackNet_best.pt [--stride 8] [--device cpu]
"""
import argparse
import csv
import time

import cv2
import numpy as np

from badminton_analytics.shuttle import NET_H, NET_W, clean_trajectory, load_tracknet, to_net_rgb, track_shuttle


def evaluate(xy, labels, wh, tol=4.0):
    sx, sy = NET_W / wh[0], NET_H / wh[1]
    tp = fp = tn = fn = 0
    for i, (vis, lx, ly) in enumerate(labels):
        if i >= len(xy):
            break
        has = not np.isnan(xy[i, 0])
        if vis:
            if has:
                d = np.hypot((xy[i, 0] - lx * wh[0]) * sx, (xy[i, 1] - ly * wh[1]) * sy)
                if d <= tol:
                    tp += 1
                else:
                    fp += 1  # wrong location counts as FP (paper convention)
            else:
                fn += 1
        else:
            if has:
                fp += 1
            else:
                tn += 1
    tot = tp + fp + tn + fn
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=(tp + tn) / max(tot, 1), precision=p,
                recall=r, f1=2 * p * r / max(p + r, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("labels")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    small = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small.append(to_net_rgb(f))
    small = np.stack(small)
    labels = []
    with open(a.labels) as fh:
        for row in csv.DictReader(fh):
            labels.append((int(row["Ball"]), float(row["x"]), float(row["y"])))

    model = load_tracknet(a.ckpt, a.device)
    t0 = time.time()
    xy, conf = track_shuttle(small, model, wh, stride=a.stride)
    dt = time.time() - t0
    print(f"frames={len(small)}  inference={dt:.1f}s  ({len(small) / dt:.1f} fps on {next(model.parameters()).device})")
    raw = evaluate(xy, labels, wh)
    clean, _ = clean_trajectory(xy, float(np.hypot(*wh)))
    cl = evaluate(clean, labels, wh)
    for name, m in [("raw TrackNetV3", raw), ("+ outlier filter & gap fill", cl)]:
        print(f"{name:30s} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f}  (TP={m['TP']} FP={m['FP']} TN={m['TN']} FN={m['FN']})")


if __name__ == "__main__":
    main()
