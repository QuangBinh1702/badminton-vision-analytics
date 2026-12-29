"""How well does a ReID network tell the hand-labelled players apart?  (independent of any tracker)

    python tools/eval_reid.py --clip eval/identity/vid194049_0-20s.json eval/courts/vid194049.json \\
                              --clip eval/identity/vid195615_90-120s.json eval/courts/vid195615.json \\
                              --onnx weights/yolo26n-reid.onnx runs/reid_ft.onnx

For every labelled time the detector is run, the box that holds a labelled player's chest point (and no other
labelled point, with little overlap from other boxes) is cropped as the tracker does (the middle half of the box,
Appearance.CROP_W), and the crops are embedded with each network.
Reported per clip (identities are only compared inside a clip):

  AUC      probability that a same-player pair at least 1 s apart is more similar than a different-player pair
  same/dif mean cosine similarity of those pairs
  top1     share of crops whose most similar crop (taken >= 1 s away) is the same player
  AUC-P4   AUC restricted to pairs that involve player 4 (the far player that the tracker loses)
  AUC-far  AUC restricted to pairs of two far-side players (P3 vs P4: both small, often the hardest pair)

'emb' is the network alone, 'full' the descriptor the tracker uses (colour histograms + network).
Crops are cached in --cache (an .npz per clip, made again when labels, court, detector or crop settings change), so
adding a network later costs seconds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from badminton_analytics.identity_eval import _holds  # noqa: E402
from badminton_analytics.models import file_tag  # noqa: E402
from badminton_analytics.players import Appearance, _parts_hist  # noqa: E402
from badminton_analytics.reid_harvest import iou_matrix  # noqa: E402
from badminton_analytics.reid_metrics import metrics  # noqa: E402


def collect(labels_path, court_path, detector, cache=None):
    """-> dict(crops (N,256,128,3) uint8, pid (N,), t (N,), players [names])."""
    from harvest_reid import detect_sample, load_court, look_crop
    key = repr((file_tag(labels_path), file_tag(court_path), file_tag(detector), Appearance.CROP_W, Appearance.CROP_H))
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if "key" in z and str(z["key"]) == key:
            return dict(crops=z["crops"], pid=z["pid"], t=z["t"], players=list(z["players"]))
        print(f"{cache}: made with other labels, detector or crop settings - collecting again", flush=True)
    from badminton_analytics.yolox_pose import YoloxDetector
    doc = json.load(open(labels_path, encoding="utf-8"))
    court, det = load_court(court_path), YoloxDetector(detector)
    cap = cv2.VideoCapture(doc["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    players = doc.get("players", ["P1", "P2", "P3", "P4"])
    crops, pid, ts = [], [], []
    for lab in doc["labels"]:
        pts = {n: lab[n] for n in players if lab.get(n)}
        if not pts:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(lab["t"] * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        boxes, confs = detect_sample(det, frame, court)
        keep = confs >= 0.3
        boxes, confs = boxes[keep], confs[keep]
        for k, (name, pt) in enumerate(pts.items()):
            held = [i for i, b in enumerate(boxes) if _holds(b, pt, 0.5)]
            others = [n for n, q in pts.items() if n != name]
            held = [i for i in held if not any(_holds(boxes[i], pts[n], 0.5) for n in others)]
            if len(held) != 1:
                continue
            i = held[0]
            b = boxes[i]
            if len(boxes) > 1 and iou_matrix(b[None], np.delete(boxes, i, 0)).max() > 0.15:
                continue
            crop = look_crop(frame, b)
            if crop.size:
                crops.append(cv2.resize(crop, (128, 256)))
                pid.append(players.index(name))
                ts.append(lab["t"])
    out = dict(crops=np.array(crops, np.uint8), pid=np.array(pid), t=np.array(ts, float), players=players)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        np.savez_compressed(cache, key=key, **out)
    return out


def embed(path, crops, bs=64):
    """(emb, full) unit vectors for BGR crops already at 128x256."""
    app = Appearance(path, None)
    net_fn = None
    if app.gpu is not None:
        net_fn = app._forward_gpu
    elif app.net is not None:
        def net_fn(blob):
            app.net.setInput(blob)
            return app.net.forward()
    else:
        raise RuntimeError(f"cannot load {path}")
    embs = []
    for i in range(0, len(crops), bs):
        blob = cv2.dnn.blobFromImages(list(crops[i:i + bs]), 1 / 255.0, (128, 256), swapRB=True)
        embs.append(net_fn(blob))
    emb = np.concatenate(embs)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    hist = np.stack([_parts_hist(c, (0, 0, c.shape[1], c.shape[0])) for c in crops])
    full = np.concatenate([hist, emb], axis=1) / np.sqrt(2.0)
    return emb, full


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", nargs=2, action="append", metavar=("LABELS", "COURT"), required=True)
    p.add_argument("--onnx", nargs="+", default=["weights/yolo26n-reid.onnx"])
    p.add_argument("--detector", default="weights/yolox_s_badminton_v1.onnx")
    p.add_argument("--cache", default="badminton_data/reid_eval")
    a = p.parse_args(argv)
    rows = {}
    for labels, court in a.clip:
        stem = os.path.splitext(os.path.basename(labels))[0]
        d = collect(labels, court, a.detector, os.path.join(a.cache, stem + ".npz"))
        print(f"\n{stem}: {len(d['crops'])} crops  " + " ".join(f"{n}:{int((d['pid'] == i).sum())}" for i, n in enumerate(d["players"])))
        print(f"  {'network':34s} {'desc':5s} {'AUC':>6s} {'same':>6s} {'dif':>6s} {'top1':>6s} {'AUC-P4':>7s} {'AUC-far':>8s}")
        for path in a.onnx:
            emb, full = embed(path, d["crops"])
            for nm, x in (("emb", emb), ("full", full)):
                m = metrics(x, d["pid"], d["t"], d["players"])
                rows.setdefault((path, nm), []).append(m)
                print(f"  {os.path.basename(path):34s} {nm:5s} {m['auc']:6.3f} {m['same']:6.2f} {m['dif']:6.2f} {m['top1']:6.2f} "
                      f"{m.get('auc_p4', float('nan')):7.3f} {m.get('auc_far', float('nan')):8.3f}")
    if len(a.clip) > 1:
        print("\nmean over clips")
        for (path, nm), ms in rows.items():
            print(f"  {os.path.basename(path):34s} {nm:5s} " + " ".join(f"{k} {np.nanmean([m.get(k, np.nan) for m in ms]):.3f}" for k in ("auc", "top1", "auc_p4", "auc_far")))


if __name__ == "__main__":
    main()
