"""Click the 4 outer court corners when auto-detection fails (needs a desktop/GUI).

  python tools/pick_court.py match.mp4 court.json [--time 3.0]
Order: far-left, far-right, near-right, near-left (outer doubles lines, as seen on screen).
Keys: u = undo, s = save, q = quit. Then: badminton-analytics analyze match.mp4 --court court.json
"""
import argparse
import sys

import cv2
import numpy as np

from badminton_analytics.court import Court

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("out_json")
ap.add_argument("--time", type=float, default=1.0)
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_MSEC, a.time * 1000)
ok, frame = cap.read()
if not ok:
    sys.exit("cannot read frame")
scale = min(1.0, 1400 / frame.shape[1])
labels = ["far-left", "far-right", "near-right", "near-left"]
pts = []


def redraw():
    img = frame.copy()
    for i, p in enumerate(pts):
        cv2.circle(img, tuple(map(int, p)), 8, (0, 0, 255), -1)
        cv2.putText(img, labels[i], (int(p[0]) + 10, int(p[1]) - 10), 0, 1, (0, 0, 255), 2)
    if len(pts) == 4:
        Court(np.float32(pts)).draw(img, (0, 255, 255), 2)
    msg = f"click {labels[len(pts)]}" if len(pts) < 4 else "s = save, u = undo"
    cv2.putText(img, msg, (20, 40), 0, 1.2, (0, 255, 255), 3)
    cv2.imshow("court", cv2.resize(img, None, fx=scale, fy=scale))


def on_mouse(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append((x / scale, y / scale))
        redraw()


cv2.namedWindow("court")
cv2.setMouseCallback("court", on_mouse)
redraw()
while True:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("u") and pts:
        pts.pop()
        redraw()
    elif k == ord("s") and len(pts) == 4:
        Court(np.float32(pts)).save(a.out_json)
        print("saved", a.out_json)
        break
    elif k == ord("q"):
        break
cv2.destroyAllWindows()
