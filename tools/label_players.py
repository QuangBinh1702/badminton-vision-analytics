"""Hand-label who is who (P1..P4) in a doubles clip, to score the player tracker honestly.

Two ways to work:

* ``serve`` - a small local web page (standard library only, any browser): shows a frame every ``--step``
  seconds with the tracker's boxes pre-drawn, you press 1-4 and click the player's chest.  The tracker's
  own guess is used as a starting point, so most frames only need a glance (Enter accepts it).
* ``sheet`` - writes contact sheets (a few frames per image, boxes + pixel grid) for reviewing a labels file
  or a tracker run without a browser.

Typical session::

    python tools/label_players.py serve D:/clip.mp4 eval/identity/clip.json --court court.json \\
        --records run.pkl --start 12 --end 42 --step 0.5

Keys: 1-4 choose the player, click = chest position, X = not visible, Enter = accept the tracker's guess
for every player not yet labelled here, ->/Space next, <- previous.  Labels are saved on every change.

Label points go in full-frame pixels (see badminton_analytics/identity_eval.py for the format and scoring).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from badminton_analytics.identity_eval import SLOT_NAMES, IdentityLabels, load_labels, nearest_detection, save_labels  # noqa: E402

COLORS = [(66, 135, 245), (60, 200, 80), (240, 160, 40), (200, 60, 200)]   # BGR-ish per slot (drawn in RGB by the page)


def load_records(path):
    """records[frame] -> [ (box, court_xy) | None ] * 4 from a scratch run (dict) or a pipeline cache (tuple)."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    if isinstance(d, dict):
        return d["records"]
    return d[0]


def crop_from_corners(corners, shape, pad=0.12, top=0.30):
    c = np.asarray(corners, np.float64)
    x0, y0 = c.min(0)
    x1, y1 = c.max(0)
    w, h = x1 - x0, y1 - y0
    H, W = shape[:2]
    return [int(max(0, x0 - pad * w)), int(max(0, y0 - top * h)), int(min(W, x1 + pad * w)), int(min(H, y1 + 0.08 * h))]


def read_corners(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("corners") or d.get("court_corners")


def torso_point(box):
    """Where the tracker's guess is shown as a chest point."""
    b = np.asarray(box, np.float64)
    return [float(0.5 * (b[0] + b[2])), float(b[1] + 0.40 * (b[3] - b[1]))]


class Session:
    def __init__(self, video, labels_path, records=None, crop=None, start=0.0, end=None, step=0.5, offset=0):
        self.cap = cv2.VideoCapture(video)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {video}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.shape = (int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        end = min(end if end is not None else self.n_frames / self.fps, self.n_frames / self.fps)
        self.times = [round(t, 3) for t in np.arange(start, end, step)]
        self.records, self.offset = records, offset
        self.crop = crop or [0, 0, self.shape[1], self.shape[0]]
        self.path = labels_path
        self.lock = threading.Lock()
        if os.path.exists(labels_path):
            self.labels = load_labels(labels_path)
        else:
            self.labels = IdentityLabels(video=os.path.abspath(video), fps=self.fps)
        self.labels.video, self.labels.fps = os.path.abspath(video), self.fps

    def frame_jpeg(self, t):
        with self.lock:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * self.fps)))
            ok, fr = self.cap.read()
        if not ok:
            return None
        x0, y0, x1, y1 = self.crop
        ok, buf = cv2.imencode(".jpg", fr[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None

    def guess(self, t):
        """Tracker boxes at time t: one box (x1,y1,x2,y2) or None per slot."""
        if self.records is None:
            return [None] * 4
        fi = nearest_detection(self.records, int(round(t * self.fps)) - self.offset, int(round(0.1 * self.fps)))
        out = []
        for s in range(4):
            r = self.records[fi][s] if fi is not None and s < len(self.records[fi]) else None
            out.append(None if r is None else [float(v) for v in r[0]])
        return out

    def info(self):
        return dict(fps=self.fps, times=self.times, players=self.labels.players, crop=self.crop,
                    labels=self.labels.labels)

    def set_label(self, t, name, point):
        with self.lock:
            self.labels.set(t, name, point)
            save_labels(self.labels, self.path)


PAGE = r"""<!doctype html><meta charset=utf-8><title>Player labels</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui}#bar{padding:6px 10px;position:sticky;top:0;background:#222;z-index:2}
canvas{display:block;width:100%;cursor:crosshair}.k{background:#444;padding:1px 6px;border-radius:3px;margin-right:6px;cursor:pointer}.sel{outline:2px solid #fff}</style>
<div id=bar></div><canvas id=c></canvas>
<script>
const COL=['#4287f5','#3cc850','#f0a028','#c83cc8'];let info,idx=0,sel=0,guess=[null,null,null,null],img=new Image(),labels={};
const c=document.getElementById('c'),g=c.getContext('2d'),bar=document.getElementById('bar');
async function boot(){info=await (await fetch('/api/info')).json();info.labels.forEach(l=>labels[l.t.toFixed(3)]=l);
 idx=Math.max(0,info.times.findIndex(t=>!labels[t.toFixed(3)]));load()}
function T(){return info.times[idx]}
function cur(){return labels[T().toFixed(3)]||(labels[T().toFixed(3)]={t:T()})}
async function load(){guess=(await (await fetch('/api/guess?t='+T())).json()).boxes;
 img.onload=draw;img.src='/api/frame?t='+T()+'&r='+Math.random();hud()}
function hud(){const l=cur();bar.innerHTML='t='+T().toFixed(2)+'s ('+(idx+1)+'/'+info.times.length+') &nbsp; '+info.players.map((n,i)=>
 '<span class="k'+(i==sel?' sel':'')+'" style="color:'+COL[i]+'" onclick="sel='+i+';hud()">'+(i+1)+':'+n+(l[n]===null?' (hidden)':l[n]?' ok':' ?')+'</span>').join('')+
 ' &nbsp; click=chest, X=hidden, Enter=accept guess, &larr;/&rarr; move'}
function draw(){c.width=img.width;c.height=img.height;g.drawImage(img,0,0);g.lineWidth=2;const l=cur(),ox=info.crop[0],oy=info.crop[1];
 guess.forEach((b,i)=>{if(!b)return;g.strokeStyle=COL[i];g.setLineDash([5,4]);g.strokeRect(b[0]-ox,b[1]-oy,b[2]-b[0],b[3]-b[1]);g.setLineDash([]);g.fillStyle=COL[i];g.font='13px sans-serif';g.fillText('P'+(i+1)+'?',b[0]-ox+2,b[1]-oy-3)});
 info.players.forEach((n,i)=>{const p=l[n];if(!p)return;g.fillStyle=COL[i];g.beginPath();g.arc(p[0]-ox,p[1]-oy,6,0,7);g.fill();g.strokeStyle='#000';g.stroke();g.font='bold 15px sans-serif';g.fillText(n,p[0]-ox+8,p[1]-oy-6)})}
async function save(name,pt){cur()[name]=pt;await fetch('/api/label',{method:'POST',body:JSON.stringify({t:T(),name:info.players[sel],point:pt})});hud();draw()}
c.onmousedown=e=>{const r=c.getBoundingClientRect(),k=c.width/r.width;save(info.players[sel],[(e.clientX-r.left)*k+info.crop[0],(e.clientY-r.top)*k+info.crop[1]]);
 if(sel<3){sel++;hud()}};
document.onkeydown=async e=>{if('1234'.includes(e.key)){sel=+e.key-1;hud()}
 else if(e.key=='x'||e.key=='X'){await save(info.players[sel],null)}
 else if(e.key=='Enter'){for(let i=0;i<4;i++){const n=info.players[i];if(cur()[n]===undefined&&guess[i]){const b=guess[i];
   const p=[(b[0]+b[2])/2,b[1]+0.4*(b[3]-b[1])];sel=i;await save(n,p)}}sel=0;next()}
 else if(e.key=='ArrowRight'||e.key==' '){e.preventDefault();next()}
 else if(e.key=='ArrowLeft'){idx=Math.max(0,idx-1);sel=0;load()}};
function next(){idx=Math.min(info.times.length-1,idx+1);sel=0;load()}
boot();
</script>"""


class Handler(BaseHTTPRequestHandler):
    session: Session = None

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", code=200):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        s = self.session
        if u.path == "/":
            self._send(PAGE, "text/html; charset=utf-8")
        elif u.path == "/api/info":
            self._send(json.dumps(s.info()))
        elif u.path == "/api/guess":
            self._send(json.dumps(dict(boxes=s.guess(float(q["t"][0])))))
        elif u.path == "/api/frame":
            jpg = s.frame_jpeg(float(q["t"][0]))
            self._send(jpg, "image/jpeg") if jpg else self._send("{}", code=404)
        else:
            self._send("{}", code=404)

    def do_POST(self):
        if self.path != "/api/label":
            return self._send("{}", code=404)
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n))
        self.session.set_label(float(d["t"]), d["name"], d["point"])
        self._send('{"ok":true}')


def draw_tile(frame, crop, boxes, labs, players=SLOT_NAMES, grid=100, scale=1.0, title=""):
    """One reviewable tile: cropped frame, tracker boxes (rectangles, slot names), labelled points (dots)."""
    x0, y0, x1, y1 = crop
    img = frame[y0:y1, x0:x1].copy()
    rgb = [(c[2], c[1], c[0]) for c in COLORS]       # BGR for cv2
    for gx in range(((x0 // grid) + 1) * grid, x1, grid):
        cv2.line(img, (gx - x0, 0), (gx - x0, img.shape[0]), (110, 110, 110), 1)
        cv2.putText(img, str(gx), (gx - x0 + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for s, b in enumerate(boxes):
        if b is None:
            continue
        cv2.rectangle(img, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), rgb[s], 2)
        cv2.putText(img, players[s], (int(b[0] - x0), int(b[1] - y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, rgb[s], 2)
    for s, n in enumerate(players):
        p = (labs or {}).get(n)
        if p:
            cv2.circle(img, (int(p[0] - x0), int(p[1] - y0)), 6, rgb[s], -1)
            cv2.circle(img, (int(p[0] - x0), int(p[1] - y0)), 7, (0, 0, 0), 1)
    cv2.putText(img, title, (4, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def cmd_sheet(a):
    corners = read_corners(a.court) if a.court else None
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    crop = [int(v) for v in a.crop.split(",")] if a.crop else (crop_from_corners(corners, shape) if corners else [0, 0, shape[1], shape[0]])
    recs = load_records(a.records) if a.records else None
    labels = load_labels(a.labels) if a.labels and os.path.exists(a.labels) else None
    times = [round(t, 3) for t in np.arange(a.start, a.end, a.step)]
    s = Session.__new__(Session)
    s.records, s.fps, s.offset = recs, fps, a.offset
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    per = a.per_sheet
    for k in range(0, len(times), per):
        tiles = []
        for t in times[k:k + per]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = cap.read()
            if not ok:
                continue
            tiles.append(draw_tile(fr, crop, s.guess(t), labels.at(t) if labels else None, scale=a.scale, grid=a.grid, title=f"t={t:.2f}"))
        if not tiles:
            continue
        cols = a.cols
        rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
        out = f"{a.out}_{k // per:02d}.jpg"
        cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out, f"t={times[k]:.2f}..{times[min(k + per, len(times)) - 1]:.2f}")


def cmd_serve(a):
    corners = read_corners(a.court) if a.court else None
    cap = cv2.VideoCapture(a.video)
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cap.release()
    crop = [int(v) for v in a.crop.split(",")] if a.crop else (crop_from_corners(corners, shape) if corners else None)
    recs = load_records(a.records) if a.records else None
    Handler.session = Session(a.video, a.labels, recs, crop, a.start, a.end, a.step, a.offset)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"label page: http://127.0.0.1:{a.port}/   ({len(Handler.session.times)} frames, labels -> {a.labels})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("serve", cmd_serve), ("sheet", cmd_sheet)):
        q = sub.add_parser(name)
        q.add_argument("video")
        q.add_argument("labels", help="labels JSON (created if missing for serve)")
        q.add_argument("--court", help="JSON with 'corners' or 'court_corners' (used to crop to the court)")
        q.add_argument("--crop", help="x0,y0,x1,y1 in full-frame pixels")
        q.add_argument("--records", help="tracker records pickle used as pre-labels / overlay")
        q.add_argument("--offset", type=int, default=0, help="video frame index of record 0")
        q.add_argument("--start", type=float, default=0.0)
        q.add_argument("--end", type=float, default=None)
        q.add_argument("--step", type=float, default=0.5)
        if name == "serve":
            q.add_argument("--port", type=int, default=8765)
        else:
            q.add_argument("--out", required=True, help="output prefix, e.g. sheets/clip")
            q.add_argument("--per-sheet", type=int, default=4)
            q.add_argument("--cols", type=int, default=2)
            q.add_argument("--scale", type=float, default=0.75)
            q.add_argument("--grid", type=int, default=100)
        q.set_defaults(fn=fn)
    a = p.parse_args(argv)
    if a.end is None:
        cap = cv2.VideoCapture(a.video)
        a.end = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
    a.fn(a)


if __name__ == "__main__":
    main()
