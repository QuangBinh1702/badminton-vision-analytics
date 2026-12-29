"""Fine-tune the person re-identification network (weights/yolo26n-reid.onnx) on crops harvested from your own
footage, without any identity labels (tools/harvest_reid.py).  Runs on a Colab GPU; also works on the CPU (slowly).

    python reid_finetune.py --data crops/ --init yolo26n-reid.onnx --out reid_ft.onnx --eval eval_crops/

What is learned (see badminton_analytics/reid_harvest.py):
  * crops of one tracklet are the same person  -> pulled together;
  * tracklets on screen together are different -> pushed apart (a batch is built from groups of tracklets that
    all coexist, i.e. the hard case: partners and opponents in the same frame, plus bystanders);
  * everything else is left alone - two tracklets that do not coexist may well be one person.
Loss = supervised contrastive (masked InfoNCE) + `--kd` x (1 - cosine to the original network's embedding of the
same crop), which keeps what the network knew and stops it from memorising the colours of a single evening.
The result is the SAME ONNX graph with new weights, so it drops in anywhere weights/yolo26n-reid.onnx is used
(pass it as --reid to tools/track_clip.py or put it in weights/).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, "..", "badminton_analytics")):    # Colab kit: next to this file; repo: the package
    if os.path.exists(os.path.join(cand, "onnx_torch.py")):
        sys.path.insert(0, cand)
        break
else:
    raise SystemExit("onnx_torch.py not found next to this script or in ../badminton_analytics")
from onnx_torch import OnnxTorch, save_weights  # noqa: E402
from reid_metrics import metrics  # noqa: E402


# --------------------------------------------------------------------------------------------- data
class Tracklets:
    def __init__(self, root, min_crops=4):
        self.items, self.adj = [], []
        for path in sorted(glob.glob(os.path.join(root, "*.meta.json"))):
            doc = json.load(open(path, encoding="utf-8"))
            local = {}
            for t in doc["tracklets"]:
                if len(t["files"]) >= min_crops:
                    local[t["id"]] = len(self.items)
                    self.items.append([os.path.join(root, f) for f in t["files"]])
            self.adj.extend(set() for _ in range(len(self.items) - len(self.adj)))
            for i, j in doc["conflicts"]:
                if i in local and j in local:
                    self.adj[local[i]].add(local[j])
                    self.adj[local[j]].add(local[i])
        self.anchors = [i for i, a in enumerate(self.adj) if a]
        if not self.anchors:
            raise SystemExit(f"no tracklets with a coexisting partner under {root}")

    def clique(self, rng, max_size):
        a = rng.choice(self.anchors)
        group, cand = [a], set(self.adj[a])
        while cand and len(group) < max_size:
            c = rng.choice(sorted(cand))
            group.append(c)
            cand &= self.adj[c]
        return group


class BatchSource(torch.utils.data.Dataset):
    """Item i = one whole batch (seeded by i): uint8 BGR crops (B,256,128,3) and (B,) tracklet labels, (B,) clique ids."""

    def __init__(self, tr, steps, cliques, max_size, k, seed):
        self.tr, self.steps, self.cliques, self.max_size, self.k, self.seed = tr, steps, cliques, max_size, k, seed

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        imgs, tid, cid = [], [], []
        for c in range(self.cliques):
            for t in self.tr.clique(rng, self.max_size):
                files = self.tr.items[t]
                for f in rng.sample(files, min(self.k, len(files))):
                    im = cv2.imread(f)
                    if im is not None:
                        imgs.append(cv2.resize(im, (128, 256)))
                        tid.append(t)
                        cid.append(c)
        return torch.from_numpy(np.stack(imgs)), torch.tensor(tid), torch.tensor(cid)


# ------------------------------------------------------------------------------------------ augment
def augment(x, gen):
    """x uint8 BGR (B,256,128,3) on the device -> float RGB (B,3,256,128) in 0..1, augmented.
    Hue is never touched: the colour of the clothes is the identity."""
    B = x.shape[0]
    x = x.flip(-1).permute(0, 3, 1, 2).float() / 255.0
    out = torch.empty_like(x)
    for i in range(B):
        s = float(torch.empty(1).uniform_(0.72, 1.0, generator=gen))                  # random crop, keeps most of the body
        ar = float(torch.empty(1).uniform_(0.9, 1.1, generator=gen))
        h, w = min(256, int(256 * s * ar ** 0.5)), min(128, int(128 * s / ar ** 0.5))
        y0 = int(torch.randint(0, 256 - h + 1, (1,), generator=gen))
        x0 = int(torch.randint(0, 128 - w + 1, (1,), generator=gen))
        v = x[i:i + 1, :, y0:y0 + h, x0:x0 + w]
        if torch.rand(1, generator=gen) < 0.5:                                         # far players: low resolution
            f = float(torch.empty(1).uniform_(0.35, 0.9, generator=gen))
            v = F.interpolate(v, size=(max(8, int(h * f)), max(4, int(w * f))), mode="bilinear", align_corners=False)
        v = F.interpolate(v, size=(256, 128), mode="bilinear", align_corners=False)
        if torch.rand(1, generator=gen) < 0.5:
            v = v.flip(-1)
        out[i] = v[0]
    b = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3
    c = 1 + ((torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.4)
    m = out.mean((1, 2, 3), keepdim=True)
    out = ((out - m) * c + m + b).clamp(0, 1)
    # random erasing (occluders), small
    for i in range(B):
        if torch.rand(1, generator=gen) < 0.25:
            h, w = int(torch.randint(30, 90, (1,), generator=gen)), int(torch.randint(15, 50, (1,), generator=gen))
            y0, x0 = int(torch.randint(0, 256 - h, (1,), generator=gen)), int(torch.randint(0, 128 - w, (1,), generator=gen))
            out[i, :, y0:y0 + h, x0:x0 + w] = torch.rand(3, 1, 1, generator=gen).to(out.device)
    return out


def supcon(z, tid, cid, tau):
    """Masked InfoNCE: positives = same tracklet, negatives = other tracklets of the same clique."""
    sim = z @ z.t() / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same_t = tid[:, None] == tid[None, :]
    same_c = cid[:, None] == cid[None, :]
    pos = same_t & ~eye
    neg = same_c & ~same_t
    logits = sim.masked_fill(~(pos | neg), -1e9)
    lse_all = torch.logsumexp(logits, 1)
    lse_pos = torch.logsumexp(sim.masked_fill(~pos, -1e9), 1)
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return z.sum() * 0.0
    return (lse_all - lse_pos)[valid].mean()


# -------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_sets(net, eval_dir, device):
    rows = []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.npz"))):
        d = np.load(path, allow_pickle=True)
        crops = torch.from_numpy(d["crops"]).to(device)
        x = (crops.flip(-1).permute(0, 3, 1, 2).float() / 255.0)
        z = torch.cat([F.normalize(net.forward(x[i:i + 64]), dim=1) for i in range(0, len(x), 64)]).cpu().numpy()
        rows.append(metrics(z, d["pid"], d["t"], [str(p) for p in d["players"]]))
    return rows


def fmt_eval(rows):
    if not rows:
        return ""
    keys = ("auc", "top1", "auc_p4", "auc_far")
    return "  eval " + " ".join(f"{k} {np.nanmean([r.get(k, np.nan) for r in rows]):.3f}" for k in keys)


# ------------------------------------------------------------------------------------------- train
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with *.meta.json and the crops (tools/harvest_reid.py)")
    p.add_argument("--init", required=True, help="the original yolo26n-reid.onnx")
    p.add_argument("--out", default="reid_ft.onnx")
    p.add_argument("--eval", help="folder of eval .npz (badminton_data/reid_eval from tools/eval_reid.py)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--kd", type=float, default=0.5, help="weight of the pull towards the original embedding")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--cliques", type=int, default=6, help="groups of coexisting tracklets per batch")
    p.add_argument("--max-size", type=int, default=4, help="tracklets per group")
    p.add_argument("--k", type=int, default=3, help="crops per tracklet per batch")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    a = p.parse_args(argv)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    tr = Tracklets(a.data)
    print(f"{len(tr.items)} tracklets, {sum(len(t) for t in tr.items)} crops, {len(tr.anchors)} with a coexisting partner; device {device}")
    net = OnnxTorch(a.init, device, trainable=True)
    ref = OnnxTorch(a.init, device) if a.kd > 0 else None
    params = list(net.params.values())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    if a.eval:
        print("start" + fmt_eval(eval_sets(net, a.eval, device)))
    src = BatchSource(tr, a.steps, a.cliques, a.max_size, a.k, a.seed)
    dl = torch.utils.data.DataLoader(src, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    t0, acc = time.time(), []
    for step, (x, tid, cid) in enumerate(dl, 1):
        x, tid, cid = x.to(device), tid.to(device), cid.to(device)
        xin = augment(x, gen).to(device)
        z = F.normalize(net.forward(xin), dim=1)
        l_con = supcon(z, tid, cid, a.tau)
        loss = l_con
        if ref is not None:
            with torch.no_grad():
                z0 = F.normalize(ref.forward(xin), dim=1)
            l_kd = (1 - (z * z0).sum(1)).mean()
            loss = loss + a.kd * l_kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        acc.append((float(l_con.detach()), float(l_kd.detach()) if ref is not None else 0.0))
        if step % a.log_every == 0 or step == a.steps:
            m = np.mean(acc, 0)
            print(f"step {step}/{a.steps}  contrastive {m[0]:.3f}  kd {m[1]:.3f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
            acc = []
        if a.eval and (step % a.eval_every == 0 or step == a.steps):
            print(f"step {step}" + fmt_eval(eval_sets(net, a.eval, device)), flush=True)
    save_weights(a.init, a.out, net.params)
    chk = OnnxTorch(a.out, device)
    x = torch.rand(2, 3, 256, 128, device=device)
    with torch.no_grad():
        err = float((F.normalize(chk(x), dim=1) - F.normalize(net.forward(x), dim=1)).abs().max())
    print(f"wrote {a.out} (re-load check, max |diff| {err:.1e})")


if __name__ == "__main__":
    main()
