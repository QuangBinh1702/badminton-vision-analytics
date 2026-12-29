"""Metrics of how well an embedding separates hand-labelled players (shared by tools/eval_reid.py and
training/reid_finetune.py, which must run with nothing but numpy)."""
from __future__ import annotations

import numpy as np


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1.0
    for v in np.unique(s):                    # average the ranks of ties
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(x, pid, t, players, min_dt=1.0):
    sim = x @ x.T
    n = len(x)
    iu = np.triu_indices(n, 1)
    same = pid[iu[0]] == pid[iu[1]]
    far = (np.abs(t[iu[0]] - t[iu[1]]) >= min_dt)
    pos_m, neg_m = same & far, ~same
    out = dict(auc=auc(sim[iu][pos_m], sim[iu][neg_m]), same=float(sim[iu][pos_m].mean()), dif=float(sim[iu][neg_m].mean()))
    if "P4" in players:
        p4 = players.index("P4")
        inv = (pid[iu[0]] == p4) | (pid[iu[1]] == p4)
        out["auc_p4"] = auc(sim[iu][pos_m & inv], sim[iu][neg_m & inv])
    if "P3" in players and "P4" in players:
        a, b = players.index("P3"), players.index("P4")
        pair = np.isin(pid[iu[0]], (a, b)) & np.isin(pid[iu[1]], (a, b))
        out["auc_far"] = auc(sim[iu][pos_m & pair], sim[iu][neg_m & pair])
    hits = []
    for i in range(n):
        ok = np.abs(t - t[i]) >= min_dt
        ok[i] = False
        if ok.any() and (pid[ok] == pid[i]).any():
            j = np.flatnonzero(ok)[np.argmax(sim[i, ok])]
            hits.append(pid[j] == pid[i])
    out["top1"] = float(np.mean(hits)) if hits else float("nan")
    return out
