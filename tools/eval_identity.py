"""Score player-tracker runs against hand labels (see tools/label_players.py).

usage: python tools/eval_identity.py LABELS.json RUN.pkl [RUN2.pkl ...] [--offset FRAMES] [--tol 0.5] [-v]

RUN.pkl is a pipeline cache (<out>_cache.pkl) or a dict with "records".  --offset is the video frame of
record 0 (0 for a pipeline run over the whole video).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from badminton_analytics.identity_eval import format_scores, load_labels, score_identity  # noqa: E402
from tools.label_players import load_records  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels")
    p.add_argument("runs", nargs="+")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--tol", type=float, default=0.5, help="box widths between box centre and labelled point")
    p.add_argument("-v", "--verbose", action="store_true", help="list every wrong / missing label")
    a = p.parse_args(argv)
    lab = load_labels(a.labels)
    for run in a.runs:
        res = score_identity(load_records(run), a.fps or lab.fps, lab, tol_w=a.tol, frame_offset=a.offset)
        print(format_scores(os.path.basename(run)[:14], res, lab.players))
        if a.verbose:
            for t, n, kind in res["errors"]:
                print(f"   {t:7.2f}s {n} {kind}")


if __name__ == "__main__":
    main()
