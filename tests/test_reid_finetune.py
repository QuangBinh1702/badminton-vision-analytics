import json
import os
import sys

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")

REID = os.path.join(os.path.dirname(__file__), "..", "weights", "yolo26n-reid.onnx")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))


def _fake_crops(root, n_tracklets=4, per=6):
    rng = np.random.default_rng(0)
    tl = []
    for t in range(n_tracklets):
        base = rng.integers(0, 255, 3)
        files = []
        for k in range(per):
            im = np.clip(base + rng.normal(0, 12, (256, 128, 3)), 0, 255).astype(np.uint8)
            f = f"v/t{t:05d}_{k:02d}.jpg"
            os.makedirs(os.path.join(root, "v"), exist_ok=True)
            cv2.imwrite(os.path.join(root, f), im)
            files.append(f)
        tl.append(dict(id=t, frames=[0, 10], files=files, h=[200] * per))
    conflicts = [[i, j] for i in range(n_tracklets) for j in range(i + 1, n_tracklets)]
    json.dump(dict(video="v", fps=60, stride=6, tracklets=tl, conflicts=conflicts), open(os.path.join(root, "v.meta.json"), "w"))


def test_supcon_pulls_same_tracklet_and_ignores_other_cliques():
    import reid_finetune as rf
    z = torch.nn.functional.normalize(torch.tensor([[1., 0.], [1., .1], [0., 1.], [.1, 1.], [1., 0.]]), dim=1)
    tid = torch.tensor([0, 0, 1, 1, 2])
    cid = torch.tensor([0, 0, 0, 0, 1])                    # the last one is alone in its clique: no negatives, no loss
    good = rf.supcon(z, tid, cid, 0.1)
    bad = rf.supcon(z[[0, 2, 1, 3, 4]], tid, cid, 0.1)     # tracklet members interleaved with the other tracklet
    assert float(good) < float(bad)
    assert float(rf.supcon(z[4:], tid[4:], cid[4:], 0.1)) == 0.0


def test_clique_members_all_coexist(tmp_path):
    import random
    import reid_finetune as rf
    _fake_crops(str(tmp_path))
    tr = rf.Tracklets(str(tmp_path))
    g = tr.clique(random.Random(1), 3)
    assert len(g) == len(set(g)) == 3
    assert all(b in tr.adj[a] for a in g for b in g if a != b)


@pytest.mark.skipif(not os.path.exists(REID), reason="weights/yolo26n-reid.onnx not downloaded")
def test_two_training_steps_change_weights_and_reload_as_the_same_graph(tmp_path):
    import reid_finetune as rf
    from badminton_analytics.onnx_torch import OnnxTorch
    _fake_crops(str(tmp_path))
    out = str(tmp_path / "ft.onnx")
    rf.main(["--data", str(tmp_path), "--init", REID, "--out", out, "--steps", "2", "--cliques", "1", "--max-size", "3",
             "--k", "2", "--workers", "0", "--device", "cpu", "--log-every", "1", "--lr", "1e-3"])
    a, b = onnx.load(REID), onnx.load(out)
    assert [n.op_type for n in a.graph.node] == [n.op_type for n in b.graph.node]
    from onnx import numpy_helper
    diff = [float(np.abs(numpy_helper.to_array(x) - numpy_helper.to_array(y)).max())
            for x, y in zip(a.graph.initializer, b.graph.initializer) if x.data_type == 1]
    assert max(diff) > 0                                    # something was learned
    x = torch.rand(2, 3, 256, 128)
    assert OnnxTorch(out, "cpu")(x).shape == (2, 512)
