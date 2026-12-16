import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from training.dataset import SPLITS, difficulties, label_text, pack, save_review, write_json


def sample(root, name, split, color):
    folder = root / name
    folder.mkdir()
    write_json(folder / "source.json", dict(source=name, split=split, name="private.mp4"))
    draft = folder / "0001.json"
    write_json(draft, dict(proposals=[]))
    Image.new("RGB", (64, 64), color).save(draft.with_suffix(".jpg"))
    return draft


def test_export_reviewed_only(tmp_path):
    for split, color in zip(SPLITS, ["red", "green", "blue"]):
        draft = sample(tmp_path, split, split, color)
        save_review(draft, [[.1, .2, .5, .8]])
    sample(tmp_path, "pending", "train", "black")
    save_review(sample(tmp_path, "skip", "train", "white"), [], skip=True)
    pack(tmp_path)
    with zipfile.ZipFile(tmp_path / "badminton.zip") as archive:
        assert len(archive.namelist()) == 7
        assert archive.read("labels/train/train_0001.txt").split() == [
            b"0", b"0.30000000", b"0.50000000", b"0.40000000", b"0.60000000"]
    Image.new("RGB", (64, 64), "yellow").save(draft.with_suffix(".jpg"))
    with pytest.raises(ValueError, match="Changed"):
        pack(tmp_path)


def test_prevent_leakage_and_empty_validation(tmp_path):
    draft = sample(tmp_path, "a", "train", "red")
    save_review(draft, [[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="val"):
        pack(tmp_path)
    other = sample(tmp_path, "b", "val", "green")
    save_review(other, [[0, 0, 1, 1]])
    write_json(other.parent / "source.json", dict(source="a", split="val"))
    with pytest.raises(ValueError, match="shared"):
        pack(tmp_path)


@pytest.mark.parametrize("box", [[0, 0, 2, 1], [0, 0, 0, 1], [0, np.nan, .2, 1]])
def test_invalid_label(box):
    with pytest.raises(ValueError):
        label_text([box])


def test_hard_candidates():
    class Identity:
        def to_court(self, pts):
            return pts

    boxes = np.array([[1, 1, 2, 3], [1, 1, 2, 4], [2, 7, 3, 9]])
    assert set(difficulties(boxes, np.array([.9, .1, .8]), Identity(), 4)) == {"weak", "missing", "overlap"}


@pytest.mark.parametrize("cmd,func", [("live", "analyze_stream"), ("analyze", "analyze_video")])
def test_model_option(cmd, func, monkeypatch):
    from badminton_analytics import cli, pipeline
    received = {}
    monkeypatch.setattr(pipeline, func, lambda *args, **kwargs: received.update(kwargs))
    cli.main([cmd, "video.mp4", "--yolo", "custom.pt"])
    assert received["yolo"] == "custom.pt"


def test_notebook_syntax():
    from pathlib import Path
    notebook = Path(__file__).parents[1] / "training/train_colab.ipynb"
    for cell in json.loads(notebook.read_text(encoding="utf8"))["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and not code.startswith("%"):
            compile(code, str(notebook), "exec")
