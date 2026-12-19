import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from training.dataset import SPLITS, difficulties, label_text, pack, pack_coco, save_review, write_json
from training.pose_dataset import pack_coco_pose, pack_pose, pose_draft_path, pose_label_text, save_pose_review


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
    cli.main([cmd, "video.mp4", "--yolo", "custom.onnx", "--pose", "rtmpose.onnx"])
    assert received["yolo"] == "custom.onnx"
    assert received["pose"] == "rtmpose.onnx"


def test_notebook_syntax():
    from pathlib import Path
    nbs = (
        "training/train_colab.ipynb",
        "training/train_pose_colab.ipynb",
        "training/train_yolox_colab.ipynb",
        "training/train_rtmpose_colab.ipynb",
    )
    for nb_name in nbs:
        notebook = Path(__file__).parents[1] / nb_name
        for cell in json.loads(notebook.read_text(encoding="utf8"))["cells"]:
            code = "".join(cell["source"])
            if cell["cell_type"] == "code" and not code.startswith("%"):
                compile(code, str(notebook), "exec")


def test_pose_label_and_pack(tmp_path):
    for split, color in zip(SPLITS, ["red", "green", "blue"]):
        draft = sample(tmp_path, split, split, color)
        jpg = draft.with_suffix(".jpg")
        p_draft = pose_draft_path(jpg)
        kpts = [[0.2 + 0.01 * k, 0.3 + 0.01 * k, 2 if k < 15 else 1] for k in range(16)] + [[0.0, 0.0, 0]]
        items = [{"box": [0.1, 0.2, 0.5, 0.8], "keypoints": kpts}]
        write_json(p_draft, {"seconds": 1.0, "flags": [], "items": items})
        save_pose_review(p_draft, items)
    # Detection pack ignores pose_*.json / pose_*.review completely
    counts_det = None
    with pytest.raises(ValueError, match="missing split"):
        counts_det = pack(tmp_path)
    assert counts_det is None

    counts_pose = pack_pose(tmp_path)
    assert dict(counts_pose) == {"train": 1, "val": 1, "test": 1}
    with zipfile.ZipFile(tmp_path / "badminton_pose.zip") as archive:
        yaml_txt = archive.read("data.yaml").decode("utf-8")
        assert "kpt_shape:" in yaml_txt and "flip_idx:" in yaml_txt
        lbl = archive.read("labels/train/train_0001.txt").decode("utf-8").split()
        assert len(lbl) == 5 + 17 * 3
        assert lbl[-3:] == ["0.00000000", "0.00000000", "0"]

    with pytest.raises(ValueError, match="visibility"):
        pose_label_text([{"box": [0.1, 0.2, 0.5, 0.8], "keypoints": [[0.2, 0.3, 9]] * 17}])


def test_pack_coco_detection_and_pose(tmp_path):
    det_root = tmp_path / "det"
    pose_root = tmp_path / "pose"
    det_root.mkdir()
    pose_root.mkdir()
    for split, color in zip(SPLITS, ["red", "green", "blue"]):
        d1 = sample(det_root, split, split, color)
        save_review(d1, [[0.1, 0.2, 0.6, 0.7]])

        d2 = sample(pose_root, split, split, color)
        p_draft = pose_draft_path(d2.with_suffix(".jpg"))
        kpts = [[0.2 + 0.01 * k, 0.3 + 0.01 * k, 2 if k < 15 else 1] for k in range(16)] + [[0.0, 0.0, 0]]
        items = [{"box": [0.1, 0.2, 0.6, 0.7], "keypoints": kpts}]
        write_json(p_draft, {"seconds": 1.0, "flags": [], "items": items})
        save_pose_review(p_draft, items)

    assert dict(pack_coco(det_root)) == {"train": 1, "val": 1, "test": 1}
    with zipfile.ZipFile(det_root / "badminton_coco.zip") as archive:
        tr = json.loads(archive.read("annotations/instances_train2017.json").decode("utf-8"))
        assert tr["categories"][0]["id"] == 1
        assert tr["annotations"][0]["bbox"] == pytest.approx([6.4, 12.8, 32.0, 32.0])

    assert dict(pack_coco_pose(pose_root)) == {"train": 1, "val": 1, "test": 1}
    with zipfile.ZipFile(pose_root / "badminton_pose_coco.zip") as archive:
        tr = json.loads(archive.read("annotations/person_keypoints_train2017.json").decode("utf-8"))
        ann = tr["annotations"][0]
        assert ann["num_keypoints"] == 16 and len(ann["keypoints"]) == 51
        assert ann["keypoints"][-3:] == [0.0, 0.0, 0]

