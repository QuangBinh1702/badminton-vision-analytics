"""Model weights: where they live, how to fetch them, how to load them.

Weights directory, first that applies: explicit argument, $BADMINTON_WEIGHTS, ./weights if it
exists, else ~/.cache/badminton_analytics/weights.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import warnings
from dataclasses import dataclass
from typing import Callable

from .players import Appearance, detect_people
from .shuttle import load_tracknet, pick_device

WEIGHTS = {
    # name: (url, sha256)
    "yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    # TrackNetV3 official checkpoint (MIT). Official source is a Google Drive zip:
    #   https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view  (ckpts/TrackNet_best.pt)
    # This is a GitHub mirror of the same network weights.
    "TrackNet_best.pt": (
        "https://raw.githubusercontent.com/NeonMaru/Hawkview/HEAD/engine/weights/TrackNet_infer_slim.pt",
        "b80ba162a123b4d1a934d9d59421712c0ca4826f9d29323382106d5992c18382",
    ),
}
# Optional: without it players are told apart by the colours of their clothes only.
OPTIONAL_WEIGHTS = {
    # Ultralytics person re-identification network (AGPL-3.0, like YOLO11), run with OpenCV's DNN.
    "yolo26n-reid.onnx": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-reid.onnx",
        "8529c383197ae4c468eda535d1b165f8b4162cf17bf5fbcff49c7cb6455bc0bb",
    ),
    # Ultralytics YOLO11n-pose (AGPL-3.0): 17 COCO body keypoints for feet/occlusion awareness.
    "yolo11n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
        "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
    ),
    # Megvii YOLOX-s ONNX (Apache-2.0): commercial-safe person detector for ONNXRuntime.
    "yolox_s.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def weights_dir(path=None) -> str:
    if path:
        return os.path.abspath(path)
    if os.environ.get("BADMINTON_WEIGHTS"):
        return os.path.abspath(os.environ["BADMINTON_WEIGHTS"])
    if os.path.isdir("weights"):
        return os.path.abspath("weights")
    return os.path.join(os.path.expanduser("~"), ".cache", "badminton_analytics", "weights")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_tag(path) -> str:
    """Short fingerprint of a file's content ('' if there is none), for the keys of cached results."""
    return _sha256(path)[:16] if path and os.path.isfile(path) else ""


def ensure_weights(path=None, log=print) -> str:
    """Download whatever is missing into the weights directory (checksum verified). -> directory."""
    d = weights_dir(path)
    os.makedirs(d, exist_ok=True)
    for name, (url, sha) in list(WEIGHTS.items()) + list(OPTIONAL_WEIGHTS.items()):
        dst = os.path.join(d, name)
        if os.path.exists(dst):
            continue
        log(f"downloading {name} -> {dst}")
        tmp = dst + ".part"
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError as e:
            if name in OPTIONAL_WEIGHTS:
                log(f"{name} not downloaded ({e}); players are told apart by colours only")
                continue
            raise
        got = _sha256(tmp)
        if got != sha:
            os.remove(tmp)
            if name in OPTIONAL_WEIGHTS:
                log(f"{name}: checksum mismatch, skipped")
                continue
            raise RuntimeError(f"{name}: checksum mismatch (got {got}); download it manually into {d}")
        os.replace(tmp, dst)
    return d


class YoloDetector:
    """Default person detector (Ultralytics YOLO11n / YOLO11n-pose, COCO class 0). Any callable
    frame_bgr -> (boxes xyxy (N, 4), confidences (N,)) can be used in its place.
    It is given the whole frame. Custom detectors may also expose detect_local(crop) with the same
    return format, in crop coordinates, to opt into missing-player searches, and set court_crop = True
    to be given only the part of the frame around the court (again answering in crop coordinates)."""

    court_crop = True

    def __init__(self, weights: str, device=None, imgsz: int = 960, conf: float = 0.25, use_pose: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device, self.imgsz, self.conf = device, imgsz, conf
        self.is_pose = use_pose and (getattr(self.model, "task", None) == "pose")

    def __call__(self, frame_bgr):
        return detect_people(self.model, frame_bgr, conf=self.conf, imgsz=self.imgsz, device=self.device)

    def detect_candidates(self, frame_bgr):
        """Include weak proposals from the same forward pass for recovery only."""
        return detect_people(self.model, frame_bgr, conf=min(self.conf, 0.10), imgsz=self.imgsz, device=self.device)

    def detect_local(self, crop):
        """Second look at a missing player. SlotTracker verifies each proposal by appearance."""
        return detect_people(self.model, crop, conf=min(self.conf, 0.15), imgsz=min(self.imgsz, 384), device=self.device)

    def detect_pose(self, frame_bgr):
        """Run YOLO returning (boxes, confs, keypoints (N, 17, 3) or None)."""
        return detect_people(self.model, frame_bgr, conf=self.conf, imgsz=self.imgsz,
                             device=self.device, return_keypoints=True)

    def detect_pose_candidates(self, frame_bgr):
        """Weak + strong proposals from the same forward pass with keypoints."""
        return detect_people(self.model, frame_bgr, conf=min(self.conf, 0.10), imgsz=self.imgsz,
                             device=self.device, return_keypoints=True)

    def detect_pose_local(self, crop):
        """Local missing-player crop with keypoints."""
        return detect_people(self.model, crop, conf=min(self.conf, 0.15), imgsz=min(self.imgsz, 384),
                             device=self.device, return_keypoints=True)

    def detect_pose_far(self, crop):
        """Dedicated far-half court crop so small pose targets keep full stride resolution."""
        return detect_people(self.model, crop, conf=min(self.conf, 0.10), imgsz=min(self.imgsz, 480),
                             device=self.device, return_keypoints=True)


@dataclass
class Models:
    detector: Callable
    tracknet: object
    device: str
    appearance: Callable | None = None     # person look vectors for the tracker (see players.Appearance)

    def warmup(self, frame_size):
        """Run both models once on a blank frame so the first real frames are not slow."""
        import numpy as np
        import torch
        self.detector(np.zeros((frame_size[1], frame_size[0], 3), np.uint8))
        with torch.no_grad():
            self.tracknet(torch.zeros(1, 27, 288, 512, device=self.device))


_tracknets = {}


def _have_onnxruntime() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, OSError):          # not installed, or its libraries do not load here
        return False
    return True


def _pose_off(pose) -> bool:
    return pose is not None and str(pose).strip().lower() in ("none", "off", "false", "")


def _detector_files(weights_dir_path: str, yolo=None, pose=None):
    """-> (person detector file, pose file or None): what _default_detector loads for these arguments."""
    if _pose_off(pose):
        pose_path = None
    elif pose is not None:
        pose_path = pose
    else:
        rtm = os.path.join(weights_dir_path, "rtmpose_s.onnx")
        pose_path = rtm if os.path.exists(rtm) else None

    if yolo is not None:
        det_path = yolo
    else:
        candidates = ("yolox_s.onnx", "yolo11n-pose.pt", "yolo11n.pt")
        if not _have_onnxruntime():
            candidates = candidates[1:]
        det_path = next((os.path.join(weights_dir_path, n) for n in candidates
                         if os.path.exists(os.path.join(weights_dir_path, n))),
                        os.path.join(weights_dir_path, "yolo11n.pt"))
    return det_path, (pose_path if str(det_path).lower().endswith(".onnx") else None)


def _default_detector(weights_dir_path: str, yolo=None, pose=None, *, device=None, imgsz: int = 960):
    """Build ONNXRuntime YOLOX (+ optional RTMPose) or fallback Ultralytics YOLO detector."""
    det_path, pose_path = _detector_files(weights_dir_path, yolo, pose)
    if str(det_path).lower().endswith(".onnx"):
        if not _have_onnxruntime():
            raise ImportError(f"{det_path} needs ONNX Runtime: pip install onnxruntime (NVIDIA GPU: onnxruntime-gpu instead)")
        from .yolox_pose import YoloxDetector
        return YoloxDetector(det_path, device=device, pose=pose_path)
    if yolo is None and os.path.exists(os.path.join(weights_dir_path, "yolox_s.onnx")):
        warnings.warn(f"onnxruntime is not installed: players are detected with {os.path.basename(det_path)} instead of "
                      "yolox_s.onnx (pip install onnxruntime, or onnxruntime-gpu for an NVIDIA GPU)", RuntimeWarning)
    if pose is not None and not _pose_off(pose):
        warnings.warn(f"pose network {pose} is not used: it works with an .onnx person detector only, not with "
                      f"{os.path.basename(det_path)}", RuntimeWarning)
    return YoloDetector(det_path, device=device, imgsz=imgsz, use_pose=not _pose_off(pose))


def models_key(weights=None, *, yolo=None, tracknet=None, detector=None, pose=None, reid=None) -> tuple:
    """Which networks load_models would use for these arguments, by content: ((role, sha256 or None), ...).
    Results made with other files (retrained, added to or replaced in the weights directory) are out of date.
    Your own `detector` cannot be looked into: only that there is one."""
    d = weights_dir(weights)
    files = dict(tracknet=tracknet or os.path.join(d, "TrackNet_best.pt"), reid=reid or os.path.join(d, "yolo26n-reid.onnx"))
    if detector is None:
        files["detector"], files["pose"] = _detector_files(d, yolo, pose)
        files["yolo_pose"] = "off" if _pose_off(pose) else None
    else:
        files["detector"] = "custom"
    return tuple((k, _sha256(f) if f and os.path.isfile(f) else f if f in ("off", "custom") else None)
                 for k, f in sorted(files.items()))


def load_models(weights=None, device=None, *, yolo=None, tracknet=None, detector=None, imgsz=960,
                download=True, pose=None, reid=None) -> Models:
    """weights: directory holding model weights (see module docstring).
    yolo / pose / tracknet / reid: explicit file paths (reid: person re-identification network, e.g. one
    fine-tuned with training/reid_finetune.py). detector: your own person detector instead of default.
    TrackNet is loaded once per (file, device) and shared; each call gets its own detector instance,
    so every stream can run in its own thread."""
    device = pick_device(device)
    d = weights_dir(weights)
    if download and (tracknet is None or (yolo is None and detector is None)):
        ensure_weights(d)
    tracknet = tracknet or os.path.join(d, "TrackNet_best.pt")
    key = (os.path.abspath(tracknet), device)
    if key not in _tracknets:
        _tracknets[key] = load_tracknet(tracknet, device)
    if detector is None:
        detector = _default_detector(d, yolo=yolo, pose=pose, device=device, imgsz=imgsz)
    # one per call, like the detector: an OpenCV network is not shared between threads
    return Models(detector=detector, tracknet=_tracknets[key], device=device,
                  appearance=Appearance(reid or os.path.join(d, "yolo26n-reid.onnx"), device))
