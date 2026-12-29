"""Apache-2.0 ONNXRuntime person detector (YOLOX) and top-down pose estimator (RTMPose)."""
from __future__ import annotations

import warnings
from functools import lru_cache

import cv2
import numpy as np

_RTMPOSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_RTMPOSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _ort_session(onnx_path: str, device=None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    use_cuda = isinstance(device, str) and device.startswith("cuda")
    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_cuda and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
    if providers[0] == "CPUExecutionProvider":
        opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
    # asked for the GPU but not there (the plain onnxruntime package) or its CUDA libraries did not load
    used = sess.get_providers() if hasattr(sess, "get_providers") else providers
    if use_cuda and "CUDAExecutionProvider" not in used:
        warnings.warn("a GPU was asked for, but this ONNX Runtime cannot use it: people are detected on the CPU, many times "
                      "slower. Install the GPU build: pip uninstall onnxruntime, then pip install onnxruntime-gpu "
                      "(matching your CUDA version)", RuntimeWarning)
    return sess


@lru_cache(maxsize=8)
def _yolox_grid(ih: int, iw: int, n_anchors: int):
    """Precompute center grid and stride vectors matching Megvii YOLOX ONNX output layout."""
    for strides in ((8, 16, 32), (8, 16, 32, 64)):
        grids, exp = [], []
        for s in strides:
            hs, ws = ih // s, iw // s
            xv, yv = np.meshgrid(np.arange(ws, dtype=np.float32), np.arange(hs, dtype=np.float32))
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(grid)
            exp.append(np.full((len(grid), 1), float(s), dtype=np.float32))
        g_cat = np.concatenate(grids, axis=0)
        if len(g_cat) == n_anchors:
            return g_cat, np.concatenate(exp, axis=0)
    raise ValueError(f"Unsupported YOLOX output anchor count {n_anchors} for input {iw}x{ih}")


class RtmposeEstimator:
    """Top-down 17-keypoint COCO pose estimator running RTMPose SimCC ONNX models."""

    def __init__(self, weights: str, device=None, padding: float = 1.25):
        self.sess = _ort_session(weights, device)
        self.in_name = self.sess.get_inputs()[0].name
        in_shape = self.sess.get_inputs()[0].shape
        self.ih = int(in_shape[2]) if isinstance(in_shape[2], int) else 256
        self.iw = int(in_shape[3]) if isinstance(in_shape[3], int) else 192
        self.padding = float(padding)

    def __call__(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """boxes: (N, 4) xyxy in frame pixels -> keypoints (N, 17, 3) (x, y, conf in [0, 1])."""
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        n = len(boxes)
        if n == 0:
            return np.zeros((0, 17, 3), dtype=np.float32)

        blobs = np.empty((n, 3, self.ih, self.iw), dtype=np.float32)
        mats_inv = np.empty((n, 2, 3), dtype=np.float64)
        aspect = self.iw / self.ih
        dst = np.float32([[0.0, 0.0], [float(self.iw), 0.0], [0.0, float(self.ih)]])

        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bw = max(x2 - x1, 4.0) * self.padding
            bh = max(y2 - y1, 4.0) * self.padding
            if bw > bh * aspect:
                bh = bw / aspect
            else:
                bw = bh * aspect
            src = np.float32([
                [cx - 0.5 * bw, cy - 0.5 * bh],
                [cx + 0.5 * bw, cy - 0.5 * bh],
                [cx - 0.5 * bw, cy + 0.5 * bh],
            ])
            M = cv2.getAffineTransform(src, dst)
            mats_inv[i] = cv2.getAffineTransform(dst, src)
            crop = cv2.warpAffine(frame_bgr, M, (self.iw, self.ih), flags=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            blobs[i] = ((rgb - _RTMPOSE_MEAN) / _RTMPOSE_STD).transpose(2, 0, 1)

        sx, sy = self.sess.run(None, {self.in_name: np.ascontiguousarray(blobs)})
        ix, iy = sx.argmax(axis=-1), sy.argmax(axis=-1)
        scores = np.clip(np.minimum(sx.max(axis=-1), sy.max(axis=-1)), 0.0, 1.0).astype(np.float32)
        lx = ix.astype(np.float64) / 2.0
        ly = iy.astype(np.float64) / 2.0

        kpts = np.zeros((n, 17, 3), dtype=np.float32)
        for i in range(n):
            pts = np.stack([lx[i], ly[i], np.ones(17)], axis=1) @ mats_inv[i].T
            kpts[i, :, :2] = pts.astype(np.float32)
            kpts[i, :, 2] = scores[i]
        return kpts


class YoloxDetector:
    """Megvii YOLOX ONNX person detector, optionally paired with RTMPose for top-down keypoints."""

    defer_pose = True
    far_on_miss_only = True
    court_crop = True          # may be given only the part of the frame around the court

    def __init__(self, weights: str, device=None, imgsz: int = 640, conf: float = 0.25, nms_thr: float = 0.45,
                 pose: str | RtmposeEstimator | None = None, local_pose: bool = False):
        self.sess = _ort_session(weights, device)
        self.in_name = self.sess.get_inputs()[0].name
        in_shape = self.sess.get_inputs()[0].shape
        self.ih = int(in_shape[2]) if isinstance(in_shape[2], int) else int(imgsz)
        self.iw = int(in_shape[3]) if isinstance(in_shape[3], int) else int(imgsz)
        self.conf = float(conf)
        self.nms_thr = float(nms_thr)
        self.imgsz = max(self.ih, self.iw)
        if isinstance(pose, str):
            self.pose = RtmposeEstimator(pose, device=device)
        else:
            self.pose = pose
        self.is_pose = self.pose is not None
        self.local_pose = bool(local_pose)

    def _detect_raw(self, frame_bgr: np.ndarray, conf: float):
        h, w = frame_bgr.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.float64)
        scale = min(self.ih / h, self.iw / w)
        rh, rw = max(1, int(h * scale)), max(1, int(w * scale))
        padded = np.full((self.ih, self.iw, 3), 114, dtype=np.uint8)
        padded[:rh, :rw] = cv2.resize(frame_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)[None]

        raw = self.sess.run(None, {self.in_name: blob})[0][0]
        grids, strides = _yolox_grid(self.ih, self.iw, len(raw))
        scores = raw[:, 4] * raw[:, 5]                  # person = class 0
        keep = np.flatnonzero(scores >= conf)
        if len(keep) == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.float64)

        cx = (raw[keep, 0] + grids[keep, 0]) * strides[keep, 0]
        cy = (raw[keep, 1] + grids[keep, 1]) * strides[keep, 0]
        bw = np.exp(raw[keep, 2]) * strides[keep, 0]
        bh = np.exp(raw[keep, 3]) * strides[keep, 0]
        x1 = np.clip((cx - 0.5 * bw) / scale, 0.0, float(w))
        y1 = np.clip((cy - 0.5 * bh) / scale, 0.0, float(h))
        x2 = np.clip((cx + 0.5 * bw) / scale, 0.0, float(w))
        y2 = np.clip((cy + 0.5 * bh) / scale, 0.0, float(h))
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        confs = scores[keep].astype(np.float64)

        xywh = np.column_stack((x1, y1, np.maximum(x2 - x1, 0.0), np.maximum(y2 - y1, 0.0))).tolist()
        idx = cv2.dnn.NMSBoxes(xywh, confs.tolist(), conf, self.nms_thr)
        idx = np.asarray(idx).ravel().astype(int) if len(idx) else np.zeros(0, dtype=int)
        return boxes[idx], confs[idx]

    def __call__(self, frame_bgr: np.ndarray):
        return self._detect_raw(frame_bgr, self.conf)

    def detect_candidates(self, frame_bgr: np.ndarray):
        return self._detect_raw(frame_bgr, min(self.conf, 0.10))

    def detect_local(self, crop: np.ndarray):
        return self._detect_raw(crop, min(self.conf, 0.15))

    def _with_pose(self, frame_bgr: np.ndarray, boxes: np.ndarray, confs: np.ndarray, max_weak: int = 4):
        if self.pose is None or len(boxes) == 0:
            kpts = np.zeros((0, 17, 3), dtype=np.float32) if self.pose is not None else None
            return boxes, confs, kpts
        strong = np.flatnonzero(confs >= self.conf)
        weak = np.flatnonzero(confs < self.conf)
        if len(weak) > max_weak:
            weak = weak[np.argsort(-confs[weak])[:max_weak]]
        chosen = np.concatenate([strong, weak]) if len(weak) else strong
        kpts = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        if len(chosen):
            valid = [int(i) for i in chosen if min(boxes[i, 2] - boxes[i, 0], boxes[i, 3] - boxes[i, 1]) >= 12]
            if valid:
                kpts[valid] = self.pose(frame_bgr, boxes[valid])
        return boxes, confs, kpts

    def detect_pose(self, frame_bgr: np.ndarray):
        boxes, confs = self._detect_raw(frame_bgr, self.conf)
        return self._with_pose(frame_bgr, boxes, confs, max_weak=0)

    def detect_pose_candidates(self, frame_bgr: np.ndarray):
        boxes, confs = self._detect_raw(frame_bgr, min(self.conf, 0.10))
        return self._with_pose(frame_bgr, boxes, confs, max_weak=4)

    def detect_pose_local(self, crop: np.ndarray):
        boxes, confs = self._detect_raw(crop, min(self.conf, 0.15))
        if not self.local_pose or self.pose is None:
            return boxes, confs, (np.zeros((len(boxes), 17, 3), dtype=np.float32) if self.pose is not None else None)
        return self._with_pose(crop, boxes, confs, max_weak=4)

    def detect_far(self, crop: np.ndarray):
        """Far-half court fallback crop when fewer far players are detected."""
        return self._detect_raw(crop, min(self.conf, 0.10))

    def detect_pose_far(self, crop: np.ndarray):
        """Far-half court crop with top-down RTMPose keypoints."""
        boxes, confs = self._detect_raw(crop, min(self.conf, 0.10))
        return self._with_pose(crop, boxes, confs, max_weak=4)
