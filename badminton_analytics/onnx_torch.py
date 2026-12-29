"""Runs a small ONNX graph with PyTorch, so it can use the GPU (OpenCV's own ONNX runner here is
CPU only and onnxruntime is not a dependency). Covers the operators of the person
re-identification network (weights/yolo26n-reid.onnx); OnnxTorch() raises on anything else, and the
caller then falls back to OpenCV."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _attrs(node):
    from onnx import helper
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class OnnxTorch:
    OPS = {"Conv", "Mul", "Sigmoid", "Add", "Concat", "Split", "Unsqueeze", "Gather", "Reshape", "Transpose",
           "MatMul", "Shape", "Softmax", "GlobalAveragePool", "GlobalMaxPool", "Flatten", "Gemm",
           "BatchNormalization", "ReduceL2", "Clip", "Expand", "Div", "Constant", "Identity"}

    def __init__(self, path, device, trainable=False):
        """trainable=True: the float weights (more than one element) become torch Parameters, see
        .params, and .forward(x) is differentiable (batch-norm stays in inference mode)."""
        import onnx
        from onnx import numpy_helper
        m = onnx.load(path)
        g = m.graph
        bad = {n.op_type for n in g.node} - self.OPS
        if bad:
            raise ValueError(f"unsupported ONNX operators: {sorted(bad)}")
        self.device = torch.device(device)
        self.consts, self.scalars = {}, {}
        for t in g.initializer:
            a = torch.from_numpy(numpy_helper.to_array(t).copy())
            if a.numel() == 1:
                self.scalars[t.name] = a.item()                 # read without a GPU sync
            self.consts[t.name] = a.to(self.device) if a.is_floating_point() else a     # integers: shapes, on the CPU
        self.params = {}
        if trainable:
            for k, v in self.consts.items():
                if v.is_floating_point() and v.numel() > 1:
                    self.consts[k] = self.params[k] = torch.nn.Parameter(v.clone())
        self.nodes = [(n.op_type, list(n.input), list(n.output), _attrs(n)) for n in g.node]
        self.input = g.input[0].name
        self.outputs = [o.name for o in g.output]

    def _scalar(self, name, t):
        return self.scalars[name] if name in self.scalars else float(t)

    @staticmethod
    def _ints(t):
        return [int(v) for v in (t.tolist() if torch.is_tensor(t) else t)]

    def __call__(self, x):
        with torch.inference_mode():
            return self.forward(x)

    def forward(self, x):
        env = dict(self.consts)
        env[self.input] = x
        for op, ins, outs, at in self.nodes:
            a = [env[i] if i else None for i in ins]
            if op == "Conv":
                k = len(a[1].shape) - 2
                p = at.get("pads", [0] * 2 * k)
                if p[:k] != p[k:]:
                    raise ValueError("asymmetric Conv padding")
                r = F.conv2d(a[0], a[1], a[2] if len(a) > 2 else None, at.get("strides", [1] * k), p[:k],
                             at.get("dilations", [1] * k), at.get("group", 1))
            elif op == "Mul":
                r = a[0] * a[1]
            elif op == "Add":
                r = a[0] + a[1]
            elif op == "Div":
                r = a[0] / a[1] if a[0].is_floating_point() or a[1].is_floating_point() else torch.div(a[0], a[1], rounding_mode="trunc")
            elif op == "Sigmoid":
                r = torch.sigmoid(a[0])
            elif op == "Concat":
                dev = {t.device for t in a}
                r = torch.cat([t.to(self.device) for t in a] if len(dev) > 1 else a, at["axis"])
            elif op == "Split":
                ax = at.get("axis", 0)
                if len(a) > 1 and a[1] is not None:
                    sizes = self._ints(a[1])
                else:
                    n, d = len(outs), a[0].shape[ax]
                    sizes = [-(-d // n)] * (n - 1) + [d - -(-d // n) * (n - 1)]
                r = torch.split(a[0], sizes, ax)
            elif op == "Unsqueeze":
                r = a[0]
                for ax in sorted(self._ints(a[1]) if len(a) > 1 else at["axes"]):
                    r = r.unsqueeze(ax if ax >= 0 else ax + r.dim() + 1)
            elif op == "Gather":
                ax = at.get("axis", 0) % a[0].dim()
                idx = a[1].to(a[0].device)
                idx = torch.where(idx < 0, idx + a[0].shape[ax], idx)
                r = torch.index_select(a[0], ax, idx.reshape(-1)).reshape(
                    list(a[0].shape[:ax]) + list(idx.shape) + list(a[0].shape[ax + 1:]))
            elif op == "Reshape":
                shape = self._ints(a[1])
                if not at.get("allowzero", 0):
                    shape = [a[0].shape[i] if s == 0 else s for i, s in enumerate(shape)]
                r = a[0].reshape(shape)
            elif op == "Transpose":
                r = a[0].permute(at.get("perm", list(range(a[0].dim()))[::-1]))
            elif op == "MatMul":
                r = torch.matmul(a[0], a[1])
            elif op == "Shape":
                s = list(a[0].shape)[at.get("start", 0):at.get("end", None)]
                r = torch.tensor(s, dtype=torch.int64)
            elif op == "Softmax":
                r = torch.softmax(a[0], at.get("axis", -1))
            elif op == "GlobalAveragePool":
                r = a[0].mean((2, 3), keepdim=True)
            elif op == "GlobalMaxPool":
                r = a[0].amax((2, 3), keepdim=True)
            elif op == "Flatten":
                r = a[0].flatten(at.get("axis", 1)) if at.get("axis", 1) else a[0].reshape(1, -1)
                if at.get("axis", 1) > 1:
                    r = a[0].reshape(int(torch.tensor(a[0].shape[:at["axis"]]).prod()), -1)
            elif op == "Gemm":
                A = a[0].t() if at.get("transA", 0) else a[0]
                B = a[1].t() if at.get("transB", 0) else a[1]
                r = at.get("alpha", 1.0) * (A @ B)
                if len(a) > 2 and a[2] is not None:
                    r = r + at.get("beta", 1.0) * a[2]
            elif op == "BatchNormalization":
                r = F.batch_norm(a[0], a[3].detach(), a[4].detach(), a[1], a[2], False, 0.0, at.get("epsilon", 1e-5))
            elif op == "ReduceL2":
                axes = self._ints(a[1]) if len(a) > 1 and a[1] is not None else at.get("axes")
                r = torch.linalg.vector_norm(a[0], 2, dim=axes, keepdim=bool(at.get("keepdims", 1)))
            elif op == "Clip":
                lo, hi = (self._scalar(ins[i], a[i]) if len(a) > i and a[i] is not None else None for i in (1, 2))
                r = torch.clamp(a[0], lo, hi)
            elif op == "Expand":
                shape = self._ints(a[1])
                r = a[0] * torch.ones(shape, dtype=a[0].dtype, device=a[0].device)
            elif op == "Constant":
                from onnx import numpy_helper
                v = torch.from_numpy(numpy_helper.to_array(at["value"]).copy())
                r = v.to(self.device) if v.is_floating_point() else v
            elif op == "Identity":
                r = a[0]
            if isinstance(r, (tuple, list)):
                env.update(zip(outs, r))
            else:
                env[outs[0]] = r
        return env[self.outputs[0]]


def save_weights(src_path, dst_path, params):
    """Copy the ONNX graph `src_path` to `dst_path` with the initializers named in `params`
    ({name: torch tensor / array}) replaced - same graph, so every consumer of the original loads it."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    m = onnx.load(src_path)
    done = set()
    for t in m.graph.initializer:
        if t.name in params:
            v = params[t.name]
            v = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
            t.CopyFrom(numpy_helper.from_array(v.astype(numpy_helper.to_array(t).dtype), t.name))
            done.add(t.name)
    if done != set(params):
        raise KeyError(f"not in the graph: {sorted(set(params) - done)[:5]}")
    onnx.save(m, dst_path)
