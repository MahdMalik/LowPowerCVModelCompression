#!/usr/bin/env python3
"""
Exact PyTorch twin of a float .tflite model, and the way back.

    net = load_tflite_as_torch("models/tflite/benchmark_model_96x96.tflite")
    ... train net ...
    write_weights_to_tflite("models/tflite/benchmark_model_96x96.tflite", net,
                            "models/tflite/benchmark_model_96x96_ft.tflite")

Why not onnx2torch / onnx2tf
    The TFLite graph is simple (CONV_2D, DEPTHWISE_CONV_2D, ADD, MEAN,
    FULLY_CONNECTED, fused ReLU/ReLU6). Building the PyTorch module straight
    from it gives real trainable nn.Conv2d / nn.Linear parameters, and going
    back only means writing the trained weights into a copy of the original
    .tflite. The graph (ops, options, wiring, shapes) is then identical by
    construction, so the strict check in check_equivalence.py passes and
    there is no converter in the loop that could change anything.

Layout
    The module takes NHWC float input in [0, 1] (exactly like the .tflite),
    works in NCHW internally, and returns [N, 42]. TF "SAME" padding (which
    puts the extra pixel at the bottom/right) is reproduced with an explicit
    F.pad per layer, computed from the actual input size, so the module works
    at any resolution.

Only float32 models are supported (fine-tune before quantizing).
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full_pipeline" / "quantization"))
from quantize_model import Graph, fold_weight_dequantize  # noqa: E402

ACT_NONE, ACT_RELU, ACT_RELU6 = 0, 1, 3
SAME, VALID = 0, 1

SUPPORTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD",
             "MEAN", "RELU", "RELU6", "RESHAPE"}

NHWC_TO_NCHW = {0: 0, 1: 2, 2: 3, 3: 1}


# ---------------------------------------------------------------------
# Reading the graph (no torch needed)
# ---------------------------------------------------------------------

def read_plan(tflite_bytes):
    """
    Turn the .tflite into a list of steps plus the float weights.

    Returns (graph, steps, input_tensor, output_tensor). Each step is a dict
    with "op", "inputs", "output" (tensor indices) and op details; weighted
    steps also carry "weight" / "bias" numpy arrays (TFLite layout) and the
    tensor indices they came from ("w_tensor", "b_tensor").
    """
    g = Graph(tflite_bytes)
    if fold_weight_dequantize(g):
        g = Graph(g.pack())

    T = g.schema.TensorType
    if g.tensor(g.sg.inputs[0]).type != T.FLOAT32:
        raise ValueError("Only float32 models are supported.")

    if len(g.sg.inputs) != 1 or len(g.sg.outputs) != 1:
        raise ValueError("Expected one input and one output.")

    steps = []

    for op in g.sg.operators:
        name = g.op_name(op)
        if name not in SUPPORTED:
            raise ValueError(f"Unsupported op {name} for the PyTorch twin.")

        ins = [int(t) for t in op.inputs]
        out = int(op.outputs[0])
        opts = op.builtinOptions
        step = {"op": name, "output": out}

        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            step.update(
                inputs=[ins[0]],
                w_tensor=ins[1],
                b_tensor=ins[2] if len(ins) > 2 and ins[2] >= 0 else None,
                weight=g.read_float(ins[1]),
                stride=(opts.strideH, opts.strideW),
                dilation=(opts.dilationHFactor or 1, opts.dilationWFactor or 1),
                padding=opts.padding,
                act=opts.fusedActivationFunction,
            )
            if name == "DEPTHWISE_CONV_2D":
                step["multiplier"] = opts.depthMultiplier or 1
        elif name == "FULLY_CONNECTED":
            step.update(
                inputs=[ins[0]],
                w_tensor=ins[1],
                b_tensor=ins[2] if len(ins) > 2 and ins[2] >= 0 else None,
                weight=g.read_float(ins[1]),
                act=opts.fusedActivationFunction if opts else ACT_NONE,
            )
        elif name == "ADD":
            if any(g.is_const(t) for t in ins):
                raise ValueError("ADD with a constant input is not supported.")
            step.update(inputs=ins[:2],
                        act=opts.fusedActivationFunction if opts else 0)
        elif name == "MEAN":
            axes = _read_int(g, ins[1])
            step.update(inputs=[ins[0]], axes=[int(a) for a in axes],
                        keep_dims=bool(opts.keepDims) if opts else False)
        elif name in ("RELU", "RELU6"):
            step.update(inputs=[ins[0]])
        elif name == "RESHAPE":
            step.update(inputs=[ins[0]],
                        shape=[int(d) for d in g.tensor(out).shape])

        if step.get("b_tensor") is not None:
            step["bias"] = g.read_float(step["b_tensor"])

        steps.append(step)

    if [s["op"] for s in steps].count("RESHAPE") and any(
            s["op"] == "RESHAPE" and len(s["shape"]) == 4 for s in steps):
        raise ValueError("4-D RESHAPE is not supported.")

    return g, steps, int(g.sg.inputs[0]), int(g.sg.outputs[0])


def _read_int(g, t):
    tensor = g.tensor(t)
    raw = np.asarray(g.model.buffers[tensor.buffer].data, np.uint8).tobytes()
    T = g.schema.TensorType
    dtype = {T.INT32: np.int32, T.INT64: np.int64}[tensor.type]
    return np.frombuffer(raw, dtype)


def same_padding(size, kernel, stride, dilation):
    """TF SAME: (before, after) padding for one spatial dimension."""
    out = math.ceil(size / stride)
    total = max((out - 1) * stride + (kernel - 1) * dilation + 1 - size, 0)
    return total // 2, total - total // 2


# ---------------------------------------------------------------------
# The PyTorch module
# ---------------------------------------------------------------------

def _torch_module_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def activate(x, act):
        if act == ACT_RELU:
            return F.relu(x)
        if act == ACT_RELU6:
            return F.relu6(x)
        if act != ACT_NONE:
            raise ValueError(f"Unsupported fused activation {act}.")
        return x

    class TFLiteNet(nn.Module):
        """NHWC [N, H, W, 3] in [0, 1] -> [N, outputs]."""

        def __init__(self, steps, input_tensor, output_tensor):
            super().__init__()
            self.input_tensor = input_tensor
            self.output_tensor = output_tensor
            self.plan = []
            self.layers = nn.ModuleList()

            for s in steps:
                entry = {k: s[k] for k in ("op", "inputs", "output")}

                if s["op"] == "CONV_2D":
                    w = s["weight"]                       # [O, KH, KW, I]
                    o, kh, kw, i = w.shape
                    conv = nn.Conv2d(i, o, (kh, kw), stride=s["stride"],
                                     dilation=s["dilation"], padding=0,
                                     bias=s["b_tensor"] is not None)
                    conv.weight.data = torch.from_numpy(
                        np.ascontiguousarray(w.transpose(0, 3, 1, 2)))
                    if conv.bias is not None:
                        conv.bias.data = torch.from_numpy(s["bias"].copy())
                    entry.update(layer=len(self.layers), act=s["act"],
                                 padding=s["padding"], kernel=(kh, kw),
                                 stride=s["stride"], dilation=s["dilation"])
                    self.layers.append(conv)

                elif s["op"] == "DEPTHWISE_CONV_2D":
                    w = s["weight"]                       # [1, KH, KW, C*m]
                    _, kh, kw, oc = w.shape
                    ic = oc // s["multiplier"]
                    conv = nn.Conv2d(ic, oc, (kh, kw), stride=s["stride"],
                                     dilation=s["dilation"], padding=0,
                                     groups=ic,
                                     bias=s["b_tensor"] is not None)
                    conv.weight.data = torch.from_numpy(np.ascontiguousarray(
                        w[0].transpose(2, 0, 1)[:, None]))
                    if conv.bias is not None:
                        conv.bias.data = torch.from_numpy(s["bias"].copy())
                    entry.update(layer=len(self.layers), act=s["act"],
                                 padding=s["padding"], kernel=(kh, kw),
                                 stride=s["stride"], dilation=s["dilation"])
                    self.layers.append(conv)

                elif s["op"] == "FULLY_CONNECTED":
                    w = s["weight"]                       # [O, I]
                    fc = nn.Linear(w.shape[1], w.shape[0],
                                   bias=s["b_tensor"] is not None)
                    fc.weight.data = torch.from_numpy(w.copy())
                    if fc.bias is not None:
                        fc.bias.data = torch.from_numpy(s["bias"].copy())
                    entry.update(layer=len(self.layers), act=s["act"])
                    self.layers.append(fc)

                elif s["op"] == "ADD":
                    entry.update(act=s["act"])
                elif s["op"] == "MEAN":
                    entry.update(axes=s["axes"], keep_dims=s["keep_dims"])
                elif s["op"] == "RESHAPE":
                    entry.update(shape=s["shape"])

                self.plan.append(entry)

        def forward(self, x):
            values = {self.input_tensor: x.permute(0, 3, 1, 2)}

            for e in self.plan:
                op = e["op"]
                a = values[e["inputs"][0]]

                if op in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                    if e["padding"] == SAME:
                        ph = same_padding(a.shape[2], e["kernel"][0],
                                          e["stride"][0], e["dilation"][0])
                        pw = same_padding(a.shape[3], e["kernel"][1],
                                          e["stride"][1], e["dilation"][1])
                        if any(ph) or any(pw):
                            a = F.pad(a, (pw[0], pw[1], ph[0], ph[1]))
                    y = activate(self.layers[e["layer"]](a), e["act"])
                elif op == "FULLY_CONNECTED":
                    y = activate(self.layers[e["layer"]](a), e["act"])
                elif op == "ADD":
                    y = activate(a + values[e["inputs"][1]], e["act"])
                elif op == "MEAN":
                    if a.dim() == 4:
                        dims = [NHWC_TO_NCHW[d % 4] for d in e["axes"]]
                    else:
                        dims = [d % a.dim() for d in e["axes"]]
                    y = a.mean(dim=dims, keepdim=e["keep_dims"])
                    if e["keep_dims"] and a.dim() == 4:
                        y = y.permute(0, 2, 3, 1)         # back to NHWC order
                elif op == "RELU":
                    y = F.relu(a)
                elif op == "RELU6":
                    y = F.relu6(a)
                elif op == "RESHAPE":
                    y = a.reshape(a.shape[0], *e["shape"][1:])
                else:
                    raise RuntimeError(op)

                values[e["output"]] = y

            return values[self.output_tensor]

    return TFLiteNet


def load_tflite_as_torch(path_or_bytes):
    data = Path(path_or_bytes).read_bytes() \
        if not isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    _, steps, inp, out = read_plan(data)
    return _torch_module_class()(steps, inp, out)


def write_weights_to_tflite(template, net, out_path):
    """Copy net's trained weights into a copy of the template .tflite."""
    data = Path(template).read_bytes()
    g, steps, _, _ = read_plan(data)
    T = g.schema.TensorType
    layers = list(net.layers)
    weighted = [s for s in steps
                if s["op"] in ("CONV_2D", "DEPTHWISE_CONV_2D",
                               "FULLY_CONNECTED")]

    if len(weighted) != len(layers):
        raise ValueError(f"Template has {len(weighted)} weighted layers, "
                         f"the network {len(layers)}.")

    for s, layer in zip(weighted, layers):
        w = layer.weight.detach().cpu().float().numpy()

        if s["op"] == "CONV_2D":
            w = w.transpose(0, 2, 3, 1)                   # -> [O, KH, KW, I]
        elif s["op"] == "DEPTHWISE_CONV_2D":
            w = w[:, 0].transpose(1, 2, 0)[None]          # -> [1, KH, KW, C]

        if list(w.shape) != list(s["weight"].shape):
            raise ValueError(f"Weight shape {w.shape} does not fit tensor "
                             f"{s['weight'].shape}.")

        g.write(s["w_tensor"], np.ascontiguousarray(w, np.float32),
                T.FLOAT32)

        if s["b_tensor"] is not None:
            g.write(s["b_tensor"],
                    layer.bias.detach().cpu().float().numpy()
                    .astype(np.float32), T.FLOAT32)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(g.pack())


def compare_outputs(tflite_path, net, images, tolerance_px=0.01):
    """
    Run the .tflite and the PyTorch module on the same images.
    images: float32 [N, H, W, 3] in [0, 1]. Returns (max |diff| px, ok).
    """
    import tensorflow as tf
    import torch

    interp = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType
        .BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    i_in = interp.get_input_details()[0]["index"]
    i_out = interp.get_output_details()[0]["index"]

    # Compare on a float32 CPU copy: GPU kernels (TF32, cuDNN algorithm
    # choice) add their own rounding that says nothing about the conversion.
    import copy
    cpu_net = copy.deepcopy(net).cpu().float().eval()
    worst = 0.0

    with torch.no_grad():
        for x in images:
            interp.set_tensor(i_in, x[None].astype(np.float32))
            interp.invoke()
            a = interp.get_tensor(i_out).reshape(-1)
            b = cpu_net(torch.from_numpy(
                np.ascontiguousarray(x[None], np.float32))).numpy().reshape(-1)
            worst = max(worst, float(np.abs(a - b).max()))

    return worst, worst <= tolerance_px
