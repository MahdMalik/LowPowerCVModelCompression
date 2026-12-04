#!/usr/bin/env python3
"""
Check that two hand-landmark models are equivalent: same structure and,
optionally, the same accuracy on the validation set.

Supported formats: .tflite, .onnx, .pt (a torch.export ExportedProgram,
saved with torch.export.save; this is what convert_model.py writes).

Structure check
    Formats describe the same network differently (TFLite fuses activations
    into convolutions, ONNX keeps them separate, layouts differ), so a
    byte-level comparison is meaningless. Instead each model is reduced to a
    format-independent summary:

    * Weighted layers, in order: conv / depthwise conv / fully connected,
      with output channels, input channels per group, kernel size and stride.
      These must match EXACTLY.
    * Input size and number of landmark outputs. Must match.
    * Every other op, counted by kind (add, relu6, mean, reshape, ...).
      Differences are reported. Extra ops of a "red flag" kind (transpose,
      pad, gather, cast, quantize/dequantize, ...) in the second model raise
      an alarm; harmless ones (e.g. a separate bias add) are warnings.

Strict graph match (both models .tflite; skip with --no-strict)
    For checking a model against its own pruned / quantized / distilled
    version. The graphs are matched op by op, in execution order: op type,
    options (padding, stride, dilation, fused activation, ...), where every
    input comes from (which op's output, or a constant of which shape) and
    every output shape. Weight VALUES are ignored. Any difference is an
    alarm.
    QUANTIZE / DEQUANTIZE ops are treated as pass-through, so a float model
    and its int8 version match. Each model's dtypes are summarized, and an
    alarm is raised if B mixes integer and float ops (a partly quantized
    model). The share of zero weights is printed (useful after pruning).
    Integer weights are also checked per layer: conv / depthwise must be
    per-channel (one scale per output channel, on the right axis), FC must
    match --fc-quant (default: either), and every zero point must be 0.

Accuracy check (--accuracy)
    The input resolution is read from each model, and the matching folder
    datasets/validation_dataset/<H>x<W>/ is used. Both models are scored
    against the labels with the same metric as test_label_validity.py
    (2D MNAE: mean X/Y error / wrist-to-middle-MCP length, in percent), and
    their outputs are compared directly. An alarm is raised if the MNAE
    difference exceeds --mnae-tolerance.

Exit code: 0 if no alarm, 1 if any alarm (so other scripts can stop).

Usage
    python check_equivalence.py a.tflite b.onnx
    python check_equivalence.py a.tflite b.onnx --accuracy
    python check_equivalence.py a.onnx b.pt --accuracy --mnae-tolerance 0.05
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_ROOT = REPO_ROOT / "datasets" / "validation_dataset"

# Op kinds whose appearance in the second model is suspicious.
RED_FLAG_KINDS = {
    "transpose", "pad", "gather", "cast", "quantize", "dequantize",
    "slice", "concat", "split", "batch_matmul", "unknown",
}

ACTIVATION_NAMES = {1: "relu", 2: "relu_n1_to_1", 3: "relu6", 4: "tanh"}


# ---------------------------------------------------------------------
# Format-independent model description
# ---------------------------------------------------------------------

class ModelInfo:
    """What every loader produces."""

    def __init__(self, path, fmt):
        self.path = Path(path)
        self.format = fmt
        self.input_hw = None          # (H, W)
        self.layout = None            # "NHWC" or "NCHW"
        self.output_values = None     # number of values in the landmark output
        self.layers = []              # weighted layers, in graph order
        self.ops = Counter()          # other ops, by canonical kind
        self.raw_ops = Counter()      # original op names, for reporting
        self._run = None              # callable: float NHWC [1,H,W,3] -> flat output

    def run(self, x_nhwc):
        return np.asarray(self._run(x_nhwc), dtype=np.float32).reshape(-1)


def layer(kind, out_ch, in_ch, kh, kw, stride):
    return {
        "kind": kind, "out": int(out_ch), "in": int(in_ch),
        "kernel": (int(kh), int(kw)), "stride": tuple(int(s) for s in stride),
    }


def describe_layer(entry):
    return (f"{entry['kind']:<6} out={entry['out']:<5} in={entry['in']:<5} "
            f"k={entry['kernel'][0]}x{entry['kernel'][1]} "
            f"s={entry['stride'][0]}x{entry['stride'][1]}")


# ---------------------------------------------------------------------
# TFLite
# ---------------------------------------------------------------------

TFLITE_KINDS = {
    "ADD": "add", "SUB": "sub", "MUL": "mul", "DIV": "div",
    "MEAN": "mean", "AVERAGE_POOL_2D": "avgpool", "MAX_POOL_2D": "maxpool",
    "RESHAPE": "reshape", "SQUEEZE": "reshape", "EXPAND_DIMS": "reshape",
    "TRANSPOSE": "transpose", "PAD": "pad", "PADV2": "pad",
    "CONCATENATION": "concat", "SPLIT": "split", "SPLIT_V": "split",
    "SLICE": "slice", "STRIDED_SLICE": "slice",
    "LOGISTIC": "sigmoid", "RELU": "relu", "RELU6": "relu6", "TANH": "tanh",
    "HARD_SWISH": "hardswish", "PRELU": "prelu",
    "DEQUANTIZE": "dequantize", "QUANTIZE": "quantize",
    "GATHER": "gather", "CAST": "cast", "BATCH_MATMUL": "batch_matmul",
}


def load_tflite(path):
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    info = ModelInfo(path, "tflite")
    data = Path(path).read_bytes()

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))

    if len(model.subgraphs) != 1:
        raise ValueError(f"{path}: expected one subgraph.")

    sg = model.subgraphs[0]
    names = {v: k for k, v in vars(schema.BuiltinOperator).items()
             if not k.startswith("_")}

    def shape(i):
        return [int(d) for d in sg.tensors[i].shape]

    for op in sg.operators:
        code = model.operatorCodes[op.opcodeIndex]
        name = names.get(max(code.builtinCode, code.deprecatedBuiltinCode),
                         f"BUILTIN_{code.builtinCode}")
        info.raw_ops[name] += 1
        options = op.builtinOptions

        if name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            w = shape(op.inputs[1])

            if name == "CONV_2D":            # [out, kh, kw, in]
                info.layers.append(layer("conv", w[0], w[3], w[1], w[2],
                                         (options.strideH, options.strideW)))
            elif name == "DEPTHWISE_CONV_2D":  # [1, kh, kw, out]
                info.layers.append(layer("dwconv", w[3], 1, w[1], w[2],
                                         (options.strideH, options.strideW)))
            else:                            # [out, in]
                info.layers.append(layer("fc", w[0], w[1], 1, 1, (1, 1)))

            act = getattr(options, "fusedActivationFunction", 0)

            if act:
                info.ops[ACTIVATION_NAMES.get(act, "activation")] += 1

            continue

        info.ops[TFLITE_KINDS.get(name, "unknown")] += 1

        act = getattr(options, "fusedActivationFunction", 0) if options else 0

        if act:
            info.ops[ACTIVATION_NAMES.get(act, "activation")] += 1

    interpreter = tf.lite.Interpreter(model_content=data)
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()
    if len(inp) != 1:
        raise ValueError(f"{path}: expected one input, found {len(inp)}.")
    inp = inp[0]

    in_shape = [int(d) for d in inp["shape"]]
    if len(in_shape) != 4 or in_shape[-1] != 3:
        raise ValueError(f"{path}: expected an NHWC [1,H,W,3] input, "
                         f"got {in_shape}.")

    info.input_hw = (in_shape[1], in_shape[2])
    info.layout = "NHWC"

    out = pick_output(interpreter.get_output_details(),
                      lambda d: int(np.prod(d["shape"])),
                      lambda d: d["name"], path)
    info.output_values = int(np.prod(out["shape"]))

    def run(x):
        if np.issubdtype(inp["dtype"], np.integer):
            scale, zero = inp["quantization"]
            limits = np.iinfo(inp["dtype"])
            x = np.clip(np.round(x / scale + zero), limits.min, limits.max)

        interpreter.set_tensor(inp["index"], x.astype(inp["dtype"]))
        interpreter.invoke()
        y = interpreter.get_tensor(out["index"])

        if np.issubdtype(y.dtype, np.integer):
            scale, zero = out["quantization"]
            y = (y.astype(np.float32) - zero) * scale

        return y

    info._run = run
    return info


# ---------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------

ONNX_KINDS = {
    "Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div",
    "ReduceMean": "mean", "GlobalAveragePool": "mean",
    "AveragePool": "avgpool", "MaxPool": "maxpool",
    "Reshape": "reshape", "Flatten": "reshape", "Squeeze": "reshape",
    "Unsqueeze": "reshape", "Transpose": "transpose", "Pad": "pad",
    "Concat": "concat", "Split": "split", "Slice": "slice",
    "Sigmoid": "sigmoid", "Relu": "relu", "Clip": "relu6", "Tanh": "tanh",
    "HardSwish": "hardswish", "PRelu": "prelu",
    "DequantizeLinear": "dequantize", "QuantizeLinear": "quantize",
    "Gather": "gather", "Cast": "cast",
}

ONNX_IGNORED = {"Constant", "Identity", "Shape"}


def load_onnx(path):
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    info = ModelInfo(path, "onnx")
    model = onnx.load(str(path))
    graph = model.graph

    shapes = {i.name: list(numpy_helper.to_array(i).shape)
              for i in graph.initializer}

    for node in graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    shapes[node.output[0]] = list(a.t.dims)

    # Weights reached through DequantizeLinear (QDQ models) keep their shape.
    for node in graph.node:
        if node.op_type == "DequantizeLinear" and node.input[0] in shapes:
            shapes[node.output[0]] = shapes[node.input[0]]

    def attr(node, name, default):
        for a in node.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    for node in graph.node:
        info.raw_ops[node.op_type] += 1
        op = node.op_type

        if op == "Conv" and node.input[1] in shapes:
            w = shapes[node.input[1]]               # [out, in/groups, kh, kw]
            group = attr(node, "group", 1)
            stride = attr(node, "strides", [1, 1])
            kind = "dwconv" if group > 1 and group == w[0] and w[1] == 1 \
                else "conv"
            info.layers.append(layer(kind, w[0], w[1], w[2], w[3], stride))
        elif op == "Gemm" and node.input[1] in shapes:
            w = shapes[node.input[1]]
            out_ch, in_ch = (w[0], w[1]) if attr(node, "transB", 0) \
                else (w[1], w[0])
            info.layers.append(layer("fc", out_ch, in_ch, 1, 1, (1, 1)))
        elif op == "MatMul" and node.input[1] in shapes \
                and len(shapes[node.input[1]]) == 2:
            w = shapes[node.input[1]]               # [in, out]
            info.layers.append(layer("fc", w[1], w[0], 1, 1, (1, 1)))
        elif op in ONNX_IGNORED or (op == "DequantizeLinear"
                                    and node.input[0] in shapes):
            continue                                # weight plumbing
        else:
            info.ops[ONNX_KINDS.get(op, "unknown")] += 1

    session = ort.InferenceSession(str(path),
                                   providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()

    if len(inputs) != 1:
        raise ValueError(f"{path}: expected one input, found {len(inputs)}.")

    in_meta = inputs[0]
    dims = [d if isinstance(d, int) else -1 for d in in_meta.shape]

    if len(dims) == 4 and dims[-1] == 3:
        info.layout, info.input_hw = "NHWC", (dims[1], dims[2])
    elif len(dims) == 4 and dims[1] == 3:
        info.layout, info.input_hw = "NCHW", (dims[2], dims[3])
    else:
        raise ValueError(f"{path}: cannot tell the input layout from "
                         f"shape {in_meta.shape}.")

    outs = session.get_outputs()
    out = pick_output(
        outs,
        lambda o: int(np.prod([d if isinstance(d, int) else 1
                               for d in o.shape])),
        lambda o: o.name, path)
    info.output_values = int(np.prod([d if isinstance(d, int) else 1
                                      for d in out.shape]))

    def run(x):
        if info.layout == "NCHW":
            x = x.transpose(0, 3, 1, 2)

        return session.run([out.name], {in_meta.name: x.astype(np.float32)})[0]

    info._run = run
    return info


# ---------------------------------------------------------------------
# PyTorch (torch.export ExportedProgram)
# ---------------------------------------------------------------------

TORCH_KINDS = {
    "add": "add", "sub": "sub", "mul": "mul", "div": "div",
    "mean": "mean", "adaptive_avg_pool2d": "mean",
    "avg_pool2d": "avgpool", "max_pool2d": "maxpool",
    "view": "reshape", "reshape": "reshape", "flatten": "reshape",
    "squeeze": "reshape", "unsqueeze": "reshape", "_unsafe_view": "reshape",
    "permute": "transpose", "transpose": "transpose",
    "pad": "pad", "constant_pad_nd": "pad",
    "cat": "concat", "split": "split", "split_with_sizes": "split",
    "slice": "slice", "narrow": "slice",
    "sigmoid": "sigmoid", "relu": "relu", "relu_": "relu",
    "hardtanh": "relu6", "hardtanh_": "relu6", "clamp": "relu6",
    "relu6": "relu6", "relu6_": "relu6",
    "clip": "relu6", "tanh": "tanh", "hardswish": "hardswish",
    "prelu": "prelu", "gather": "gather", "index_select": "gather",
    "_to_copy": "cast", "to": "cast", "bmm": "batch_matmul",
    "matmul": "batch_matmul",
}

TORCH_IGNORED = {"getitem", "t", "detach", "alias", "clone", "contiguous",
                 "_assert_tensor_metadata", "lift_fresh_copy"}


def load_pt(path):
    import torch

    info = ModelInfo(path, "pt")

    try:
        program = torch.export.load(str(path))
    except Exception as exc:
        raise ValueError(
            f"{path}: not a torch.export program ({exc}). Save PyTorch "
            "models with torch.export.save (convert_model.py does this)."
        ) from exc

    graph = program.graph
    sig = program.graph_signature
    user_inputs = list(sig.user_inputs)

    def val_shape(node):
        val = node.meta.get("val") if hasattr(node, "meta") else None
        return list(val.shape) if val is not None and hasattr(val, "shape") \
            else None

    placeholders = {n.name: n for n in graph.nodes if n.op == "placeholder"}

    if len(user_inputs) != 1:
        raise ValueError(f"{path}: expected one user input, "
                         f"found {len(user_inputs)}.")

    in_shape = [int(d) for d in val_shape(placeholders[user_inputs[0]])]

    if len(in_shape) == 4 and in_shape[-1] == 3:
        info.layout, info.input_hw = "NHWC", (in_shape[1], in_shape[2])
    elif len(in_shape) == 4 and in_shape[1] == 3:
        info.layout, info.input_hw = "NCHW", (in_shape[2], in_shape[3])
    else:
        raise ValueError(f"{path}: cannot tell the input layout from "
                         f"shape {in_shape}.")

    for node in graph.nodes:
        if node.op != "call_function":
            continue

        target = getattr(node.target, "__name__", str(node.target))
        base = target.split(".")[0]
        info.raw_ops[target] += 1

        if base in ("convolution", "conv2d"):
            w = val_shape(node.args[1])            # [out, in/groups, kh, kw]
            stride = node.args[3] if len(node.args) > 3 else [1, 1]
            groups = node.args[-1] if base == "convolution" else \
                (node.args[6] if len(node.args) > 6 else 1)
            kind = "dwconv" if groups > 1 and groups == w[0] and w[1] == 1 \
                else "conv"
            info.layers.append(layer(kind, w[0], w[1], w[2], w[3], stride))
        elif base == "linear":
            w = val_shape(node.args[1])            # [out, in]
            info.layers.append(layer("fc", w[0], w[1], 1, 1, (1, 1)))
        elif base == "addmm":
            w = val_shape(node.args[2])            # mat2 = W^T: [in, out]
            info.layers.append(layer("fc", w[1], w[0], 1, 1, (1, 1)))
        elif base in TORCH_IGNORED:
            continue
        else:
            info.ops[TORCH_KINDS.get(base, "unknown")] += 1

    module = program.module()
    out_example = None

    def run(x):
        if info.layout == "NCHW":
            x = x.transpose(0, 3, 1, 2)

        with torch.no_grad():
            y = module(torch.from_numpy(np.ascontiguousarray(x, np.float32)))

        if isinstance(y, (tuple, list)):
            y = [t for t in y if t.numel() in (42, 63)]
            if len(y) != 1:
                raise ValueError(f"{path}: cannot pick the landmark output.")
            y = y[0]

        return y.numpy()

    info._run = run
    out_example = run(np.zeros((1, *info.input_hw, 3), np.float32))
    info.output_values = int(out_example.size)
    return info


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def pick_output(outputs, size_of, name_of, path):
    """Choose the landmark output: 42 values (X/Y) or 63 (X/Y/Z)."""
    if len(outputs) == 1:
        return outputs[0]

    named = [o for o in outputs if name_of(o).split(":")[0] == "Identity"]
    if len(named) == 1 and size_of(named[0]) in (42, 63):
        return named[0]

    sized = [o for o in outputs if size_of(o) in (42, 63)]
    if len(sized) == 1:
        return sized[0]

    raise ValueError(f"{path}: cannot pick the landmark output from "
                     f"{[name_of(o) for o in outputs]}.")


LOADERS = {".tflite": load_tflite, ".onnx": load_onnx, ".pt": load_pt}


def load_model(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")

    loader = LOADERS.get(path.suffix.lower())

    if loader is None:
        raise ValueError(f"{path}: unsupported format; use "
                         f"{', '.join(LOADERS)}.")

    return loader(path)


def to_xy(flat):
    """Flat 42 (x/y) or 63 (x/y/z) output -> [21, 2]."""
    if flat.size == 42:
        return flat.reshape(21, 2)
    if flat.size == 63:
        return flat.reshape(21, 3)[:, :2]
    raise ValueError(f"Expected 42 or 63 output values, got {flat.size}.")


# ---------------------------------------------------------------------
# Structure comparison
# ---------------------------------------------------------------------

class Report:
    def __init__(self):
        self.alarms = []
        self.warnings = []

    def alarm(self, msg):
        self.alarms.append(msg)
        print(f"  [ALARM] {msg}")

    def warn(self, msg):
        self.warnings.append(msg)
        print(f"  [warn]  {msg}")

    def ok(self, msg):
        print(f"  [ok]    {msg}")


def compare_structure(a, b, report, allowed_extra=(), allow_resize=False):
    print("\n========== Structure ==========")

    for m in (a, b):
        print(f"  {m.format:<6} {m.path.name}: input {m.input_hw[0]}x"
              f"{m.input_hw[1]} {m.layout}, {len(m.layers)} weighted layers, "
              f"{sum(m.ops.values())} other ops, "
              f"{m.output_values} output values")

    if a.input_hw == b.input_hw:
        report.ok(f"input size {a.input_hw[0]}x{a.input_hw[1]}")
    elif allow_resize:
        report.ok(f"input size {a.input_hw[0]}x{a.input_hw[1]} -> "
                  f"{b.input_hw[0]}x{b.input_hw[1]} (resolution change, "
                  "allowed)")
    else:
        report.alarm(f"input size differs: {a.input_hw} vs {b.input_hw}")

    if a.output_values == b.output_values:
        report.ok(f"output values: {a.output_values}")
    else:
        report.alarm(f"output values differ: {a.output_values} vs "
                     f"{b.output_values}")

    # Weighted layers must match one-for-one.
    if a.layers == b.layers:
        report.ok(f"all {len(a.layers)} weighted layers match "
                  "(kind, channels, kernel, stride)")
    else:
        report.alarm(f"weighted layers differ ({len(a.layers)} vs "
                     f"{len(b.layers)})")
        shown = 0

        for i in range(max(len(a.layers), len(b.layers))):
            la = a.layers[i] if i < len(a.layers) else None
            lb = b.layers[i] if i < len(b.layers) else None

            if la != lb:
                print(f"          layer {i}:")
                print(f"            A: {describe_layer(la) if la else '-'}")
                print(f"            B: {describe_layer(lb) if lb else '-'}")
                shown += 1

                if shown >= 5:
                    print("          (further differences not shown)")
                    break

    # Other ops, by kind.
    kinds = sorted(set(a.ops) | set(b.ops))
    diffs = [(k, a.ops[k], b.ops[k]) for k in kinds if a.ops[k] != b.ops[k]]

    if not diffs:
        report.ok("other ops match by kind: "
                  + ", ".join(f"{k}={a.ops[k]}" for k in kinds))

    for kind, ca, cb in diffs:
        msg = f"op '{kind}': {ca} in A, {cb} in B"

        if cb > ca and kind in RED_FLAG_KINDS and kind not in allowed_extra:
            report.alarm(msg + " (added in B)")
        else:
            report.warn(msg)


# ---------------------------------------------------------------------
# Strict TFLite graph match (both models .tflite)
# ---------------------------------------------------------------------

QDQ_OPS = {"QUANTIZE", "DEQUANTIZE"}
WEIGHTED_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
INT_TYPES = {"INT8", "UINT8", "INT16"}
FLOAT_TYPES = {"FLOAT32", "FLOAT16"}
PADDING_NAMES = {0: "SAME", 1: "VALID"}
NUMPY_TYPES = {
    "FLOAT32": np.float32, "FLOAT16": np.float16, "INT8": np.int8,
    "UINT8": np.uint8, "INT16": np.int16, "INT32": np.int32,
}


def _options_signature(options):
    """Builtin options as a sorted tuple, minus quantization bookkeeping."""
    if options is None:
        return ()

    items = []

    for key, value in sorted(vars(options).items()):
        if "quant" in key.lower():
            continue
        if isinstance(value, (np.ndarray, list, tuple)):
            value = tuple(np.asarray(value).reshape(-1).tolist())
        items.append((key, value))

    return tuple(items)


# Output-channel axis of each weight layout, and the TFLite int8 spec's
# requirement for it ("per-channel", or None = either is allowed).
WEIGHT_CHANNEL_AXIS = {"CONV_2D": 0, "DEPTHWISE_CONV_2D": 3,
                       "FULLY_CONNECTED": 0}
DEFAULT_GRANULARITY = {"CONV_2D": "per-channel",
                       "DEPTHWISE_CONV_2D": "per-channel",
                       "FULLY_CONNECTED": None}


def weight_granularity(node_index, op_type, tensor):
    """How one integer weight tensor is quantized."""
    q = tensor.quantization
    scales = np.asarray(q.scale if q is not None and q.scale is not None
                        else [], dtype=np.float64).reshape(-1)
    zeros = np.asarray(q.zeroPoint if q is not None and q.zeroPoint is not None
                       else [], dtype=np.int64).reshape(-1)
    shape = [int(d) for d in tensor.shape]
    axis = WEIGHT_CHANNEL_AXIS[op_type]
    channels = shape[axis] if len(shape) > axis else 0

    if len(scales) == 1:
        granularity = "per-tensor"
        valid = True
    elif len(scales) > 1:
        granularity = "per-channel"
        valid = (len(scales) == channels
                 and int(q.quantizedDimension) == axis)
    else:
        granularity = "missing"
        valid = False

    return {
        "node": node_index, "type": op_type, "granularity": granularity,
        "scales": len(scales), "channels": channels, "valid": valid,
        "axis": int(q.quantizedDimension) if q is not None else None,
        "expected_axis": axis,
        "symmetric": bool(len(zeros) == 0 or np.all(zeros == 0)),
    }


def load_tflite_graph(path):
    """Op-by-op description of a .tflite graph, ignoring weight values.

    Each op becomes a node: type, builtin options (padding, stride,
    dilation, fused activation, ...), where each input comes from (model
    input, a constant of some shape, or output k of op i) and its output
    shapes.

    QUANTIZE / DEQUANTIZE ops are made transparent (their output counts as
    their input) so a float model and its int8 version give the same graph.
    They are counted by role instead:
        weight    DEQUANTIZE of a constant (FP16 / int8 weight storage)
        boundary  converts the model input or output
        internal  anything else (re-quantization, or a float island)
    """
    from tensorflow.lite.python import schema_py_generated as schema

    data = Path(path).read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))

    if len(model.subgraphs) != 1:
        raise ValueError(f"{path}: expected one subgraph.")

    sg = model.subgraphs[0]
    op_names = {v: k for k, v in vars(schema.BuiltinOperator).items()
                if not k.startswith("_")}
    type_names = {v: k for k, v in vars(schema.TensorType).items()
                  if not k.startswith("_")}

    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    def tshape(t):
        shape = sg.tensors[t].shape
        return tuple(int(d) for d in shape) if shape is not None else ()

    def ttype(t):
        code = sg.tensors[t].type
        return type_names.get(code, str(code))

    def stored_bytes(t):
        index = sg.tensors[t].buffer
        if not index or index >= len(model.buffers):
            return None
        buf = model.buffers[index]
        if buf.data is not None and len(buf.data):
            return np.asarray(buf.data, dtype=np.uint8).tobytes()
        if getattr(buf, "offset", 0) > 1 and getattr(buf, "size", 0):
            return data[buf.offset:buf.offset + buf.size]
        return None

    graph_inputs = list(sg.inputs)
    graph_outputs = list(sg.outputs)

    const = {t: t for t in range(len(sg.tensors))
             if stored_bytes(t) is not None}     # tensor -> stored tensor
    alias = {}                                   # Q/DQ output -> its input
    producer = {}                                # tensor -> (op, slot)
    nodes = []
    qdq = Counter()
    internal_qdq = []
    weight_types = Counter()
    weight_quant = []
    weight_params = 0
    weight_zeros = 0
    sparse_weights = 0

    def resolve(t):
        while t in alias:
            t = alias[t]
        return t

    def ref(t):
        if t < 0:
            return None
        t = resolve(t)
        if t in graph_inputs:
            return ("input", graph_inputs.index(t))
        if t in const:
            return ("const", tshape(t))
        if t in producer:
            return ("op",) + producer[t]
        return ("tensor", tshape(t))

    for op in sg.operators:
        code = model.operatorCodes[op.opcodeIndex]
        builtin = max(code.builtinCode, code.deprecatedBuiltinCode)
        name = op_names.get(builtin, f"BUILTIN_{builtin}")

        if name == "CUSTOM":
            name = "CUSTOM:" + text(code.customCode)

        ins = [int(t) for t in op.inputs]
        outs = [int(t) for t in op.outputs]

        if name in QDQ_OPS and len(ins) == 1 and len(outs) == 1:
            src = resolve(ins[0])

            if src in const:
                const[outs[0]] = const[src]
                qdq["weight"] += 1
            else:
                alias[outs[0]] = src

                if src in graph_inputs or outs[0] in graph_outputs:
                    qdq["boundary"] += 1
                else:
                    qdq["internal"] += 1
                    internal_qdq.append(f"{name} -> "
                                        f"{text(sg.tensors[outs[0]].name)}")
            continue

        if name in WEIGHTED_OPS and len(ins) > 1:
            stored = const.get(resolve(ins[1]))

            if stored is not None:
                kind = ttype(stored)
                weight_types[kind] += 1
                dtype = NUMPY_TYPES.get(kind)

                if kind in INT_TYPES:
                    weight_quant.append(
                        weight_granularity(len(nodes), name, sg.tensors[stored]))

                if sg.tensors[stored].sparsity is not None or dtype is None:
                    sparse_weights += 1
                else:
                    values = np.frombuffer(stored_bytes(stored), dtype=dtype)
                    weight_params += values.size
                    weight_zeros += int(np.count_nonzero(values == 0))

        for slot, t in enumerate(outs):
            producer[t] = (len(nodes), slot)

        nodes.append({
            "type": name,
            "options": _options_signature(op.builtinOptions),
            "inputs": tuple(ref(t) for t in ins),
            "outputs": tuple(tshape(t) for t in outs),
            "dtype": ttype(outs[0]) if outs else "-",
            "name": text(sg.tensors[outs[0]].name) if outs else "",
        })

    return {
        "nodes": nodes,
        "outputs": tuple(ref(t) for t in graph_outputs),
        "input_types": [ttype(t) for t in graph_inputs],
        "output_types": [ttype(t) for t in graph_outputs],
        "qdq": qdq,
        "internal_qdq": internal_qdq,
        "weight_types": weight_types,
        "weight_quant": weight_quant,
        "weight_params": weight_params,
        "weight_zeros": weight_zeros,
        "sparse_weights": sparse_weights,
    }


def describe_ref(r):
    if r is None:
        return "-"
    if r[0] == "input":
        return f"input{r[1]}"
    if r[0] == "const":
        return f"const{list(r[1])}"
    if r[0] == "op":
        return f"op{r[1]}" + (f":{r[2]}" if r[2] else "")
    return f"tensor{list(r[1])}"


def describe_options(sig):
    parts = []

    for key, value in sig:
        if key == "padding":
            value = PADDING_NAMES.get(value, value)
        elif key == "fusedActivationFunction":
            value = ACTIVATION_NAMES.get(value, "none")
        parts.append(f"{key}={value}")

    return ", ".join(parts)


def describe_node(i, node):
    if node is None:
        return "-"
    ins = ", ".join(describe_ref(r) for r in node["inputs"])
    outs = " ".join(str(list(s)) for s in node["outputs"])
    return f"op{i} {node['type']}({ins}) -> {outs}"


def _without_spatial(shapes):
    """Mask H and W of every 4-D (NHWC) shape."""
    return tuple(tuple(-1 if len(s) == 4 and k in (1, 2) else d
                       for k, d in enumerate(s)) for s in shapes)


def node_differences(na, nb, allow_resize=False):
    if na is None or nb is None:
        return ["missing in " + ("A" if na is None else "B")]

    diffs = []

    if na["type"] != nb["type"]:
        diffs.append("op type")

    if na["options"] != nb["options"]:
        oa, ob = dict(na["options"]), dict(nb["options"])
        keys = sorted(k for k in set(oa) | set(ob) if oa.get(k) != ob.get(k))
        diffs.append("options: " + ", ".join(
            f"{k} {describe_options([(k, oa.get(k))]).split('=', 1)[1]}"
            f" vs {describe_options([(k, ob.get(k))]).split('=', 1)[1]}"
            for k in keys))

    if na["inputs"] != nb["inputs"]:
        diffs.append("inputs / connections")

    out_a, out_b = na["outputs"], nb["outputs"]

    if allow_resize:
        out_a, out_b = _without_spatial(out_a), _without_spatial(out_b)

    if out_a != out_b:
        diffs.append("output shape")

    return diffs


def summarize_graph(label, g):
    compute = Counter(n["dtype"] for n in g["nodes"])
    zeros = (100.0 * g["weight_zeros"] / g["weight_params"]
             if g["weight_params"] else 0.0)

    print(f"  {label}: {len(g['nodes'])} ops (Q/DQ excluded)")
    print(f"      I/O types       in {g['input_types']}  "
          f"out {g['output_types']}")
    print(f"      op output types {dict(compute)}")
    print(f"      weight storage  {dict(g['weight_types'])}, "
          f"{g['weight_params']:,} values, {zeros:.2f}% zeros"
          + (f", {g['sparse_weights']} sparse/unreadable"
             if g["sparse_weights"] else ""))
    print(f"      Q/DQ ops        {dict(g['qdq']) or 'none'}")


def compare_tflite_graphs(path_a, path_b, report, max_shown=8,
                          fc_granularity=None, allow_resize=False):
    """Op-by-op match of two .tflite graphs (weights values ignored).

    allow_resize: the input resolution may differ, so the H and W of 4-D
    tensors are not compared (channels, types and wiring still are).
    """
    print("\n========== Strict TFLite graph match ==========")

    ga = load_tflite_graph(path_a)
    gb = load_tflite_graph(path_b)

    summarize_graph("A", ga)
    summarize_graph("B", gb)
    print()

    mismatches = []

    for i in range(max(len(ga["nodes"]), len(gb["nodes"]))):
        na = ga["nodes"][i] if i < len(ga["nodes"]) else None
        nb = gb["nodes"][i] if i < len(gb["nodes"]) else None
        diffs = node_differences(na, nb, allow_resize)

        if diffs:
            mismatches.append((i, na, nb, diffs))

    if mismatches:
        report.alarm(f"graph differs at {len(mismatches)} op(s), first at "
                     f"op{mismatches[0][0]} (A {len(ga['nodes'])} ops, "
                     f"B {len(gb['nodes'])} ops)")

        for i, na, nb, diffs in mismatches[:max_shown]:
            print(f"          op{i}: {'; '.join(diffs)}")
            print(f"            A: {describe_node(i, na)}")
            print(f"            B: {describe_node(i, nb)}")

        if len(mismatches) > max_shown:
            print("          (further differences not shown; an inserted "
                  "or removed op shifts every op after it)")
    else:
        report.ok(f"all {len(ga['nodes'])} ops identical: type, options "
                  "(padding/stride/dilation/activation), connections, "
                  + ("tensor shapes except H/W" if allow_resize
                     else "tensor shapes"))

    if ga["outputs"] == gb["outputs"]:
        report.ok("model outputs come from the same ops")
    else:
        report.alarm("model outputs come from different ops: "
                     f"{[describe_ref(r) for r in ga['outputs']]} vs "
                     f"{[describe_ref(r) for r in gb['outputs']]}")

    # Quantization sanity, per model.
    for label, g in (("A", ga), ("B", gb)):
        raise_ = report.alarm if label == "B" else report.warn
        quantized = any(n["dtype"] in INT_TYPES for n in g["nodes"])
        floats = [(i, n) for i, n in enumerate(g["nodes"])
                  if n["dtype"] in FLOAT_TYPES]

        if quantized and floats:
            shown = ", ".join(f"op{i} {n['type']}" for i, n in floats[:6])
            raise_(f"{label} mixes integer and float ops: {len(floats)} op(s) "
                   f"still compute in float ({shown}"
                   + (", ..." if len(floats) > 6 else "") + ")")

        if g["internal_qdq"]:
            report.warn(f"{label} has {len(g['internal_qdq'])} QUANTIZE/"
                        "DEQUANTIZE op(s) inside the graph: "
                        + "; ".join(g["internal_qdq"][:4])
                        + (" ..." if len(g["internal_qdq"]) > 4 else ""))

        check_weight_quantization(label, g, raise_, report, fc_granularity)


def check_weight_quantization(label, g, raise_, report, fc_granularity=None):
    """Per-layer weight quantization: granularity and symmetry.

    Conv / depthwise weights must be per-channel (one scale per output
    channel, on the right axis). FC weights must match fc_granularity
    ("per-tensor" / "per-channel"), or either if None. All int8 weights must
    be symmetric (zero point 0), as the TFLite int8 spec requires.
    """
    quant = g["weight_quant"]

    if not quant:
        return

    counts = Counter((q["type"], q["granularity"]) for q in quant)
    print(f"      {label} weight quantization: "
          + ", ".join(f"{t} {gr} x{n}" for (t, gr), n in sorted(counts.items())))

    expected = dict(DEFAULT_GRANULARITY)
    expected["FULLY_CONNECTED"] = fc_granularity

    wrong = [q for q in quant
             if not q["valid"]
             or (expected[q["type"]] and q["granularity"] != expected[q["type"]])]
    asymmetric = [q for q in quant if not q["symmetric"]]

    def listing(items):
        return ", ".join(f"op{q['node']} {q['type']} {q['granularity']} "
                         f"({q['scales']} scales / {q['channels']} ch"
                         + (f", axis {q['axis']} not {q['expected_axis']}"
                            if q["granularity"] == "per-channel"
                            and q["axis"] != q["expected_axis"] else "")
                         + ")"
                         for q in items[:6]) + (" ..." if len(items) > 6 else "")

    if wrong:
        raise_(f"{label} has {len(wrong)} weight tensor(s) with the wrong "
               f"quantization granularity: {listing(wrong)}")
    else:
        report.ok(f"{label} weight granularity as expected for all "
                  f"{len(quant)} quantized layers")

    if asymmetric:
        raise_(f"{label} has {len(asymmetric)} asymmetric weight tensor(s) "
               f"(non-zero zero point): {listing(asymmetric)}")


# ---------------------------------------------------------------------
# Accuracy comparison
# ---------------------------------------------------------------------

def load_validation(hw, root):
    folder = Path(root) / f"{hw[0]}x{hw[1]}"

    if not folder.is_dir():
        raise FileNotFoundError(
            f"No validation set for {hw[0]}x{hw[1]}: {folder} is missing.")

    jsons = sorted(folder.glob("*.json"))

    if len(jsons) != 1:
        raise ValueError(f"{folder}: expected one labels JSON, found "
                         f"{[j.name for j in jsons]}.")

    with open(jsons[0], "r", encoding="utf-8") as f:
        labels = np.asarray(json.load(f), dtype=np.float64)

    images = sorted(p for p in (folder / "images").iterdir()
                    if p.stem.isdigit())

    return folder, labels, images


def evaluate(model, root, limit=None):
    from PIL import Image

    folder, labels, images = load_validation(model.input_hw, root)

    if limit:
        images = images[:limit]

    preds, gts = [], []

    for path in images:
        x = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
        preds.append(to_xy(model.run(x[None])))
        gts.append(labels[int(path.stem)])

    return folder, np.asarray(preds, np.float64), np.asarray(gts)


def per_image_mnae(preds, gts):
    """Per image: mean |xy error| / wrist-to-middle-MCP length, in percent."""
    palm = np.linalg.norm(gts[:, 9] - gts[:, 0], axis=1)
    palm = np.maximum(palm, 1e-8)
    return np.abs(preds - gts).mean(axis=(1, 2)) / palm * 100.0


def mnae_percent(preds, gts):
    """Mean over images of the per-image MNAE (the reported metric)."""
    return float(per_image_mnae(preds, gts).mean())


def compare_accuracy(a, b, report, root, tolerance, limit=None):
    print("\n========== Accuracy (validation set) ==========")

    start = time.perf_counter()
    results = {}

    for tag, m in (("A", a), ("B", b)):
        folder, preds, gts = evaluate(m, root, limit)
        dist = np.linalg.norm(preds - gts, axis=2).mean()
        per_image = per_image_mnae(preds, gts)
        mnae = float(per_image.mean())
        median = float(np.median(per_image))
        p90 = float(np.percentile(per_image, 90))
        results[tag] = (preds, gts, mnae, median, p90)
        try:
            shown = folder.resolve().relative_to(REPO_ROOT)
        except ValueError:           # dataset outside the repo (e.g. Colab)
            shown = folder
        print(f"  {tag} ({m.format}) on {shown} "
              f"[{len(preds)} images]: 2D MNAE mean {mnae:.4f}%, "
              f"median {median:.4f}%, p90 {p90:.4f}%, "
              f"mean landmark distance {dist:.4f} px")

    elapsed = time.perf_counter() - start
    mnae_diff = abs(results["A"][2] - results["B"][2])
    median_diff = abs(results["A"][3] - results["B"][3])
    p90_diff = abs(results["A"][4] - results["B"][4])
    print(f"  2D MNAE difference: median {median_diff:.4f}, p90 "
          f"{p90_diff:.4f} percentage points (reported only; the alarm "
          "uses the mean)")

    if a.input_hw == b.input_hw:
        out_diff = np.abs(results["A"][0] - results["B"][0])
        print(f"  A vs B outputs: max |diff| {out_diff.max():.6f} px, "
              f"mean |diff| {out_diff.mean():.6f} px")

    if tolerance is None:
        print(f"  2D MNAE difference (mean): {mnae_diff:.4f} percentage "
              "points (reported only, no tolerance)")
        print(f"  Accuracy check took {elapsed:.1f} s")
        return

    msg = f"2D MNAE difference {mnae_diff:.4f} percentage points " \
          f"(tolerance {tolerance})"

    if mnae_diff > tolerance:
        report.alarm(msg)
    else:
        report.ok(msg)

    print(f"  Accuracy check took {elapsed:.1f} s")


# ---------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------

def check(model_a, model_b, accuracy=False, tolerance=0.1,
          validation_root=VALIDATION_ROOT, allowed_extra=(), limit=None,
          strict=True, fc_granularity=None, allow_resize=False):
    """Run the checks; returns a Report. Used by convert_model.py.

    strict: when both models are .tflite, also match the graphs op by op.
    fc_granularity: required FC weight quantization ("per-tensor" /
    "per-channel"), or None to accept either.
    allow_resize: B may have a different input resolution (input size and
    tensor H/W are not alarms; accuracy is then measured on each model's
    own resolution of the validation set).
    """
    a = load_model(model_a)
    b = load_model(model_b)

    print(f"A: {a.path}\nB: {b.path}")

    report = Report()
    compare_structure(a, b, report, allowed_extra, allow_resize)

    if strict and a.format == b.format == "tflite":
        compare_tflite_graphs(a.path, b.path, report,
                              fc_granularity=fc_granularity,
                              allow_resize=allow_resize)

    if accuracy:
        compare_accuracy(a, b, report, validation_root, tolerance, limit)

    print("\n========== Result ==========")

    if report.alarms:
        print(f"  ALARM: {len(report.alarms)} problem(s):")
        for msg in report.alarms:
            print(f"    - {msg}")
    else:
        print(f"  EQUIVALENT ({len(report.warnings)} warning(s))")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Check that two models are structurally (and "
                    "optionally numerically) equivalent."
    )
    parser.add_argument("model_a", help="Reference model "
                                        "(.tflite / .onnx / .pt)")
    parser.add_argument("model_b", help="Model to check against it")
    parser.add_argument("--accuracy", action="store_true",
                        help="Also compare accuracy on the validation set.")
    parser.add_argument("--mnae-tolerance", type=float, default=0.1,
                        help="Max allowed 2D MNAE difference, in percentage "
                             "points (default 0.1).")
    parser.add_argument("--validation-root", type=Path,
                        default=VALIDATION_ROOT,
                        help="Folder holding <H>x<W>/ validation sets.")
    parser.add_argument("--allow-extra", nargs="*", default=[],
                        help="Op kinds that may be added in B without an "
                             "alarm, e.g. --allow-extra transpose")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N validation images.")
    parser.add_argument("--list-ops", action="store_true",
                        help="Also print each model's raw op counts.")
    parser.add_argument("--no-strict", action="store_true",
                        help="Skip the op-by-op graph match that runs when "
                             "both models are .tflite.")
    parser.add_argument("--allow-resize", action="store_true",
                        help="B may have a different input resolution "
                             "(e.g. after change_resolution.py).")
    parser.add_argument("--fc-quant", choices=["any", "per-tensor",
                                               "per-channel"],
                        default="any",
                        help="Required FC weight quantization granularity "
                             "(default any; conv/depthwise must always be "
                             "per-channel).")
    args = parser.parse_args()

    report = check(args.model_a, args.model_b, args.accuracy,
                   args.mnae_tolerance, args.validation_root,
                   set(args.allow_extra), args.limit,
                   strict=not args.no_strict,
                   fc_granularity=None if args.fc_quant == "any"
                   else args.fc_quant,
                   allow_resize=args.allow_resize)

    if args.list_ops:
        for path in (args.model_a, args.model_b):
            m = load_model(path)
            print(f"\nRaw ops in {m.path.name}:")
            for name, count in sorted(m.raw_ops.items()):
                print(f"  {name:<28} {count}")

    sys.exit(1 if report.alarms else 0)


if __name__ == "__main__":
    main()
