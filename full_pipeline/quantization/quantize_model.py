#!/usr/bin/env python3
"""
Full-integer (int8) post-training quantization of a hand-landmark model,
for TFLite Micro / esp-nn.

Pipeline
    1. Input .tflite is used as is. A .pt or .onnx input is first converted
       to a float .tflite with convert_model.py, and that conversion is
       checked against the input (structure + validation accuracy). This
       needs the conversion packages (onnx, torch, onnx2tf, ...).
    2. Calibration: the float model runs on EVERY image of the validation
       set at the model's own input resolution
       (datasets/validation_dataset/<H>x<W>/), with the same preprocessing
       as evaluation (RGB / 255). The min / max of every activation tensor
       is recorded.
    3. Quantization, following the TFLite int8 specification:
         weights      int8, symmetric (zero point 0, range -127..127)
                      conv / depthwise: per output channel
                      fully connected:  per channel (default) or per tensor
         biases       int32, scale = input scale x weight scale, zero point 0
         activations  int8, asymmetric, per tensor, from the calibrated
                      min / max (range always includes 0)
         input        int8, scale 1/255 and zero point -128, so a camera
                      pixel p (0..255) is fed as p - 128 (--calibrate-input
                      uses the calibrated range instead)
         output       int8 from the last layer, then one DEQUANTIZE op so
                      the model returns float32 (--int8-output to skip)
       Ops that must keep their input's scale (reshape, pooling, pad,
       concat, ...) share one set of parameters with their inputs.
    4. The int8 model is checked against the float model with
       check_equivalence.py: strict op-by-op graph match, per-layer weight
       granularity, "everything int8" check, and validation accuracy.

Output: models/tflite/<input name>_int8.tflite (change with --output).
Exit code 0 if every check passed, 1 on any alarm (the file is kept).

Usage
    python quantize_model.py ../../models/tflite/benchmark_model.tflite
    python quantize_model.py model.tflite --fc-quant per-tensor
    python quantize_model.py ../../models/pytorch/finetuned.pt
"""

import argparse
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]   # full_pipeline/quantization/ -> repo
MODELS = REPO_ROOT / "models"

# check_equivalence.py and convert_model.py live in conversion_pipeline/ and
# import each other by plain module name, so put that folder on the path.
# This works no matter which folder the script is run from.
sys.path.insert(0, str(REPO_ROOT / "conversion_pipeline"))

import check_equivalence as ce  # noqa: E402

WEIGHTED = {"CONV_2D": 0, "DEPTHWISE_CONV_2D": 3, "FULLY_CONNECTED": 0}

# Ops whose int8 kernels rescale between input and output.
FREE_SCALE_OPS = {"ADD", "SUB", "MUL", "MEAN", "RELU", "RELU6", "HARD_SWISH"}

# Ops whose int8 output must use the same scale / zero point as the input.
SAME_SCALE_OPS = {
    "RESHAPE", "SQUEEZE", "EXPAND_DIMS", "MAX_POOL_2D", "AVERAGE_POOL_2D",
    "PAD", "TRANSPOSE", "CONCATENATION", "STRIDED_SLICE", "SLICE",
}

SUPPORTED_OPS = set(WEIGHTED) | FREE_SCALE_OPS | SAME_SCALE_OPS


# ---------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------

def calibrate(model_bytes, tensors, images):
    """Min / max of each tensor index over all images (float model)."""
    import tensorflow as tf
    from PIL import Image

    interpreter = tf.lite.Interpreter(
        model_content=model_bytes,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType
            .BUILTIN_WITHOUT_DEFAULT_DELEGATES),
    )
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]["index"]

    lo = {t: np.inf for t in tensors}
    hi = {t: -np.inf for t in tensors}
    start = time.perf_counter()

    for i, path in enumerate(images, 1):
        x = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
        interpreter.set_tensor(inp, x[None])
        interpreter.invoke()

        for t in tensors:
            v = interpreter.get_tensor(t)
            lo[t] = min(lo[t], float(v.min()))
            hi[t] = max(hi[t], float(v.max()))

        if i % 100 == 0 or i == len(images):
            print(f"  calibrated {i} / {len(images)} images "
                  f"({time.perf_counter() - start:.0f} s)")

    return lo, hi


# ---------------------------------------------------------------------
# Quantization math
# ---------------------------------------------------------------------

def activation_params(rmin, rmax):
    """Asymmetric int8 scale / zero point; the range always contains 0."""
    rmin, rmax = min(rmin, 0.0), max(rmax, 0.0)

    if rmax - rmin < 1e-8:
        rmax = rmin + 1e-8

    scale = (rmax - rmin) / 255.0
    zero = int(np.clip(np.round(-128 - rmin / scale), -128, 127))
    return scale, zero


def quantize_weights(w, axis, per_channel):
    """Symmetric int8 (-127..127); one scale per channel or per tensor."""
    if per_channel:
        reduce = tuple(i for i in range(w.ndim) if i != axis)
        maxabs = np.abs(w).max(axis=reduce)
    else:
        maxabs = np.array([np.abs(w).max()])

    scale = np.where(maxabs > 0, maxabs / 127.0, 1.0).astype(np.float64)
    shape = [1] * w.ndim

    if per_channel:
        shape[axis] = -1

    q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
    return q, scale


# ---------------------------------------------------------------------
# Graph rewrite
# ---------------------------------------------------------------------

class Graph:
    """Small helper around a TFLite ModelT for reading / writing tensors."""

    def __init__(self, data):
        from tensorflow.lite.python import schema_py_generated as schema

        if bytes(data[:40]).startswith(b"version https://git-lfs"):
            raise ValueError(
                "This .tflite is a Git LFS pointer file, not the model. Run "
                "'git lfs pull' in the repo to download the real file.")

        self.schema = schema
        self.model = schema.ModelT.InitFromObj(
            schema.Model.GetRootAsModel(data, 0))

        if len(self.model.subgraphs) != 1:
            raise ValueError("Expected a model with one subgraph.")

        self.sg = self.model.subgraphs[0]
        self.op_names = {v: k for k, v in vars(schema.BuiltinOperator).items()
                         if not k.startswith("_")}
        self.buffer_users = Counter(t.buffer for t in self.sg.tensors)

    def op_name(self, op):
        code = self.model.operatorCodes[op.opcodeIndex]
        return self.op_names.get(
            max(code.builtinCode, code.deprecatedBuiltinCode), "UNKNOWN")

    def tensor(self, t):
        return self.sg.tensors[t]

    def is_const(self, t):
        index = self.tensor(t).buffer
        if not index or index >= len(self.model.buffers):
            return False
        data = self.model.buffers[index].data
        return data is not None and len(data) > 0

    def read_float(self, t):
        T = self.schema.TensorType
        tensor = self.tensor(t)
        raw = np.asarray(self.model.buffers[tensor.buffer].data,
                         np.uint8).tobytes()
        dtype = {T.FLOAT32: np.float32, T.FLOAT16: np.float16}.get(tensor.type)

        if dtype is None:
            raise ValueError(f"Tensor {tensor.name!r} is not float "
                             "(is the model already quantized?).")

        return np.frombuffer(raw, dtype).astype(np.float32).reshape(
            [int(d) for d in tensor.shape])

    def write(self, t, array, ttype, scale=None, zero=None, axis=0):
        """Store array in tensor t (own buffer), with quantization params."""
        tensor = self.tensor(t)
        data = np.frombuffer(np.ascontiguousarray(array).tobytes(), np.uint8)

        if not tensor.buffer or self.buffer_users[tensor.buffer] > 1:
            self.model.buffers.append(self.schema.BufferT())
            self.buffer_users[tensor.buffer] -= 1
            tensor.buffer = len(self.model.buffers) - 1
            self.buffer_users[tensor.buffer] = 1

        self.model.buffers[tensor.buffer].data = data
        tensor.type = ttype

        if scale is not None:
            self.set_quant(t, scale, zero, axis)

    def set_quant(self, t, scale, zero, axis=0):
        q = self.schema.QuantizationParametersT()
        q.scale = [float(s) for s in np.atleast_1d(scale)]
        q.zeroPoint = [int(z) for z in np.atleast_1d(zero)]
        q.quantizedDimension = int(axis)
        self.tensor(t).quantization = q

    def opcode_index(self, builtin_name, version=1):
        code = getattr(self.schema.BuiltinOperator, builtin_name)

        for i, oc in enumerate(self.model.operatorCodes):
            if max(oc.builtinCode, oc.deprecatedBuiltinCode) == code:
                return i

        oc = self.schema.OperatorCodeT()
        oc.builtinCode = code
        oc.deprecatedBuiltinCode = min(code, 127)
        oc.version = version
        self.model.operatorCodes.append(oc)
        return len(self.model.operatorCodes) - 1

    def pack(self):
        import flatbuffers

        builder = flatbuffers.Builder(1024)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())


def fold_weight_dequantize(g):
    """FP16 weights stored behind DEQUANTIZE ops -> plain float32 consts."""
    T = g.schema.TensorType
    kept, folded = [], 0

    for op in g.sg.operators:
        if (g.op_name(op) == "DEQUANTIZE" and g.is_const(op.inputs[0])
                and g.tensor(op.inputs[0]).type == T.FLOAT16):
            src, dst = op.inputs[0], op.outputs[0]
            g.write(dst, g.read_float(src), T.FLOAT32)

            if g.buffer_users[g.tensor(src).buffer] == 1:
                g.model.buffers[g.tensor(src).buffer].data = None

            folded += 1
        else:
            kept.append(op)

    g.sg.operators = kept
    return folded


def same_scale_groups(g, activations):
    """Union-find: tensors that must share one scale / zero point."""
    parent = {t: t for t in activations}

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for op in g.sg.operators:
        if g.op_name(op) not in SAME_SCALE_OPS:
            continue

        members = [t for t in list(op.inputs) + list(op.outputs)
                   if t >= 0 and t in activations]

        for t in members[1:]:
            parent[find(t)] = find(members[0])

    return find


def quantize_graph(float_bytes, images, fc_quant="per-channel",
                   int8_output=False, calibrate_input=False):
    T = None
    g = Graph(float_bytes)
    T = g.schema.TensorType
    sg = g.sg

    unsupported = sorted({g.op_name(op) for op in sg.operators
                          if g.op_name(op) not in SUPPORTED_OPS | {"DEQUANTIZE"}})
    if unsupported:
        raise ValueError(f"Ops not supported by this quantizer: {unsupported}")

    folded = fold_weight_dequantize(g)

    leftover = [g.op_name(op) for op in sg.operators
                if g.op_name(op) not in SUPPORTED_OPS]
    if leftover:
        raise ValueError(f"Unexpected ops after folding: {leftover} "
                         "(is the model already quantized?)")

    # Every float activation tensor (non-constant op input / output).
    activations = set()

    for op in sg.operators:
        for t in list(op.inputs) + list(op.outputs):
            if t >= 0 and not g.is_const(t) and g.tensor(t).type == T.FLOAT32:
                activations.add(t)

    activations |= {t for t in sg.inputs if g.tensor(t).type == T.FLOAT32}

    # --- calibration (on the original float model) -------------------
    print(f"\nCalibrating {len(activations)} activation tensors on "
          f"{len(images)} images...")
    lo, hi = calibrate(float_bytes, sorted(activations), images)

    # --- activation parameters, shared within same-scale groups -------
    find = same_scale_groups(g, activations)
    group_lo, group_hi = {}, {}

    for t in activations:
        r = find(t)
        group_lo[r] = min(group_lo.get(r, np.inf), lo[t])
        group_hi[r] = max(group_hi.get(r, -np.inf), hi[t])

    forced = set()

    if not calibrate_input:
        for t in sg.inputs:
            forced.add(find(t))

    params = {}

    for t in activations:
        r = find(t)
        if r in forced:
            params[t] = (1.0 / 255.0, -128)
        else:
            params[t] = activation_params(group_lo[r], group_hi[r])

    input_range = [(lo[t], hi[t]) for t in sg.inputs]

    # --- weights and biases --------------------------------------------
    layers = Counter()

    for op in sg.operators:
        name = g.op_name(op)

        if name not in WEIGHTED:
            continue

        axis = WEIGHTED[name]
        per_channel = name != "FULLY_CONNECTED" or fc_quant == "per-channel"
        w_t = op.inputs[1]
        w = g.read_float(w_t)
        q, w_scale = quantize_weights(w, axis, per_channel)
        g.write(w_t, q, T.INT8, w_scale, np.zeros(len(w_scale), np.int64),
                axis if per_channel else 0)
        layers[(name, "per-channel" if per_channel else "per-tensor")] += 1

        if len(op.inputs) > 2 and op.inputs[2] >= 0:
            b_t = op.inputs[2]
            in_scale = params[op.inputs[0]][0]
            b_scale = in_scale * w_scale
            b = g.read_float(b_t).reshape(-1)
            qb = np.round(b / np.broadcast_to(b_scale, b.shape))
            qb = np.clip(qb, -2**31, 2**31 - 1).astype(np.int32)
            g.write(b_t, qb, T.INT32, b_scale,
                    np.zeros(len(b_scale), np.int64), 0)

    # --- other float constants (e.g. an ADD with a constant operand) ---
    for op in sg.operators:
        if g.op_name(op) in WEIGHTED:
            continue

        for t in op.inputs:
            if t >= 0 and g.is_const(t) and g.tensor(t).type in (T.FLOAT32,
                                                                 T.FLOAT16):
                v = g.read_float(t)
                scale, zero = activation_params(float(v.min()), float(v.max()))
                qv = np.clip(np.round(v / scale) + zero, -128, 127)
                g.write(t, qv.astype(np.int8), T.INT8, scale, zero)

    # --- activations -----------------------------------------------------
    for t in activations:
        g.tensor(t).type = T.INT8
        g.set_quant(t, *params[t])

    # --- float output via DEQUANTIZE --------------------------------------
    if not int8_output:
        dq = g.opcode_index("DEQUANTIZE", version=2)
        new_outputs = []

        for t in sg.outputs:
            old = g.tensor(t)
            g.model.buffers.append(g.schema.BufferT())

            out = g.schema.TensorT()
            out.shape = list(old.shape)
            out.shapeSignature = (list(old.shapeSignature)
                                  if old.shapeSignature is not None else None)
            out.type = T.FLOAT32
            out.buffer = len(g.model.buffers) - 1
            out.name = old.name
            out.hasRank = old.hasRank
            old.name = (old.name.decode() if isinstance(old.name, bytes)
                        else old.name) + "_int8"

            sg.tensors.append(out)
            new_t = len(sg.tensors) - 1

            op = g.schema.OperatorT()
            op.opcodeIndex = dq
            op.inputs = [t]
            op.outputs = [new_t]
            sg.operators.append(op)
            new_outputs.append(new_t)

        remap = dict(zip(sg.outputs, new_outputs))
        sg.outputs = new_outputs

        for sig in g.model.signatureDefs or []:
            for tm in sig.outputs or []:
                tm.tensorIndex = remap.get(tm.tensorIndex, tm.tensorIndex)

    summary = {
        "folded_fp16": folded,
        "layers": layers,
        "activations": len(activations),
        "input_range": input_range,
        "input_params": [params[t] for t in sg.inputs],
    }
    return g.pack(), summary


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def to_float_tflite(src, work):
    """A .pt / .onnx input -> float .tflite, checked against the input."""
    import convert_model

    dst = Path(work) / f"{src.stem}.tflite"
    print(f"Converting {src.name} to a float .tflite first...")
    convert_model.convert(src, "tflite", dst, work)

    report = ce.check(src, dst, accuracy=True)

    if report.alarms:
        sys.exit("The conversion to .tflite raised alarms; not quantizing.")

    return dst


def main():
    parser = argparse.ArgumentParser(
        description="int8 post-training quantization for TFLite Micro."
    )
    parser.add_argument("model", type=Path,
                        help="Float model (.tflite, or .pt / .onnx)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .tflite (default: models/tflite/"
                             "<name>_int8.tflite)")
    parser.add_argument("--fc-quant", choices=["per-channel", "per-tensor"],
                        default="per-channel",
                        help="Fully connected weight granularity "
                             "(default per-channel; esp-nn has optimized "
                             "kernels for both).")
    parser.add_argument("--int8-output", action="store_true",
                        help="Leave the output int8 (no final DEQUANTIZE).")
    parser.add_argument("--calibrate-input", action="store_true",
                        help="Calibrate the input range instead of fixing "
                             "it to scale 1/255, zero point -128.")
    parser.add_argument("--validation-root", type=Path,
                        default=ce.VALIDATION_ROOT)
    parser.add_argument("--calibration-limit", type=int, default=None,
                        help="Only the first N validation images for "
                             "calibration (default: all).")
    parser.add_argument("--mnae-tolerance", type=float, default=1.0,
                        help="Max MNAE increase vs the float model, in "
                             "percentage points (default 1.0 = 0.01 MNAE).")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src = args.model.resolve()

    if not src.is_file():
        sys.exit(f"Model not found: {src}")

    dst = (args.output or MODELS / "tflite" / f"{src.stem}_int8.tflite") \
        .resolve()

    if dst == src:
        sys.exit("Output path is the input model; refusing to overwrite it.")

    if dst.exists() and not args.overwrite:
        sys.exit(f"{dst} already exists. Use --overwrite to replace it.")

    with tempfile.TemporaryDirectory() as work:
        suffix = src.suffix.lower()

        if suffix == ".tflite":
            float_path = src
        elif suffix in (".pt", ".onnx"):
            float_path = to_float_tflite(src, work)
            keep = dst.with_name(dst.stem.replace("_int8", "") +
                                 "_float32.tflite")
            shutil.copy2(float_path, keep)
            print(f"Float .tflite kept at {keep}")
            float_path = keep
        else:
            sys.exit(f"Unsupported input type: {suffix}")

        float_info = ce.load_model(float_path)
        _, _, images = ce.load_validation(float_info.input_hw,
                                          args.validation_root)

        if args.calibration_limit:
            images = images[:args.calibration_limit]

        print(f"Model input {float_info.input_hw[0]}x{float_info.input_hw[1]}"
              f" -> calibration set {args.validation_root.name}/"
              f"{float_info.input_hw[0]}x{float_info.input_hw[1]} "
              f"({len(images)} images)")

        int8_bytes, summary = quantize_graph(
            float_path.read_bytes(), images, fc_quant=args.fc_quant,
            int8_output=args.int8_output,
            calibrate_input=args.calibrate_input)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(int8_bytes)

    print("\n========== Quantization ==========")
    print(f"  FP16 weight DEQUANTIZE ops folded: {summary['folded_fp16']}")
    print("  weights: " + ", ".join(
        f"{n} {gr} x{c}" for (n, gr), c in sorted(summary["layers"].items())))
    print(f"  activation tensors: {summary['activations']} (int8, per tensor)")

    for (rmin, rmax), (scale, zero) in zip(summary["input_range"],
                                           summary["input_params"]):
        print(f"  input: calibrated range [{rmin:.4f}, {rmax:.4f}] -> "
              f"scale {scale:.6g}, zero point {zero}")

    print(f"  output: {'int8' if args.int8_output else 'int8 -> DEQUANTIZE -> float32'}")
    print(f"  size: {float_path.stat().st_size / 2**20:.3f} MiB float -> "
          f"{len(int8_bytes) / 2**20:.3f} MiB int8")
    print(f"Wrote {dst}\n")

    print("Checking the int8 model against the float model...\n")
    report = ce.check(float_path, dst, accuracy=not args.skip_accuracy,
                      tolerance=args.mnae_tolerance,
                      allowed_extra={"quantize", "dequantize"},
                      fc_granularity=args.fc_quant)

    if report.alarms:
        print(f"\nQUANTIZATION RAISED {len(report.alarms)} ALARM(S). "
              f"The output was kept for inspection: {dst}")
        sys.exit(1)

    print(f"\nQuantized model verified: {dst}")


if __name__ == "__main__":
    main()
