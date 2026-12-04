#!/usr/bin/env python3
"""
Change the input resolution of a float hand-landmark model.

    python full_pipeline/resolution_changes/change_resolution.py models/tflite/benchmark_model.tflite 96

What changes
    - The input becomes [1, S, S, 3]. Every activation tensor downstream gets
      its new shape (computed by the TFLite interpreter, then written into
      the file), so the graph is a normal static-shape model at the new size.
    - The output is in pixels of the input image, so the final
      FULLY_CONNECTED weights and bias are multiplied by S / old_size.
      (The labels in datasets/*/<S>x<S> are scaled the same way.)

What does not change
    Every other weight, every op, its options and its wiring. This works
    because the model ends in global average pooling (MEAN over H, W) before
    the FC, so no weight shape depends on the resolution. A model that
    flattens spatial features into the FC is rejected.

The resized model is NOT fine-tuned: expect a large accuracy drop until the
recovery fine-tune.

Input / output
    .tflite is used directly. .pt / .onnx is first converted to a float
    .tflite with conversion_pipeline/convert_model.py (and checked).
    Output: models/tflite/<name>_<S>x<S>.tflite (any old _<N>x<N> suffix is
    replaced). --pt also writes models/pytorch/<name>_<S>x<S>.pt for
    fine-tuning (needs tf2onnx + onnx2torch + torch).

Checks
    1. Every constant tensor is bit-identical to the input model, except the
       FC weight and bias, which must equal the original times S / old.
    2. check_equivalence.py with allow_resize: the strict op-by-op graph
       match (H/W of 4-D tensors excluded), weight storage types, and the
       validation accuracy of each model at its own resolution (reported
       only, since the drop is expected before fine-tuning).

Exit code: 0 if every check passed, 1 on any alarm (output kept).
"""

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]   # full_pipeline/resolution_changes/ -> repo
MODELS = REPO_ROOT / "models"

sys.path.insert(0, str(REPO_ROOT / "conversion_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "full_pipeline" / "quantization"))

import check_equivalence as ce  # noqa: E402
from quantize_model import Graph, fold_weight_dequantize  # noqa: E402

# Ops after the FC that just pass the values through.
PASS_THROUGH = {"RESHAPE", "SQUEEZE", "EXPAND_DIMS"}


def tensor_shapes_at(model_bytes, size):
    """Shape of every tensor when the input is resized to size x size."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_content=model_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType
        .BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    inp = interp.get_input_details()[0]

    if len(inp["shape"]) != 4 or inp["shape"][3] != 3:
        raise ValueError(f"Expected an NHWC [1, H, W, 3] input, got "
                         f"{list(inp['shape'])}.")

    old_hw = (int(inp["shape"][1]), int(inp["shape"][2]))
    interp.resize_tensor_input(inp["index"], [1, size, size, 3])

    try:
        interp.allocate_tensors()
    except Exception as exc:
        raise ValueError(
            "The model cannot run at the new resolution. Most likely a "
            "layer's weights depend on the spatial size (e.g. a flatten "
            f"into the FC instead of global pooling).\n{exc}") from exc

    shapes = {t["index"]: [int(d) for d in t["shape"]]
              for t in interp.get_tensor_details()}
    return old_hw, shapes


def output_fc(g):
    """The FULLY_CONNECTED op that produces the model output."""
    producer = {t: op for op in g.sg.operators for t in op.outputs}
    t = g.sg.outputs[0]

    while True:
        op = producer.get(t)
        if op is None:
            raise ValueError("Could not trace the output back to an op.")
        name = g.op_name(op)
        if name == "FULLY_CONNECTED":
            return op
        if name not in PASS_THROUGH:
            raise ValueError(f"The output comes from {name}, not a "
                             "FULLY_CONNECTED layer; don't know how to "
                             "rescale it.")
        t = op.inputs[0]


def change_resolution(float_bytes, size):
    """Returns (new model bytes, info dict)."""
    g = Graph(float_bytes)
    T = g.schema.TensorType

    folded = fold_weight_dequantize(g)
    model_bytes = g.pack() if folded else float_bytes
    g = Graph(model_bytes)

    if g.tensor(g.sg.inputs[0]).type != T.FLOAT32:
        raise ValueError("The model input is not float32. Change the "
                         "resolution before quantizing, not after.")

    old_hw, shapes = tensor_shapes_at(model_bytes, size)

    if old_hw[0] != old_hw[1]:
        raise ValueError(f"Expected a square input, got {old_hw}.")

    old = old_hw[0]
    scale = size / old

    # Last 4-D feature map at the ORIGINAL size (before shapes are
    # rewritten): old / its H is the network's spatial stride.
    last_h = None
    for op in g.sg.operators:
        for t in op.outputs:
            s = g.tensor(t).shape
            if s is not None and len(s) == 4:
                last_h = int(s[1])

    # 1) New activation shapes. Constants must keep theirs.
    for i, tensor in enumerate(g.sg.tensors):
        new = shapes.get(i)
        cur = [int(d) for d in tensor.shape] if tensor.shape is not None \
            else []

        if new is None or new == cur:
            continue

        if g.is_const(i):
            raise ValueError(f"Constant tensor {tensor.name!r} would change "
                             f"shape {cur} -> {new}.")

        tensor.shape = np.asarray(new, np.int32)

        if tensor.shapeSignature is not None and len(tensor.shapeSignature):
            sig = [int(d) for d in tensor.shapeSignature]
            tensor.shapeSignature = np.asarray(
                [d if d == -1 else n for d, n in zip(sig, new)], np.int32)

    # 2) The output is in input pixels: scale the last FC.
    fc = output_fc(g)
    scaled = []

    for slot in (1, 2):
        if slot < len(fc.inputs) and fc.inputs[slot] >= 0:
            t = fc.inputs[slot]

            if g.tensor(t).type != T.FLOAT32:
                raise ValueError("FC weights are not float32; change the "
                                 "resolution before quantizing.")

            g.write(t, g.read_float(t) * np.float32(scale), T.FLOAT32)
            scaled.append(t)

    info = {
        "old": old,
        "new": size,
        "scale": scale,
        "folded_fp16": folded,
        "fc_tensors": scaled,
        "final_hw": last_h,
    }
    return g.pack(), info


def verify_weights(src_bytes, dst_bytes, scale):
    """Constants identical except the output FC (= original * scale)."""
    a, b = Graph(src_bytes), Graph(dst_bytes)
    fold_weight_dequantize(a)
    a = Graph(a.pack())

    fc = output_fc(b)
    fc_inputs = {t for t in list(fc.inputs)[1:] if t >= 0}
    problems, compared = [], 0

    if len(a.sg.tensors) != len(b.sg.tensors):
        return [f"tensor count differs: {len(a.sg.tensors)} vs "
                f"{len(b.sg.tensors)}"], 0

    for i in range(len(a.sg.tensors)):
        if not a.is_const(i):
            continue

        ta, tb = a.tensor(i), b.tensor(i)
        raw_a = np.asarray(a.model.buffers[ta.buffer].data, np.uint8)
        raw_b = np.asarray(b.model.buffers[tb.buffer].data, np.uint8) \
            if b.is_const(i) else None
        compared += 1

        if raw_b is None:
            problems.append(f"{ta.name!r} is no longer constant")
        elif i in fc_inputs:
            wa, wb = a.read_float(i), b.read_float(i)
            if not np.allclose(wb, wa * np.float32(scale), rtol=1e-6,
                               atol=1e-7):
                problems.append(f"FC tensor {ta.name!r} is not the original"
                                f" x {scale:.6g}")
        elif raw_a.tobytes() != raw_b.tobytes():
            problems.append(f"{ta.name!r} changed")

    return problems, compared


def activation_summary(model_bytes):
    """Largest activation and a rough int8 peak (inputs + output of one op)."""
    g = Graph(model_bytes)
    consts = {i for i in range(len(g.sg.tensors)) if g.is_const(i)}

    def size(t):
        s = g.tensor(t).shape
        return int(np.prod(s)) if s is not None and len(s) else 0

    largest = max(size(t) for op in g.sg.operators for t in op.outputs)
    peak = max(sum(size(t) for t in set(op.inputs) | set(op.outputs)
                   if t >= 0 and t not in consts)
               for op in g.sg.operators)
    return largest, peak


def to_float_tflite(src, work):
    import convert_model

    dst = Path(work) / f"{src.stem}.tflite"
    print(f"Converting {src.name} to a float .tflite first...")
    convert_model.convert(src, "tflite", dst, work)

    if ce.check(src, dst, accuracy=True).alarms:
        sys.exit("The conversion to .tflite raised alarms; stopping.")

    return dst


def main():
    parser = argparse.ArgumentParser(
        description="Change a float model's input resolution.")
    parser.add_argument("model", type=Path,
                        help="Float model (.tflite, or .pt / .onnx)")
    parser.add_argument("size", type=int,
                        help="New input size S (the input becomes S x S)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .tflite (default: models/tflite/"
                             "<name>_<S>x<S>.tflite)")
    parser.add_argument("--pt", action="store_true",
                        help="Also convert the result to .pt (for "
                             "fine-tuning) and check it.")
    parser.add_argument("--validation-root", type=Path,
                        default=ce.VALIDATION_ROOT)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N validation images.")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src = args.model.resolve()

    if not src.is_file():
        sys.exit(f"Model not found: {src}")

    if args.size < 32:
        sys.exit("Size must be at least 32.")

    stem = re.sub(r"_\d+x\d+$", "", src.stem)
    dst = (args.output or MODELS / "tflite" /
           f"{stem}_{args.size}x{args.size}.tflite").resolve()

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
            keep = dst.with_name(f"{stem}.tflite")
            if not keep.exists():
                shutil.copy2(float_path, keep)
                print(f"Float .tflite of the input kept at {keep}")
        else:
            sys.exit(f"Unsupported input type: {suffix}")

        src_bytes = float_path.read_bytes()

        try:
            new_bytes, info = change_resolution(src_bytes, args.size)
        except ValueError as exc:
            sys.exit(f"Cannot change the resolution: {exc}")

        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(new_bytes)

        old, new = info["old"], info["new"]
        stride = old // info["final_hw"] if info["final_hw"] else None
        largest_a, peak_a = activation_summary(src_bytes)
        largest_b, peak_b = activation_summary(new_bytes)

        print("\n========== Resolution change ==========")
        print(f"  input {old}x{old} -> {new}x{new}")
        print(f"  output FC weights and bias x {info['scale']:.6g} "
              f"(outputs are in input pixels)")
        if info["folded_fp16"]:
            print(f"  FP16 weights folded to float32: {info['folded_fp16']}")
        if stride:
            final = -(-new // stride)
            print(f"  network stride {stride}: last feature map "
                  f"{info['final_hw']}x{info['final_hw']} -> {final}x{final}")
            if new % stride:
                print(f"  [warn]  {new} is not a multiple of {stride}: "
                      "SAME padding becomes uneven and feature maps no "
                      "longer line up with the training resolution.")
        print(f"  largest activation: {largest_a:,} -> {largest_b:,} values")
        print(f"  rough peak (inputs + output of one op, int8 bytes): "
              f"{peak_a / 1024:.0f} KiB -> {peak_b / 1024:.0f} KiB "
              "(the TFLM arena also holds residual tensors; measure on "
              "the ESP)")
        print(f"Wrote {dst}")

        print("\n========== Weights ==========")
        problems, compared = verify_weights(src_bytes, new_bytes,
                                            info["scale"])
        if problems:
            for p in problems[:10]:
                print(f"  [ALARM] {p}")
        else:
            print(f"  [ok]    all {compared} constant tensors identical, "
                  f"except the output FC = original x {info['scale']:.6g}")

        accuracy = not args.skip_accuracy
        folder = Path(args.validation_root) / f"{new}x{new}"

        if accuracy and not folder.is_dir():
            print(f"\n  [warn]  no validation set at {folder}; skipping the "
                  "accuracy comparison (make one with "
                  "dataset_preprocessing/make_resolutions.py)")
            accuracy = False

        print("\nChecking the resized model against the input model...\n")
        report = ce.check(float_path, dst, accuracy=accuracy,
                          tolerance=None, validation_root=args.validation_root,
                          limit=args.limit, allow_resize=True)

    alarms = len(problems) + len(report.alarms)

    if args.pt and not alarms:
        import convert_model

        pt_dst = MODELS / "pytorch" / f"{dst.stem}.pt"
        if pt_dst.exists() and not args.overwrite:
            sys.exit(f"{pt_dst} already exists. Use --overwrite.")
        pt_dst.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nConverting to .pt: {pt_dst}")
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work) / pt_dst.name
            try:
                convert_model.convert(dst, "pt", tmp, work)
            except Exception as exc:
                sys.exit(f"Conversion to .pt failed (the .tflite is fine): "
                         f"{exc}")
            shutil.copy2(tmp, pt_dst)

        alarms += len(ce.check(dst, pt_dst,
                               accuracy=accuracy,
                               validation_root=args.validation_root,
                               limit=args.limit).alarms)

    if alarms:
        print(f"\nRESOLUTION CHANGE RAISED {alarms} ALARM(S). Output kept "
              f"for inspection: {dst}")
        sys.exit(1)

    print(f"\nResolution change verified: {dst}\n"
          "Accuracy is before fine-tuning; run the recovery fine-tune next.")


if __name__ == "__main__":
    main()
