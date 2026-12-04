#!/usr/bin/env python3

"""
Check a .tflite model against TensorFlow Lite Micro's supported ops and
export it as a C array (replaces `xxd -i`) for ESP-IDF / Arduino.

Usage:
    python export_for_tflm.py model.tflite
        -> report only (op support, tensor types, size)

    python export_for_tflm.modpy model.tflite model_data.cc
        -> report, then write a single self-contained C++ file

    If the second argument is a directory (or ends in / or \\), the file
    is written there as model_data.cc.

Options:
    --name NAME       C symbol prefix (default: g_model -> g_model, g_model_len)
    --fetch-ops       Download the current op list from the tflite-micro
                      GitHub repo instead of using the built-in snapshot
    --force           Write the C files even if unsupported ops are found

Exit code is 1 if any op is unsupported (and --force was not given).
"""

import argparse
import os
import re
import sys
import urllib.request
from collections import Counter

from tensorflow.lite.python import schema_py_generated as schema


# ---------------------------------------------------------------------
# TFLM op list
# ---------------------------------------------------------------------

# Snapshot of the AddXxx() methods in tflite-micro's
# micro_mutable_op_resolver.h (taken 2026-12-01). Use --fetch-ops to
# refresh. Names are matched ignoring case and underscores, so the
# TFLite enum CONV_2D matches AddConv2D.
BUILTIN_SNAPSHOT = """
Abs Add AddN ArgMax ArgMin AssignVariable AveragePool2D BatchMatMul
BatchToSpaceNd BroadcastArgs BroadcastTo CallOnce Cast Ceil Concatenation
Conv2D Cos CumSum Decode DepthToSpace DepthwiseConv2D Dequantize
DetectionPostprocess Div DynamicUpdateSlice EmbeddingLookup Elu Equal Exp
ExpandDims Fill Floor FloorDiv FloorMod FullyConnected Gather GatherNd
Greater GreaterEqual HardSwish If Irfft L2Normalization L2Pool2D LeakyRelu
Less LessEqual Log LogicalAnd LogicalNot LogicalOr Logistic LogSoftmax
Maximum MaxPool2D MirrorPad Mean Minimum Mul Neg NotEqual Pack Pad PadV2
Prelu Quantize ReadVariable ReduceAll ReduceMax ReduceMin Relu Relu6
Reshape ResizeBilinear ResizeNearestNeighbor ReverseV2 Rfft Round Rsqrt
SelectV2 Shape Sin Slice Softmax SpaceToBatchNd SpaceToDepth Split SplitV
Squeeze Sqrt Square SquaredDifference StridedSlice Sub Sum Svdf Tanh
TransposeConv Transpose Unpack UnidirectionalSequenceLSTM VarHandle While
ZerosLike
""".split()

OP_LIST_URL = (
    "https://raw.githubusercontent.com/tensorflow/tflite-micro/main/"
    "tensorflow/lite/micro/micro_mutable_op_resolver.h"
)

# Add methods in the header that are TFLM-specific audio/custom helpers
# rather than TFLite builtins.
NOT_BUILTINS = {
    "Custom", "Builtin", "BasicClassifier", "CircularBuffer", "Delay",
    "Energy", "EthosU", "FftAutoScale", "FilterBank", "FilterBankLog",
    "FilterBankSquareRoot", "FilterBankSpectralSubtraction", "Framer",
    "OverlapAdd", "PCAN", "Stacker", "Window",
}


def fetch_tflm_ops():
    print(f"Fetching op list from {OP_LIST_URL}")

    with urllib.request.urlopen(OP_LIST_URL, timeout=30) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    names = re.findall(r"TfLiteStatus Add([A-Za-z0-9]+)\(", text)

    return sorted(set(names) - NOT_BUILTINS)


def norm(name):
    return name.replace("_", "").lower()


# ---------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------

def get_field(obj, upper, lower):
    camel = lower.split("_")[0] + "".join(
        p.capitalize() for p in lower.split("_")[1:]
    )

    for name in (lower, camel, upper):
        if hasattr(obj, name):
            return getattr(obj, name)

    raise AttributeError(f"{type(obj).__name__} has no {lower}/{camel}/{upper}")


def as_list(value):
    if value is None:
        return []

    try:
        return list(value)
    except TypeError:
        return []


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return "" if value is None else str(value)


def builtin_names():
    """Map BuiltinOperator numeric value -> enum name (e.g. 3 -> CONV_2D)."""
    result = {}

    for name in dir(schema.BuiltinOperator):
        if name.startswith("_"):
            continue

        value = getattr(schema.BuiltinOperator, name)

        if isinstance(value, int):
            result[value] = name

    return result


def tensor_type_names():
    result = {}

    for name in dir(schema.TensorType):
        if name.startswith("_"):
            continue

        value = getattr(schema.TensorType, name)

        if isinstance(value, int):
            result[value] = name

    return result


def parse_model(data):
    root = schema.Model.GetRootAsModel(data, 0)

    return schema.ModelT.InitFromObj(root)


# ---------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------

def analyze(model, tflm_ops):
    """Return (builtin_counts, custom_counts, tensor_type_counts)."""

    sgs = get_field(model, "Subgraphs", "subgraphs")
    codes = get_field(model, "OperatorCodes", "operator_codes")
    names = builtin_names()
    ttypes = tensor_type_names()

    builtin_counts = Counter()
    custom_counts = Counter()
    type_counts = Counter()

    for sg in sgs:
        for op in get_field(sg, "Operators", "operators"):
            opcode = codes[int(get_field(op, "OpcodeIndex", "opcode_index"))]

            code = int(get_field(opcode, "BuiltinCode", "builtin_code"))
            name = names.get(code, f"UNKNOWN_{code}")

            if name == "CUSTOM":
                custom = decode(get_field(opcode, "CustomCode", "custom_code"))
                custom_counts[custom or "<unnamed>"] += 1
            else:
                builtin_counts[name] += 1

        for t in get_field(sg, "Tensors", "tensors"):
            type_counts[ttypes.get(int(get_field(t, "Type", "type")), "?")] += 1

    return builtin_counts, custom_counts, type_counts


def report(model, data, tflm_ops):
    by_norm = {norm(n): n for n in tflm_ops}

    builtin_counts, custom_counts, type_counts = analyze(model, tflm_ops)

    unsupported = []

    print(f"\nModel size: {len(data) / (1024 * 1024):.2f} MiB "
          f"({len(data):,} bytes)")

    print("\nOperators used:")

    resolver_calls = []

    for name, count in sorted(builtin_counts.items()):
        match = by_norm.get(norm(name))

        if match:
            print(f"  [ok]          {name:<28} x{count}")
            resolver_calls.append(f"Add{match}")
        else:
            print(f"  [UNSUPPORTED] {name:<28} x{count}")
            unsupported.append(name)

    for name, count in sorted(custom_counts.items()):
        print(f"  [CUSTOM]      {name:<28} x{count}  "
              f"(needs your own TFLM kernel registered with AddCustom)")
        unsupported.append(f"custom:{name}")

    print("\nTensor types in graph:")

    for name, count in sorted(type_counts.items()):
        print(f"  {name:<10} x{count}")

    if type_counts.get("FLOAT16"):
        print("\n  NOTE: FLOAT16 tensors are present. TFLM kernels generally "
              "expect FLOAT32 or INT8, and\n  FLOAT16 is only handled through "
              "DEQUANTIZE. If a FLOAT16 tensor is unused by any op, it is "
              "harmless.")

    if resolver_calls:
        n = len(resolver_calls)

        print("\nSuggested resolver setup:")
        print(f"  static tflite::MicroMutableOpResolver<{n}> resolver;")

        for call in resolver_calls:
            print(f"  resolver.{call}();")

    return unsupported


# ---------------------------------------------------------------------
# C array export
# ---------------------------------------------------------------------

def write_c_file(data, out_path, name):
    if os.path.isdir(out_path) or out_path.endswith(("/", "\\")):
        out_path = os.path.join(out_path, "model_data.cpp")

    parent = os.path.dirname(out_path)

    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(out_path, "w") as f:
        f.write("// Generated by export_for_tflm.py. Do not edit.\n")
        f.write("//\n")
        f.write("// To use this model, declare the symbols where you need them:\n")
        f.write(f"//   extern const unsigned char {name}[];\n")
        f.write(f"//   extern const unsigned int {name}_len;\n")
        f.write(f"//   const tflite::Model* model = tflite::GetModel({name});\n\n")

        # Declare first so the symbols have external linkage; without
        # `extern`, const globals in C++ are private to this file.
        # 16-byte alignment is required by TFLite Micro.
        f.write(f"alignas(16) extern const unsigned char {name}[];\n")
        f.write(f"extern const unsigned int {name}_len;\n\n")

        f.write(f"alignas(16) const unsigned char {name}[] = {{\n")

        for i in range(0, len(data), 12):
            chunk = data[i:i + 12]
            f.write("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")

        f.write("};\n\n")
        f.write(f"const unsigned int {name}_len = {len(data)};\n")

    print(f"\nWrote {out_path}")
    print("\nIn your firmware, declare:")
    print(f"  extern const unsigned char {name}[];")
    print(f"  extern const unsigned int {name}_len;")
    print(f"and use tflite::GetModel({name}).")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Check TFLite Micro op support and export a C array."
    )

    parser.add_argument("input", help="Input .tflite model")
    parser.add_argument("output", nargs="?",
                        help="Output .cc file (or a directory)")
    parser.add_argument("--name", default="g_model",
                        help="C symbol name (default: g_model)")
    parser.add_argument("--fetch-ops", action="store_true",
                        help="Fetch the latest TFLM op list from GitHub")
    parser.add_argument("--force", action="store_true",
                        help="Write C files even if unsupported ops exist")

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"Input file not found: {args.input}")

    with open(args.input, "rb") as f:
        data = f.read()

    tflm_ops = BUILTIN_SNAPSHOT

    if args.fetch_ops:
        try:
            tflm_ops = fetch_tflm_ops()
            print(f"Fetched {len(tflm_ops)} supported ops.")
        except Exception as exc:
            print(f"Could not fetch op list ({exc}); using built-in snapshot.")

    model = parse_model(data)

    unsupported = report(model, data, tflm_ops)

    if unsupported:
        print("\nUnsupported: " + ", ".join(unsupported))
        print("These ops would make AllocateTensors() fail on the device.")

        if not args.force:
            print("Not writing C files (use --force to override).")
            sys.exit(1)
    else:
        print("\nAll operators are available in TFLite Micro.")

    print(
        "\nNote: this checks op names only. TFLM kernels can still reject "
        "particular data types,\nop versions or options, so the final "
        "confirmation is AllocateTensors() succeeding\non the target."
    )

    if args.output:
        write_c_file(data, args.output, args.name)


if __name__ == "__main__":
    main()
