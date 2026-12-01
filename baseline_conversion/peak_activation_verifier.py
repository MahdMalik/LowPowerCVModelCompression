#!/usr/bin/env python3
"""
Estimate peak live activation memory for a TFLite model on a desktop.

This is a graph-liveness estimate, NOT an exact TFLite Micro arena measurement:
- counts non-constant tensors while they are live
- excludes weights/constants and operator scratch buffers
- does not model TFLM alignment, allocator metadata, or all delegate/kernel workspaces

Usage:
    python estimate_tflite_memory.py path/to/model.tflite

Install:
    pip install tensorflow
"""
import argparse
import os
import sys

try:
    import tensorflow as tf
except ImportError:
    sys.exit("Missing TensorFlow. Install it with: pip install tensorflow")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path to .tflite model")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"File not found: {args.model}")

    interpreter = tf.lite.Interpreter(model_path=args.model)
    interpreter.allocate_tensors()

    tensor_details = interpreter.get_tensor_details()
    details = {int(t["index"]): t for t in tensor_details}
    ops = interpreter._get_ops_details()  # private API, but useful for graph inspection

    model_inputs = {int(x["index"]) for x in interpreter.get_input_details()}
    model_outputs = {int(x["index"]) for x in interpreter.get_output_details()}

    producers = {}
    consumers = {}
    for op_i, op in enumerate(ops):
        for t in op["outputs"]:
            t = int(t)
            if t >= 0:
                producers[t] = op_i
        for t in op["inputs"]:
            t = int(t)
            if t >= 0:
                consumers.setdefault(t, []).append(op_i)

    # A tensor not produced by an operator and not supplied as a model input
    # is generally a constant/weight tensor.
    constants = set(details) - set(producers) - model_inputs

    def tensor_nbytes(t):
        d = details.get(t)
        if d is None:
            return 0
        shape = d["shape"]
        if shape is None or any(int(x) < 0 for x in shape):
            return 0
        import math
        return math.prod(int(x) for x in shape) * d["dtype"]().itemsize

    # Build inclusive live intervals for non-constant tensors.
    # Model inputs are live from the start; operator outputs start at producer.
    intervals = {}
    for t in details:
        if t in constants:
            continue
        start = producers.get(t, -1)
        uses = consumers.get(t, [])
        end = max(uses) if uses else start
        if t in model_outputs:
            end = max(end, len(ops))  # keep graph outputs live through inference
        if t in model_inputs:
            start = -1
        intervals[t] = (start, end)

    peak_bytes = 0
    peak_op = None
    peak_tensors = []
    # Count tensors simultaneously needed while each operator executes.
    for op_i in range(len(ops)):
        live = [
            t for t, (start, end) in intervals.items()
            if start <= op_i <= end and tensor_nbytes(t) > 0
        ]
        total = sum(tensor_nbytes(t) for t in live)
        if total > peak_bytes:
            peak_bytes, peak_op, peak_tensors = total, op_i, live

    # Also account for models with no operators / input-output-only graphs.
    if not ops:
        live = list(intervals)
        peak_bytes = sum(tensor_nbytes(t) for t in live)
        peak_tensors = live

    # Estimate FP32-expanded constant storage by counting constants at FP16
    # as 4 bytes/value; other constant dtypes retain their native size.
    fp32_const_bytes = 0
    fp16_const_bytes = 0
    other_const_bytes = 0
    for t in constants:
        d = details[t]
        n = tensor_nbytes(t)
        if d["dtype"].__name__ == "float16":
            fp16_const_bytes += n
            fp32_const_bytes += n * 2
        else:
            other_const_bytes += n
            fp32_const_bytes += n

    model_file_bytes = os.path.getsize(args.model)

    def mib(n):
        return n / (1024 * 1024)

    print(f"\nModel: {args.model}")
    print(f"File size:                         {mib(model_file_bytes):8.2f} MiB")
    print(f"Estimated FP32 constant storage:   {mib(fp32_const_bytes):8.2f} MiB")
    print(f"  FP16 constants in file:          {mib(fp16_const_bytes):8.2f} MiB")
    print(f"  Other constants:                 {mib(other_const_bytes):8.2f} MiB")
    print(f"\nEstimated peak live activations:   {mib(peak_bytes):8.2f} MiB")
    if peak_op is not None:
        print(f"Peak occurs around operator #{peak_op}: {ops[peak_op]['op_name']}")
    print(f"Live tensors at peak: {len(peak_tensors)}")

    print("\nLargest live tensors at estimated peak:")
    for t in sorted(peak_tensors, key=tensor_nbytes, reverse=True)[:15]:
        d = details[t]
        print(
            f"  tensor {t:4d} | {mib(tensor_nbytes(t)):7.3f} MiB"
            f" | {str(d['dtype']):12s} | shape={d['shape']} | {d['name']}"
        )

    print("\nIMPORTANT:")
    print("- This is a conservative graph-liveness estimate, not exact peak RAM.")
    print("- It excludes operator scratch buffers and TFLite Micro runtime overhead.")
    print("- It may overcount because a runtime can reuse buffers with compatible lifetimes.")
    print("- For the actual ESP-IDF/TFLM number, use RecordingMicroInterpreter on target.")


if __name__ == "__main__":
    main()
