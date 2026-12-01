#!/usr/bin/env python3

"""
Prune a MediaPipe hand-landmark TFLite model to expose only image-space X/Y
coordinates for its 21 landmarks.

Original Identity:
    [1, 63] or [1, 21, 3]

New Identity:
    [1, 42] or [1, 21, 2]

Coordinate order:
    x0, y0, x1, y1, ..., x20, y20

The script:
1. Finds the original Identity output.
2. Adds a GATHER operation to select X and Y.
3. Makes the resulting 42-value tensor the public Identity output.
4. Prunes operators that do not contribute to that output.
5. Folds constant FP16 -> FP32 DEQUANTIZE operations.
6. Prunes again.
7. Compacts the model: removes unused tensors and buffers (this is what
   actually shrinks the file; pruning operators alone does not).
8. Verifies that no DEQUANTIZE operators remain.
9. Tests the serialized model using the TFLite interpreter.
10. Compares the new output against the matching X/Y values of the
    original model on a random input.

Usage:
    python prune_benchmark_model.py input.tflite output.tflite

Inspect the original graph:
    python prune_benchmark_model.py input.tflite --list
"""

import argparse
import copy
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema


# ---------------------------------------------------------------------
# TFLite constants
# ---------------------------------------------------------------------

DEQUANTIZE = 6
GATHER = 36

FLOAT32 = 0
FLOAT16 = 1
INT32 = 2


# ---------------------------------------------------------------------
# Schema compatibility helpers
# ---------------------------------------------------------------------


def get_field(obj, upper, lower):
    """Support snake_case, camelCase, and UpperCamelCase schema fields."""

    camel = lower.split("_")[0] + "".join(
        part.capitalize() for part in lower.split("_")[1:]
    )

    for name in (lower, camel, upper):
        if hasattr(obj, name):
            return getattr(obj, name)

    raise AttributeError(
        f"{type(obj).__name__} has none of these fields: "
        f"{lower}, {camel}, {upper}"
    )


def set_field(obj, upper, lower, value):
    """Set a schema field regardless of generated naming convention."""

    camel = lower.split("_")[0] + "".join(
        part.capitalize() for part in lower.split("_")[1:]
    )

    for name in (lower, camel, upper):
        if hasattr(obj, name):
            setattr(obj, name, value)
            return

    raise AttributeError(
        f"{type(obj).__name__} has none of these fields: "
        f"{lower}, {camel}, {upper}"
    )


def as_list(value):
    """
    Safely convert schema arrays or NumPy arrays to Python lists.

    Never use `value or []` with a NumPy array, because NumPy arrays
    cannot be evaluated as a single Boolean.
    """
    if value is None:
        return []

    if isinstance(value, np.ndarray):
        return value.tolist()

    return list(value)


def decode_name(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return str(value)


def subgraphs(model):
    return get_field(model, "Subgraphs", "subgraphs")


def tensors(sg):
    return get_field(sg, "Tensors", "tensors")


def operators(sg):
    return get_field(sg, "Operators", "operators")


def outputs(sg):
    return get_field(sg, "Outputs", "outputs")


def buffers(model):
    return get_field(model, "Buffers", "buffers")


def operator_codes(model):
    return get_field(model, "OperatorCodes", "operator_codes")


def tensor_name(t):
    return get_field(t, "Name", "name")


def tensor_shape(t):
    return get_field(t, "Shape", "shape")


def tensor_shape_list(t):
    return as_list(tensor_shape(t))


def tensor_type(t):
    return get_field(t, "Type", "type")


def tensor_buffer(t):
    return get_field(t, "Buffer", "buffer")


def op_inputs(op):
    return get_field(op, "Inputs", "inputs")


def op_outputs(op):
    return get_field(op, "Outputs", "outputs")


def op_opcode_index(op):
    return get_field(op, "OpcodeIndex", "opcode_index")


def opcode_builtin_code(opcode):
    return get_field(opcode, "BuiltinCode", "builtin_code")


def buffer_data(buf):
    return get_field(buf, "Data", "data")


def set_buffer_data(buf, value):
    set_field(buf, "Data", "data", value)


def set_tensor_name(t, value):
    set_field(t, "Name", "name", value)


def set_tensor_shape(t, value):
    set_field(t, "Shape", "shape", value)


def set_tensor_type(t, value):
    set_field(t, "Type", "type", value)


def set_tensor_buffer(t, value):
    set_field(t, "Buffer", "buffer", value)


# ---------------------------------------------------------------------
# Opcode helpers
# ---------------------------------------------------------------------

def builtin_code(model, op):
    opcode_index = int(op_opcode_index(op))
    opcode = operator_codes(model)[opcode_index]

    return int(opcode_builtin_code(opcode))


# ---------------------------------------------------------------------
# Graph inspection
# ---------------------------------------------------------------------

def output_name_map(model):
    sg = subgraphs(model)[0]
    ts = tensors(sg)

    result = {}

    for idx in outputs(sg):
        idx = int(idx)
        result[decode_name(tensor_name(ts[idx]))] = idx

    return result


def list_dequantize_ops(model):
    sg = subgraphs(model)

    if len(sg) != 1:
        raise ValueError("Expected exactly one subgraph.")

    sg = sg[0]

    result = []

    for i, op in enumerate(operators(sg)):
        if builtin_code(model, op) == DEQUANTIZE:
            result.append(
                (
                    i,
                    as_list(op_inputs(op)),
                    as_list(op_outputs(op))
                )
            )

    return result


def print_graph(model):
    sg = subgraphs(model)[0]
    ts = tensors(sg)

    print("Subgraph outputs:")

    for idx in outputs(sg):
        idx = int(idx)
        t = ts[idx]

        print(
            f"  index={idx:4d} "
            f"name={decode_name(tensor_name(t))!r} "
            f"shape={tensor_shape_list(t)} "
            f"type={tensor_type(t)}"
        )

    print("\nAll operators:")

    for i, op in enumerate(operators(sg)):
        code = builtin_code(model, op)

        print(
            f"  op#{i:4d} "
            f"builtin_code={code:3d} "
            f"inputs={as_list(op_inputs(op))} "
            f"outputs={as_list(op_outputs(op))}"
        )

    dequantize = list_dequantize_ops(model)

    print(f"\nDEQUANTIZE operators: {len(dequantize)}")

    for i, ins, outs in dequantize:
        print(f"  op#{i}: inputs={ins}, outputs={outs}")


def select_output(model, requested_name):
    available = output_name_map(model)

    if requested_name not in available:
        print(f"ERROR: output {requested_name!r} not found.")
        print("Available outputs:")

        sg = subgraphs(model)[0]
        ts = tensors(sg)

        for name, idx in available.items():
            print(
                f"  {name!r}: "
                f"shape={tensor_shape_list(ts[idx])}, "
                f"index={idx}"
            )

        sys.exit(2)

    return available[requested_name]


# ---------------------------------------------------------------------
# Add XY GATHER output
# ---------------------------------------------------------------------

def add_xy_output(model, source_idx):
    sg = subgraphs(model)[0]
    ts = tensors(sg)

    source = ts[source_idx]
    source_shape = tensor_shape_list(source)

    source_count = int(
        np.prod(source_shape, dtype=np.int64)
    )

    if source_count != 63:
        raise ValueError(
            f"Expected 63 source values, got {source_count}. "
            f"Source shape: {source_shape}"
        )

    # For [1, 63], gather 42 flattened coordinates.
    if len(source_shape) == 2 and source_shape == [1, 63]:

        gather_axis = 1

        xy_indices = [
            3 * landmark + coordinate
            for landmark in range(21)
            for coordinate in (0, 1)
        ]

        output_shape = [1, 42]

    # For [63], gather 42 flattened coordinates.
    elif len(source_shape) == 1 and source_shape == [63]:

        gather_axis = 0

        xy_indices = [
            3 * landmark + coordinate
            for landmark in range(21)
            for coordinate in (0, 1)
        ]

        output_shape = [42]

    # For [1, 21, 3], gather X/Y along the final dimension.
    elif len(source_shape) == 3 and source_shape == [1, 21, 3]:

        gather_axis = 2

        xy_indices = [0, 1]

        output_shape = [1, 21, 2]

    else:
        raise ValueError(
            "Unsupported Identity shape. Expected [1, 63], [63], "
            f"or [1, 21, 3], got {source_shape}."
        )

    # -------------------------------------------------------------
    # Create constant index tensor
    # -------------------------------------------------------------

    index_buffer = schema.BufferT()

    index_bytes = np.asarray(
        xy_indices,
        dtype="<i4"
    ).tobytes()

    set_buffer_data(index_buffer, list(index_bytes))

    buffers(model).append(index_buffer)

    index_buffer_idx = len(buffers(model)) - 1

    index_tensor = schema.TensorT()

    set_tensor_shape(index_tensor, [len(xy_indices)])
    set_tensor_type(index_tensor, INT32)
    set_tensor_buffer(index_tensor, index_buffer_idx)
    set_tensor_name(index_tensor, b"Identity_xy_indices")

    tensors(sg).append(index_tensor)

    index_tensor_idx = len(tensors(sg)) - 1

    # -------------------------------------------------------------
    # Create new public output tensor
    # -------------------------------------------------------------

    output_tensor = schema.TensorT()

    set_tensor_shape(output_tensor, output_shape)
    set_tensor_type(output_tensor, tensor_type(source))
    set_tensor_buffer(output_tensor, 0)
    set_tensor_name(output_tensor, b"Identity")

    tensors(sg).append(output_tensor)

    output_tensor_idx = len(tensors(sg)) - 1

    # Rename original output tensor so the new output owns Identity.
    set_tensor_name(source, b"Identity_internal")

    # -------------------------------------------------------------
    # Find or create GATHER opcode
    # -------------------------------------------------------------

    gather_opcode_index = None

    for i, opcode in enumerate(operator_codes(model)):
        if int(opcode_builtin_code(opcode)) == GATHER:
            gather_opcode_index = i
            break

    if gather_opcode_index is None:

        opcode = schema.OperatorCodeT()

        set_field(
            opcode,
            "BuiltinCode",
            "builtin_code",
            GATHER
        )

        set_field(
            opcode,
            "DeprecatedBuiltinCode",
            "deprecated_builtin_code",
            GATHER
        )

        set_field(
            opcode,
            "Version",
            "version",
            1
        )

        operator_codes(model).append(opcode)

        gather_opcode_index = len(operator_codes(model)) - 1

    # -------------------------------------------------------------
    # Create GATHER options
    # -------------------------------------------------------------

    gather_options = schema.GatherOptionsT()

    set_field(
        gather_options,
        "Axis",
        "axis",
        gather_axis
    )

    set_field(
        gather_options,
        "BatchDims",
        "batch_dims",
        0
    )

    # -------------------------------------------------------------
    # Create GATHER operator
    # -------------------------------------------------------------

    gather_op = schema.OperatorT()

    set_field(
        gather_op,
        "OpcodeIndex",
        "opcode_index",
        gather_opcode_index
    )

    set_field(
        gather_op,
        "Inputs",
        "inputs",
        [
            int(source_idx),
            int(index_tensor_idx)
        ]
    )

    set_field(
        gather_op,
        "Outputs",
        "outputs",
        [int(output_tensor_idx)]
    )

    set_field(
        gather_op,
        "BuiltinOptionsType",
        "builtin_options_type",
        schema.BuiltinOptions.GatherOptions
    )

    set_field(
        gather_op,
        "BuiltinOptions",
        "builtin_options",
        gather_options
    )

    operators(sg).append(gather_op)

    # Replace public subgraph outputs.
    set_field(
        sg,
        "Outputs",
        "outputs",
        [output_tensor_idx]
    )

    print("\nAdded GATHER output:")
    print(f"  Source tensor index: {source_idx}")
    print(f"  Index tensor index: {index_tensor_idx}")
    print(f"  Output tensor index: {output_tensor_idx}")
    print(f"  Gather axis: {gather_axis}")
    print(f"  Output shape: {output_shape}")
    print(f"  Selected indices: {xy_indices}")

    return output_tensor_idx


# ---------------------------------------------------------------------
# Prune unused operators
# ---------------------------------------------------------------------

def prune_to_outputs(model, kept_outputs):
    sg = subgraphs(model)[0]

    ops = operators(sg)

    # Map each produced tensor to its producer operator.
    producers = {}

    for op_i, op in enumerate(ops):
        for out_idx in as_list(op_outputs(op)):

            out_idx = int(out_idx)

            if out_idx >= 0:
                producers[out_idx] = op_i

    live_ops = set()
    visited_tensors = set()

    stack = [
        int(x)
        for x in kept_outputs
    ]

    # Walk backward from requested outputs.
    while stack:

        tensor_idx = stack.pop()

        if tensor_idx < 0:
            continue

        if tensor_idx in visited_tensors:
            continue

        visited_tensors.add(tensor_idx)

        producer_i = producers.get(tensor_idx)

        if producer_i is None:
            continue

        if producer_i in live_ops:
            continue

        live_ops.add(producer_i)

        for input_idx in as_list(op_inputs(ops[producer_i])):

            input_idx = int(input_idx)

            if input_idx >= 0:
                stack.append(input_idx)

    before = len(ops)

    kept_ops = [
        op
        for i, op in enumerate(ops)
        if i in live_ops
    ]

    set_field(
        sg,
        "Operators",
        "operators",
        kept_ops
    )

    set_field(
        sg,
        "Outputs",
        "outputs",
        [int(x) for x in kept_outputs]
    )

    return before, len(kept_ops)


# ---------------------------------------------------------------------
# Fold constant FP16 -> FP32 DEQUANTIZE operators
# ---------------------------------------------------------------------

def fold_fp16_dequantize(model):
    """
    Replace constant FP16 -> FP32 DEQUANTIZE operations with FP32 constants.

    A separate tensor and buffer are created so the original FP16 tensor
    remains unchanged for any other consumers.
    """

    sg = subgraphs(model)[0]

    folded = 0
    retained = 0

    original_ops = list(operators(sg))
    new_ops = []

    for op in original_ops:

        if builtin_code(model, op) != DEQUANTIZE:
            new_ops.append(op)
            continue

        inputs = as_list(op_inputs(op))
        op_outs = as_list(op_outputs(op))

        if (
            len(inputs) != 1
            or len(op_outs) != 1
            or int(inputs[0]) < 0
            or int(op_outs[0]) < 0
        ):
            new_ops.append(op)
            retained += 1
            continue

        in_idx = int(inputs[0])
        out_idx = int(op_outs[0])

        ts = tensors(sg)

        in_tensor = ts[in_idx]
        out_tensor = ts[out_idx]

        # Only fold FP16 -> FP32 conversions.
        if (
            int(tensor_type(in_tensor)) != FLOAT16
            or int(tensor_type(out_tensor)) != FLOAT32
        ):
            new_ops.append(op)
            retained += 1
            continue

        in_buffer_idx = int(tensor_buffer(in_tensor))

        raw_data = buffer_data(
            buffers(model)[in_buffer_idx]
        )

        raw = bytes(as_list(raw_data))

        # A constant tensor must have stored data.
        if not raw:
            new_ops.append(op)
            retained += 1
            continue

        input_shape = tensor_shape_list(in_tensor)

        expected_values = int(
            np.prod(input_shape, dtype=np.int64)
        )

        if len(raw) != expected_values * 2:
            new_ops.append(op)
            retained += 1
            continue

        # Convert stored FP16 values to FP32.
        fp32_values = np.frombuffer(
            raw,
            dtype="<f2"
        ).astype("<f4")

        fp32_bytes = fp32_values.tobytes()

        # Create a new buffer.
        new_buffer = schema.BufferT()

        set_buffer_data(
            new_buffer,
            list(fp32_bytes)
        )

        buffers(model).append(new_buffer)

        new_buffer_idx = len(buffers(model)) - 1

        # Create a copy of the original tensor.
        new_tensor = copy.deepcopy(in_tensor)

        set_tensor_type(new_tensor, FLOAT32)
        set_tensor_buffer(new_tensor, new_buffer_idx)

        set_tensor_name(
            new_tensor,
            (
                decode_name(tensor_name(in_tensor))
                + "_fp32_constant"
            ).encode("utf-8")
        )

        tensors(sg).append(new_tensor)

        new_tensor_idx = len(tensors(sg)) - 1

        # Redirect consumers of the DEQUANTIZE output to the new
        # FP32 constant tensor.
        for other_op in original_ops:

            if other_op is op:
                continue

            old_inputs = as_list(op_inputs(other_op))

            if out_idx in [int(x) for x in old_inputs]:

                updated_inputs = [
                    new_tensor_idx if int(x) == out_idx else int(x)
                    for x in old_inputs
                ]

                set_field(
                    other_op,
                    "Inputs",
                    "inputs",
                    updated_inputs
                )

        # Also handle a DEQUANTIZE output that is a graph output.
        current_outputs = [
            int(x)
            for x in outputs(sg)
        ]

        if out_idx in current_outputs:

            updated_outputs = [
                new_tensor_idx if x == out_idx else x
                for x in current_outputs
            ]

            set_field(
                sg,
                "Outputs",
                "outputs",
                updated_outputs
            )

        # Do not retain this DEQUANTIZE operator.
        folded += 1

    set_field(
        sg,
        "Operators",
        "operators",
        new_ops
    )

    return folded, retained


# ---------------------------------------------------------------------
# Remove unused tensors and buffers
# ---------------------------------------------------------------------

def compact_model(model):
    """
    Drop tensors and buffers that no remaining operator or subgraph
    input/output references, then renumber every index.

    Without this step, operator pruning leaves all the old FP16 weight
    buffers in the file, and the new FP32 buffers are added on top.
    """

    sg = subgraphs(model)[0]
    ts = list(tensors(sg))

    sg_inputs = as_list(get_field(sg, "Inputs", "inputs"))
    sg_outputs = as_list(outputs(sg))

    used = set()

    for op in operators(sg):
        for i in as_list(op_inputs(op)) + as_list(op_outputs(op)):
            if int(i) >= 0:
                used.add(int(i))

    for i in sg_inputs + sg_outputs:
        if int(i) >= 0:
            used.add(int(i))

    keep = sorted(used)
    tensor_map = {old: new for new, old in enumerate(keep)}
    new_tensors = [ts[i] for i in keep]

    # Buffers: keep buffer 0 (empty sentinel), tensor buffers,
    # and any metadata buffers.
    metadata = as_list(getattr(model, "metadata", None))

    used_buffers = {0}
    used_buffers.update(int(tensor_buffer(t)) for t in new_tensors)

    for m in metadata:
        used_buffers.add(int(m.buffer))

    buffer_keep = sorted(used_buffers)
    buffer_map = {old: new for new, old in enumerate(buffer_keep)}
    old_buffers = list(buffers(model))

    before_bytes = sum(
        len(as_list(buffer_data(b))) for b in old_buffers
    )

    new_buffers = [old_buffers[i] for i in buffer_keep]

    after_bytes = sum(
        len(as_list(buffer_data(b))) for b in new_buffers
    )

    set_field(model, "Buffers", "buffers", new_buffers)

    for m in metadata:
        m.buffer = buffer_map[int(m.buffer)]

    for t in new_tensors:
        set_tensor_buffer(t, buffer_map[int(tensor_buffer(t))])

    def remap(indices):
        return [
            tensor_map[int(i)] if int(i) >= 0 else -1
            for i in as_list(indices)
        ]

    for op in operators(sg):
        set_field(op, "Inputs", "inputs", remap(op_inputs(op)))
        set_field(op, "Outputs", "outputs", remap(op_outputs(op)))

    set_field(sg, "Inputs", "inputs", remap(sg_inputs))
    set_field(sg, "Outputs", "outputs", remap(sg_outputs))
    set_field(sg, "Tensors", "tensors", new_tensors)

    # Signature defs refer to old tensor indices/names; drop them.
    if getattr(model, "signatureDefs", None):
        model.signatureDefs = None

    return {
        "tensors_before": len(ts),
        "tensors_after": len(new_tensors),
        "buffers_before": len(old_buffers),
        "buffers_after": len(new_buffers),
        "buffer_bytes_before": before_bytes,
        "buffer_bytes_after": after_bytes,
    }


# ---------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------

def pack_model(model):
    import flatbuffers

    builder = flatbuffers.Builder(0)

    model_offset = model.Pack(builder)

    builder.Finish(
        model_offset,
        file_identifier=b"TFL3"
    )

    return bytes(builder.Output())


def parse_model(flatbuffer):
    root = schema.Model.GetRootAsModel(
        flatbuffer,
        0
    )

    model = schema.ModelT.InitFromObj(root)

    if len(subgraphs(model)) != 1:
        raise ValueError(
            "This script supports models with exactly one subgraph."
        )

    return model


# ---------------------------------------------------------------------
# TFLite interpreter verification
# ---------------------------------------------------------------------

def verify_interpreter(model_bytes):
    print("\nTesting serialized model with TFLite interpreter...")

    interpreter = tf.lite.Interpreter(
        model_content=model_bytes
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("\nInterpreter inputs:")

    for item in input_details:
        print(
            f"  name={item['name']!r}, "
            f"shape={item['shape'].tolist()}, "
            f"dtype={item['dtype']}"
        )

    print("\nInterpreter outputs:")

    for item in output_details:
        print(
            f"  name={item['name']!r}, "
            f"shape={item['shape'].tolist()}, "
            f"dtype={item['dtype']}"
        )

    if len(output_details) != 1:
        raise RuntimeError(
            f"Expected exactly one output, found {len(output_details)}."
        )

    output_shape = output_details[0]["shape"]

    output_values = int(
        np.prod(output_shape, dtype=np.int64)
    )

    if output_values != 42:
        raise RuntimeError(
            f"Expected 42 output values, found {output_values}."
        )

    print("\nInterpreter verification passed.")


# ---------------------------------------------------------------------
# Numerical comparison against the original model
# ---------------------------------------------------------------------

def compare_with_original(original_bytes, new_bytes, source_name):
    print("\nComparing against original model on a random input...")

    orig = tf.lite.Interpreter(model_content=original_bytes)
    new = tf.lite.Interpreter(model_content=new_bytes)

    orig.allocate_tensors()
    new.allocate_tensors()

    in_o = orig.get_input_details()[0]
    in_n = new.get_input_details()[0]

    if in_o["dtype"] != np.float32 or in_n["dtype"] != np.float32:
        print("  Skipped: input is not float32.")
        return

    rng = np.random.default_rng(0)
    x = rng.random(in_o["shape"]).astype(np.float32)

    orig.set_tensor(in_o["index"], x)
    new.set_tensor(in_n["index"], x)

    orig.invoke()
    new.invoke()

    orig_out = None

    for item in orig.get_output_details():
        if item["name"] == source_name:
            orig_out = orig.get_tensor(item["index"])

    if orig_out is None:
        print(f"  Skipped: original output {source_name!r} not found.")
        return

    flat = orig_out.reshape(-1)

    if flat.size == 63:
        expected = flat.reshape(21, 3)[:, :2].reshape(-1)
    else:
        expected = orig_out[..., :2].reshape(-1)

    actual = new.get_tensor(new.get_output_details()[0]["index"]).reshape(-1)

    max_diff = float(np.max(np.abs(expected - actual)))

    print(f"  Max absolute difference: {max_diff:.6g}")

    if max_diff > 1e-3:
        print(
            "  WARNING: difference is larger than expected. "
            "FP16 -> FP32 should change results only very slightly."
        )
    else:
        print("  Outputs match.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Prune a MediaPipe hand-landmark model to expose "
            "only image-space X/Y coordinates."
        )
    )

    parser.add_argument(
        "input",
        help="Input .tflite model"
    )

    parser.add_argument(
        "output",
        nargs="?",
        help="Output .tflite model"
    )

    parser.add_argument(
        "--keep",
        default="Identity",
        help="Original output tensor name (default: Identity)"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="Print graph information without modifying the model"
    )

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"Input file not found: {args.input}")

    print(f"Loading: {args.input}")

    with open(args.input, "rb") as f:
        original_bytes = f.read()

    model = parse_model(original_bytes)

    print("\nOriginal model:")
    print_graph(model)

    if args.list:
        return

    if not args.output:
        sys.exit("Please provide an output filename.")

    # -------------------------------------------------------------
    # Find original Identity output
    # -------------------------------------------------------------

    source_idx = select_output(
        model,
        args.keep
    )

    # -------------------------------------------------------------
    # Add X/Y GATHER output
    # -------------------------------------------------------------

    try:
        xy_output_idx = add_xy_output(
            model,
            source_idx
        )

    except ValueError as exc:
        sys.exit(f"\nERROR: {exc}")

    # -------------------------------------------------------------
    # First pruning pass
    # -------------------------------------------------------------

    before_ops, after_prune = prune_to_outputs(
        model,
        [xy_output_idx]
    )

    print("\nInitial pruning:")
    print(f"  Operators before pruning: {before_ops}")
    print(f"  Operators retained: {after_prune}")

    # -------------------------------------------------------------
    # Fold constant DEQUANTIZE operators
    # -------------------------------------------------------------

    folded, retained = fold_fp16_dequantize(model)

    print("\nDEQUANTIZE folding:")
    print(f"  Constant FP16 operators folded: {folded}")
    print(f"  Operators not foldable: {retained}")

    # -------------------------------------------------------------
    # Second pruning pass
    # -------------------------------------------------------------

    before_second_prune, final_op_count = prune_to_outputs(
        model,
        [xy_output_idx]
    )

    print("\nFinal pruning:")
    print(f"  Operators before second pruning: {before_second_prune}")
    print(f"  Final operators: {final_op_count}")

    # -------------------------------------------------------------
    # Remove unused tensors and buffers
    # -------------------------------------------------------------

    stats = compact_model(model)

    print("\nCompaction:")
    print(
        f"  Tensors: {stats['tensors_before']} -> "
        f"{stats['tensors_after']}"
    )
    print(
        f"  Buffers: {stats['buffers_before']} -> "
        f"{stats['buffers_after']}"
    )
    print(
        f"  Buffer data: "
        f"{stats['buffer_bytes_before'] / (1024 * 1024):.2f} MiB -> "
        f"{stats['buffer_bytes_after'] / (1024 * 1024):.2f} MiB"
    )

    # -------------------------------------------------------------
    # Check graph for remaining DEQUANTIZE operators
    # -------------------------------------------------------------

    remaining_dequantize = list_dequantize_ops(model)

    if remaining_dequantize:

        print("\nERROR: DEQUANTIZE operators remain.")

        for i, ins, outs in remaining_dequantize:
            print(
                f"  op#{i}: "
                f"inputs={ins}, outputs={outs}"
            )

        sys.exit(
            "Output not written because DEQUANTIZE operators remain."
        )

    # -------------------------------------------------------------
    # Serialize model
    # -------------------------------------------------------------

    output_bytes = pack_model(model)

    # Parse the serialized bytes again.
    verified_model = parse_model(output_bytes)

    verified_outputs = output_name_map(verified_model)

    if "Identity" not in verified_outputs:
        sys.exit(
            "Verification failed: Identity output is missing."
        )

    verified_sg = subgraphs(verified_model)[0]

    final_tensor = tensors(verified_sg)[
        verified_outputs["Identity"]
    ]

    final_shape = tensor_shape_list(final_tensor)

    final_values = int(
        np.prod(final_shape, dtype=np.int64)
    )

    if final_values != 42:
        sys.exit(
            f"Verification failed: expected 42 values, "
            f"found {final_values}."
        )

    # Check serialized graph for DEQUANTIZE operators.
    verified_dequantize = list_dequantize_ops(
        verified_model
    )

    if verified_dequantize:
        sys.exit(
            "Verification failed: serialized model contains "
            "DEQUANTIZE operators."
        )

    # -------------------------------------------------------------
    # Verify actual TFLite interpreter can load the model
    # -------------------------------------------------------------

    try:
        verify_interpreter(output_bytes)

    except Exception as exc:
        sys.exit(
            "\nTFLite interpreter verification failed. "
            f"Output not written.\n{type(exc).__name__}: {exc}"
        )

    try:
        compare_with_original(original_bytes, output_bytes, args.keep)

    except Exception as exc:
        print(f"\nNumerical comparison could not run: {exc}")

    # -------------------------------------------------------------
    # Write final model
    # -------------------------------------------------------------

    with open(args.output, "wb") as f:
        f.write(output_bytes)

    print("\n" + "=" * 60)
    print("SUCCESS")
    print("=" * 60)

    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")

    print(f"\nPublic output: Identity")
    print(f"Output shape: {final_shape}")
    print(f"Output values: {final_values}")

    print("Coordinate order: x0,y0,x1,y1,...,x20,y20")

    print(f"\nFinal operator count: {final_op_count}")
    print(f"FP16 DEQUANTIZE operators folded: {folded}")
    print("Remaining DEQUANTIZE operators: 0")

    print(
        f"\nOriginal file size: "
        f"{len(original_bytes) / (1024 * 1024):.2f} MiB"
    )

    print(
        f"Output file size: "
        f"{len(output_bytes) / (1024 * 1024):.2f} MiB"
    )

    print("\nThe output model was serialized and loaded successfully.")
    print("Note: FP32 weights are ~2x the size of FP16 weights.")


if __name__ == "__main__":
    main()