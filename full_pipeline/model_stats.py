#!/usr/bin/env python3
"""
Size, parameter count and MACs of one or more .tflite models.

    python full_pipeline/model_stats.py models/tflite/benchmark_model_96x96_ft.tflite
    python full_pipeline/model_stats.py models/tflite/*.tflite
    python full_pipeline/model_stats.py model.tflite --layers     # per-layer table

Parameters: every element of the weight and bias tensors of CONV_2D,
DEPTHWISE_CONV_2D and FULLY_CONNECTED (works for float, FP16 and int8
models; FP16 weights behind DEQUANTIZE are counted once).

MACs (multiply-accumulates, one inference, batch 1):
    conv       out_H * out_W * C_out * kH * kW * C_in
    depthwise  out_H * out_W * C_out * kH * kW
    FC         C_out * C_in
Other ops (ADD, MEAN, activations, ...) are not MACs and are left out.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "conversion_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "full_pipeline" / "quantization"))

from quantize_model import Graph  # noqa: E402

WEIGHTED = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED")


def shape(g, t):
    return [int(d) for d in g.tensor(t).shape]


def stats(path):
    data = Path(path).read_bytes()
    g = Graph(data)
    T = g.schema.TensorType
    type_names = {v: k for k, v in vars(T).items() if not k.startswith("_")}
    layers = []

    for i, op in enumerate(g.sg.operators):
        name = g.op_name(op)
        if name not in WEIGHTED:
            continue
        w = shape(g, op.inputs[1])
        out = shape(g, op.outputs[0])
        params = int(np.prod(w))
        if len(op.inputs) > 2 and op.inputs[2] >= 0:
            params += int(np.prod(shape(g, op.inputs[2])))

        if name == "CONV_2D":                 # w [C_out, kH, kW, C_in]
            macs = out[1] * out[2] * w[0] * w[1] * w[2] * w[3]
            desc = f"conv {w[1]}x{w[2]} {w[3]}->{w[0]}"
        elif name == "DEPTHWISE_CONV_2D":     # w [1, kH, kW, C]
            macs = out[1] * out[2] * w[3] * w[1] * w[2]
            desc = f"dw {w[1]}x{w[2]} {w[3]}"
        else:                                 # w [C_out, C_in]
            macs = w[0] * w[1]
            desc = f"fc {w[1]}->{w[0]}"

        layers.append({"op": i, "desc": desc, "out": out, "params": params,
                       "macs": macs,
                       "dtype": type_names.get(g.tensor(op.inputs[1]).type,
                                               "?")})

    inp = shape(g, g.sg.inputs[0])
    return {"path": str(path), "file_bytes": len(data), "input": inp,
            "ops": len(g.sg.operators), "layers": layers,
            "params": sum(l["params"] for l in layers),
            "macs": sum(l["macs"] for l in layers),
            "weight_dtypes": sorted({l["dtype"] for l in layers})}


def main():
    p = argparse.ArgumentParser(description="Parameter count and MACs of "
                                            ".tflite models.")
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--layers", action="store_true",
                   help="Also print a per-layer table.")
    a = p.parse_args()

    for path in a.models:
        s = stats(path)
        print(f"\n{s['path']}")
        print(f"  input        {s['input']}")
        print(f"  file size    {s['file_bytes']:,} B "
              f"({s['file_bytes'] / 2**20:.2f} MiB)")
        print(f"  weights      {', '.join(s['weight_dtypes'])}")
        print(f"  ops          {s['ops']} ({len(s['layers'])} weighted)")
        print(f"  parameters   {s['params']:,}")
        print(f"  MACs         {s['macs']:,} ({s['macs'] / 1e6:.2f} M)")

        if a.layers:
            print(f"\n  {'op':>4}  {'layer':<22} {'output':<20} "
                  f"{'params':>10} {'MACs':>12}")
            for l in s["layers"]:
                print(f"  {l['op']:>4}  {l['desc']:<22} {str(l['out']):<20} "
                      f"{l['params']:>10,} {l['macs']:>12,}")


if __name__ == "__main__":
    main()
