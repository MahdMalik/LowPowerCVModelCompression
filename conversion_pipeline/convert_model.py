#!/usr/bin/env python3
"""
Convert a hand-landmark model between .tflite, .onnx and .pt, then check
the result against the input model with check_equivalence.py (structure
and validation-set accuracy).

Routes
    tflite -> onnx     tf2onnx
    onnx   -> tflite   onnx2tf
    onnx   -> pt       onnx2torch, saved with torch.export.save
    pt     -> onnx     torch.onnx.export
    tflite -> pt       tflite -> onnx -> pt
    pt     -> tflite   pt -> onnx -> tflite

Intermediate files go to a temporary folder. The final model is always
checked against the ORIGINAL input model, not an intermediate.

The .pt format is a torch.export ExportedProgram (torch.export.save): it
holds the graph and the input shape, and loads without the original
Python classes.

Output path
    Default: models/<tflite|onnx|pytorch>/<input name>.<ext>
    The input model is never overwritten.

Exit code: 0 if the conversion passed every check, 1 on any alarm (the
converted file is kept so it can be inspected).

Usage
    python convert_model.py ../models/tflite/benchmark_model.tflite onnx
    python convert_model.py model.onnx pt --output somewhere/model.pt
    python convert_model.py model.onnx tflite --skip-accuracy
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import check_equivalence as ce

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = REPO_ROOT / "models"

FORMAT_DIRS = {"tflite": "tflite", "onnx": "onnx", "pt": "pytorch"}
OPSET = 17


# ---------------------------------------------------------------------
# Single-step converters
# ---------------------------------------------------------------------

def run(cmd):
    print("  $ " + " ".join(str(c) for c in cmd))
    result = subprocess.run([str(c) for c in cmd], capture_output=True,
                            text=True, encoding="utf-8", errors="replace")

    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise RuntimeError(f"Command failed:\n{tail}")


def tflite_to_onnx(src, dst):
    run([sys.executable, "-m", "tf2onnx.convert", "--tflite", src,
         "--output", dst, "--opset", OPSET])


def onnx_to_tflite(src, dst, work):
    info = ce.load_onnx(src)
    out_dir = Path(work) / "onnx2tf_out"

    cmd = ["onnx2tf", "-i", src, "-o", out_dir]

    # onnx2tf assumes NCHW inputs and transposes them to NHWC. An input that
    # is already NHWC must be left alone, or it would be transposed wrongly.
    if info.layout == "NHWC":
        import onnx
        name = onnx.load(str(src)).graph.input[0].name
        cmd += ["-kat", name]

    run(cmd)

    produced = sorted(out_dir.glob("*_float32.tflite"))

    if len(produced) != 1:
        raise RuntimeError(f"onnx2tf wrote {[p.name for p in produced]}; "
                           "expected one *_float32.tflite.")

    shutil.copy2(produced[0], dst)


def onnx_to_pt(src, dst):
    import torch
    from onnx2torch import convert

    info = ce.load_onnx(src)
    module = convert(str(src)).eval()

    shape = (1, *info.input_hw, 3) if info.layout == "NHWC" \
        else (1, 3, *info.input_hw)
    example = torch.zeros(shape, dtype=torch.float32)

    program = torch.export.export(module, (example,))
    torch.export.save(program, str(dst))


def pt_to_onnx(src, dst):
    import torch

    info = ce.load_pt(src)
    program = torch.export.load(str(src))

    shape = (1, *info.input_hw, 3) if info.layout == "NHWC" \
        else (1, 3, *info.input_hw)
    example = torch.zeros(shape, dtype=torch.float32)

    torch.onnx.export(program.module(), (example,), str(dst),
                      input_names=["input"], output_names=["Identity"],
                      opset_version=OPSET, dynamo=False)


# ---------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------

def convert(src, dst_format, dst, work):
    src = Path(src)
    src_format = src.suffix.lower().lstrip(".")
    work = Path(work)

    if src_format == dst_format:
        raise ValueError("Input is already in that format.")

    def via_onnx(first, second):
        mid = work / f"{src.stem}.onnx"
        first(mid)
        second(mid)

    route = (src_format, dst_format)

    if route == ("tflite", "onnx"):
        tflite_to_onnx(src, dst)
    elif route == ("onnx", "tflite"):
        onnx_to_tflite(src, dst, work)
    elif route == ("onnx", "pt"):
        onnx_to_pt(src, dst)
    elif route == ("pt", "onnx"):
        pt_to_onnx(src, dst)
    elif route == ("tflite", "pt"):
        via_onnx(lambda mid: tflite_to_onnx(src, mid),
                 lambda mid: onnx_to_pt(mid, dst))
    elif route == ("pt", "tflite"):
        via_onnx(lambda mid: pt_to_onnx(src, mid),
                 lambda mid: onnx_to_tflite(mid, dst, work))
    else:
        raise ValueError(f"No route from {src_format} to {dst_format}.")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a model and verify it against the original."
    )
    parser.add_argument("model", type=Path,
                        help="Input model (.tflite / .onnx / .pt)")
    parser.add_argument("format", choices=sorted(FORMAT_DIRS),
                        help="Output format")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output file (default: models/<format>/"
                             "<input name>.<ext>)")
    parser.add_argument("--skip-accuracy", action="store_true",
                        help="Only check structure, not validation accuracy.")
    parser.add_argument("--mnae-tolerance", type=float, default=0.1,
                        help="Max allowed 2D MNAE difference in percentage "
                             "points (default 0.1).")
    parser.add_argument("--allow-extra", nargs="*", default=[],
                        help="Op kinds the converted model may add without "
                             "an alarm (e.g. transpose).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the output file if it exists.")
    args = parser.parse_args()

    src = args.model.resolve()

    if not src.is_file():
        sys.exit(f"Model not found: {src}")

    dst = (args.output or MODELS / FORMAT_DIRS[args.format]
           / f"{src.stem}.{args.format}").resolve()

    if dst == src:
        sys.exit("Output path is the input model; refusing to overwrite it.")

    if dst.exists() and not args.overwrite:
        sys.exit(f"{dst} already exists. Use --overwrite to replace it.")

    dst.parent.mkdir(parents=True, exist_ok=True)

    print(f"Converting {src.name} -> {args.format}")

    with tempfile.TemporaryDirectory() as work:
        tmp_dst = Path(work) / dst.name

        try:
            convert(src, args.format, tmp_dst, work)
        except Exception as exc:
            sys.exit(f"\nConversion failed: {exc}")

        shutil.copy2(tmp_dst, dst)

    print(f"Wrote {dst}\n")
    print("Checking the converted model against the original...\n")

    report = ce.check(src, dst, accuracy=not args.skip_accuracy,
                      tolerance=args.mnae_tolerance,
                      allowed_extra=set(args.allow_extra))

    if report.alarms:
        print(f"\nCONVERSION RAISED {len(report.alarms)} ALARM(S). "
              f"The output was kept for inspection: {dst}")
        sys.exit(1)

    print(f"\nConversion verified: {dst}")


if __name__ == "__main__":
    main()
