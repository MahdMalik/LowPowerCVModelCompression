#!/usr/bin/env python3
"""Convert hand_landmark_*.tflite to a PyTorch/TorchScript model and verify it.

Run this on your OWN PC (not on the shared Jetson). Pipeline:
    .tflite --(tf2onnx or tflite2onnx)--> .onnx --(onnx2torch)--> nn.Module
            --(wrapper: NCHW input, canonical output order)--> TorchScript .pt
            [--export-onnx: also a clean NCHW .onnx from the wrapper, e.g. for TensorRT]

The converted model takes a float32 1x3x224x224 RGB tensor in [0,1] (NCHW) and returns
(landmarks, presence, handedness, world) -- same four outputs as the TFLite model.

Verification (required before you use the .pt as a baseline): the TFLite model and the
converted model are run on the same FreiHAND images; the script reports the max
difference of every output and the MNAE of both models.

    python3 convert_tflite.py --tflite hand_landmark_full.tflite \
        --data-dir FreiHAND_pub_v2_eval --out-dir converted

Needs (on the PC): tensorflow, tf2onnx, onnx, onnx2torch, torch, numpy, pillow.
Trace with torch <= the version on the board (2.8.x) so the .pt loads there.
"""
import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

import bench_hand as bh  # dataset loading, TFLite helpers and the metrics (no TFLite needed at import)

NAMES = ("landmarks", "presence", "handedness", "world")


def tflite_to_onnx(tflite, onnx_path, opset, converter):
    if converter == "tf2onnx":
        cmd = [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(tflite),
               "--output", str(onnx_path), "--opset", str(opset)]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    else:
        import tflite2onnx
        tflite2onnx.convert(str(tflite), str(onnx_path))


def onnx_io(onnx_path):
    import onnx
    m = onnx.load(str(onnx_path))
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    ins = [(i.name, dims(i)) for i in m.graph.input]
    outs = [(o.name, dims(o)) for o in m.graph.output]
    return ins, outs


def map_onnx_outputs(outs, override):
    """Index of each canonical output in the ONNX output list."""
    if override:
        return dict(zip(NAMES, override))
    base = [n.split(":")[0] for n, _ in outs]
    want = {"landmarks": "Identity", "presence": "Identity_1", "handedness": "Identity_2", "world": "Identity_3"}
    if all(v in base for v in want.values()):
        return {k: base.index(v) for k, v in want.items()}
    print("!! ONNX output names not recognised; falling back to shape order -- check the report, "
          "or pass --out-map")
    size = lambda s: int(np.prod([max(d, 1) for d in s]))
    i63 = [i for i, (_, s) in enumerate(outs) if size(s) == 63]
    i1 = [i for i, (_, s) in enumerate(outs) if size(s) == 1]
    if len(i63) != 2 or len(i1) != 2:
        sys.exit(f"Expected two 63-element and two scalar ONNX outputs, got {outs}")
    return {"landmarks": i63[0], "world": i63[1], "presence": i1[0], "handedness": i1[1]}


def build_wrapper(gm, nhwc_input, out_map):
    import torch.nn as nn

    class HandLandmarkTorch(nn.Module):
        def __init__(self):
            super().__init__()
            self.gm = gm
            self.nhwc = nhwc_input
            self.order = [out_map[n] for n in NAMES]

        def forward(self, x):  # x: (1,3,224,224) float32 RGB in [0,1]
            if self.nhwc:
                x = x.permute(0, 2, 3, 1).contiguous()
            out = self.gm(x)
            if not isinstance(out, (tuple, list)):
                out = (out,)
            return tuple(out[i] for i in self.order)

    return HandLandmarkTorch().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--rgb-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("converted"))
    ap.add_argument("--n-check", type=int, default=200, help="FreiHAND images used for the equivalence check")
    ap.add_argument("--tol", type=float, default=1e-3, help="max allowed |diff| / max|ref| per output")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--converter", choices=["tf2onnx", "tflite2onnx"], default="tf2onnx")
    ap.add_argument("--skip-convert", action="store_true", help="reuse an existing .onnx in out-dir")
    ap.add_argument("--export-onnx", action="store_true", help="also export a clean NCHW ONNX from the wrapper")
    ap.add_argument("--out-map", type=int, nargs=4, metavar=("LM", "PRES", "HAND", "WORLD"),
                    help="ONNX output indices, if the automatic mapping is wrong")
    args = ap.parse_args()

    import torch
    from onnx2torch import convert

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.tflite.stem
    onnx_path = args.out_dir / f"{stem}_raw.onnx"
    if not args.skip_convert:
        tflite_to_onnx(args.tflite, onnx_path, args.opset, args.converter)
    ins, outs = onnx_io(onnx_path)
    print("ONNX inputs :", ins)
    print("ONNX outputs:", outs)
    in_dims = ins[0][1]
    nhwc = len(in_dims) == 4 and in_dims[-1] == 3 and in_dims[1] != 3
    print("ONNX input layout:", "NHWC (wrapper will permute)" if nhwc else "NCHW")
    out_map = map_onnx_outputs(outs, args.out_map)
    print("Output mapping (canonical -> ONNX index):", out_map)

    try:
        import onnx

        onnx_model = onnx.load(str(onnx_path))
        gm = convert(onnx_model)
    except NotImplementedError as e:
        sys.exit(f"onnx2torch does not support an op in this graph: {e}\n"
                 "Try --converter tflite2onnx, a different --opset, or send me this error.")
    model = build_wrapper(gm, nhwc, out_map)

    # ---------------- equivalence check against the original TFLite model ----------------
    items, xyz, K = bh.load_dataset(args.data_dir, args.rgb_dir, args.n_check)
    interp, rt, rv = bh.make_interpreter(args.tflite, 1)
    interp.allocate_tensors()
    ind, od = interp.get_input_details(), interp.get_output_details()
    tm = bh.map_outputs(od, {})
    print(f"TFLite runtime: {rt} {rv}; TFLite output mapping: {tm}")

    ref = {k: [] for k in ("lm", "presence", "handed", "world")}
    got = {k: [] for k in ref}
    idxs = []
    with torch.no_grad():
        for idx, path in items:
            x = bh.to_input(bh.load_image(path))                 # 1x224x224x3 (NHWC)
            interp.set_tensor(ind[0]["index"], x)
            interp.invoke()
            lm, p, h, w = bh.read_outputs(interp, od, tm)
            xt = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
            o = model(xt)
            idxs.append(idx)
            for k, a in zip(("lm", "presence", "handed", "world"), (lm, p, h, w)):
                ref[k].append(a)
            for k, t in zip(("lm", "presence", "handed", "world"), o):
                got[k].append(t.detach().numpy().reshape(np.asarray(ref[k][-1]).shape))
    ref = {k: np.array(v) for k, v in ref.items()}
    got = {k: np.array(v) for k, v in got.items()}

    report = {"tflite": args.tflite.name, "converter": args.converter, "opset": args.opset,
              "torch": torch.__version__, "n_check": len(items), "tol": args.tol, "outputs": {}}
    ok = True
    print(f"\nEquivalence on {len(items)} images (tolerance {args.tol:g} x max|ref|):")
    for k in ("lm", "presence", "handed", "world"):
        d = float(np.abs(ref[k] - got[k]).max())
        scale = max(float(np.abs(ref[k]).max()), 1e-12)
        rel = d / scale
        good = rel <= args.tol
        ok &= good
        report["outputs"][k] = {"max_abs_diff": d, "max_abs_ref": scale, "rel": rel, "pass": good}
        print(f"  {k:9s} max|diff| {d:.3e}  max|ref| {scale:.3e}  rel {rel:.2e}  {'PASS' if good else 'FAIL'}")

    # Same accuracy metric (MNAE etc.) from both models: this is the number that matters.
    a = types.SimpleNamespace(screen_units="auto", world_sign="1,1,1", presence_threshold=0.5)
    mt, _ = bh.compute_metrics(idxs, ref["lm"], ref["presence"], ref["handed"], ref["world"], xyz, K, a)
    mp, _ = bh.compute_metrics(idxs, got["lm"], got["presence"], got["handed"], got["world"], xyz, K, a)
    print(f"\nMNAE  TFLite {mt['mnae_pct_mean']:.3f}%   converted {mp['mnae_pct_mean']:.3f}%   "
          f"(difference {abs(mt['mnae_pct_mean'] - mp['mnae_pct_mean']):.4f} points)")
    report["mnae_pct"] = {"tflite": mt["mnae_pct_mean"], "converted": mp["mnae_pct_mean"]}

    # ---------------- save TorchScript (+ optional clean NCHW ONNX) ----------------
    example = torch.zeros(1, 3, bh.IMG, bh.IMG)
    traced = torch.jit.trace(model, example, check_trace=True)
    pt_path = args.out_dir / f"{stem}.pt"
    traced.save(str(pt_path))
    reloaded = torch.jit.load(str(pt_path))
    with torch.no_grad():
        x0 = torch.from_numpy(bh.to_input(bh.load_image(items[0][1]))).permute(0, 3, 1, 2).contiguous()
        e, r = model(x0), reloaded(x0)
    same = all(float((a_ - b_).abs().max()) < 1e-6 for a_, b_ in zip(e, r))
    print(f"TorchScript saved: {pt_path}  (reload matches eager: {same})")
    ok &= same
    if args.export_onnx:
        nchw = args.out_dir / f"{stem}_nchw.onnx"
        torch.onnx.export(model, example, str(nchw), opset_version=17, input_names=["input"],
                          output_names=list(NAMES))
        print(f"Clean NCHW ONNX saved: {nchw}")

    report["passed"] = bool(ok)
    (args.out_dir / f"{stem}_conversion_report.json").write_text(json.dumps(report, indent=2))
    print("\nCONVERSION", "VERIFIED" if ok else "FAILED -- do not use as a baseline")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()