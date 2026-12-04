#!/usr/bin/env python3
"""
Channel-prune the expansion layers of a float .tflite hand-landmark model
down to a target size, before fine-tuning.

    python full_pipeline/pruning_changes/change_pruning.py \\
        models/tflite/benchmark_model_96x96_ft.tflite --keep 0.75
    python full_pipeline/pruning_changes/change_pruning.py \\
        models/tflite/benchmark_model_96x96_ft_p75_ft.tflite --keep 0.50 \\
        --original models/tflite/benchmark_model_96x96_ft.tflite

Normally pruning_pipeline.py runs this for you.

What can be pruned
    Only the hidden (expanded) channels of each inverted-residual block:

        1x1 CONV (expand) -> DEPTHWISE -> [MEAN] -> 1x1 CONV / FC (consumer)

    Removing hidden channel c removes output filter c of the expand conv,
    channel c of the depthwise conv, and input column c of the consumer.
    Nothing else in the graph changes shape, so residual ADDs, the stem and
    the bottleneck widths are left alone. The last 1x1 conv + depthwise
    before global pooling (1152 channels, feeding the FC through MEAN) is
    pruned the same way. Every op, its options and its order stay the same.

Size
    Sizes are an estimate of the int8 .tflite file this model would give
    after quantize_model.py:
        weights (1 byte each) + 28 bytes per output channel (int32 bias +
        per-channel scale / zero point for weights and bias) + a fixed part
    calibrated on the unpruned model (3,174,864 bytes for the int8 file).
    --keep is a fraction of the ORIGINAL model's estimate (--original,
    default: the input model), so a 75% -> 50% step uses --keep 0.50
    and --original <the unpruned model>.

How channels are chosen
    1. Sensitivity s_B of every block B: prune B alone (L1 criterion
       below) by each of --removals (default 0.685 and half of it, i.e. the
       1 MB / 3.17 MB ratio and half that), measure the increase in
       validation 2D MNAE (mean, percentage points), average the
       increases. Negative values (pruning helped) count as 0.
    2. Fraction of B's hidden channels removed:
           f_B = min(lambda / (s_B + epsilon), 1)        (epsilon = 2)
       kept channels = C_B * (1 - f_B), rounded to a multiple of --round-to
       (8), never below --min-channels (8) and never above C_B.
       --max-removal (default 1.0 = off) caps f_B, e.g. 0.75 so no block
       loses more than 75% of its channels in one stage.
    3. Bisection on lambda until the size estimate lands in
       [target * (1 - tolerance), target], target = keep * original size.
    4. In each block, the channels whose expand filter has the smallest L1
       norm are removed.

Checks (the script exits with an error if one fails)
    - same op types in the same order as the input model;
    - the pruned model gives the same outputs as the input model with the
      removed channels' consumer weights set to zero (max |diff| on 32
      validation images <= 0.01 px) - this proves the right weights were
      sliced and nothing else changed;
    - validation accuracy before / after pruning is reported (no
      tolerance: accuracy is expected to drop until fine-tuning).

Writes the pruned model (--output, default <input stem>_p<keep%>.tflite
next to the input) and a JSON report (--report) with the sensitivities,
lambda, kept channels per block, sizes and accuracies.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]   # full_pipeline/pruning_changes/ -> repo
sys.path.insert(0, str(REPO_ROOT / "conversion_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "full_pipeline" / "quantization"))

import check_equivalence as ce  # noqa: E402
from quantize_model import Graph, fold_weight_dequantize  # noqa: E402

VALIDATION_ROOT = REPO_ROOT / "datasets" / "validation_dataset"

# int8 size estimate: bytes per weight, bytes per output channel (int32
# bias 4 + weight scale/zero 12 + bias scale/zero 12), fixed part. The fixed
# part makes the estimate of the unpruned model equal its real int8 file
# (3,174,864 bytes = 2,597,152 weights + 28 * 19,370 channels + 35,352).
INT8_PER_WEIGHT = 1
INT8_PER_CHANNEL = 28
INT8_FIXED = 35_352

DEFAULTS = {
    "removals": [0.685, 0.3425],
    "epsilon": 2.0,
    "round_to": 8,
    "min_channels": 8,
    "max_removal": 1.0,             # cap on f_B (1.0 = formula as is)
    "tolerance": 0.005,
    "sensitivity_images": None,     # None = whole validation set
    "eval_batch": 64,
}


# ---------------------------------------------------------------------
# Graph analysis
# ---------------------------------------------------------------------

def load_graph(data):
    g = Graph(data)
    fold_weight_dequantize(g)
    return g


def _consumers(g):
    users = {}
    for i, op in enumerate(g.sg.operators):
        for t in op.inputs:
            if t >= 0:
                users.setdefault(t, []).append(i)
    return users


def _const_ints(g, t):
    T = g.schema.TensorType
    tensor = g.tensor(t)
    raw = np.asarray(g.model.buffers[tensor.buffer].data, np.uint8).tobytes()
    dtype = {T.INT32: np.int32, T.INT64: np.int64}[tensor.type]
    return [int(v) for v in np.frombuffer(raw, dtype)]


def find_groups(g):
    """Every prunable expand -> depthwise -> [MEAN] -> consumer chain."""
    users = _consumers(g)
    ops = g.sg.operators
    graph_inputs = set(int(i) for i in g.sg.inputs)
    groups = []

    def single_user(t):
        u = users.get(t, [])
        return u[0] if len(u) == 1 and t not in g.sg.outputs else None

    for i, op in enumerate(ops):
        if g.op_name(op) != "CONV_2D" or op.inputs[0] in graph_inputs:
            continue
        w = [int(d) for d in g.tensor(op.inputs[1]).shape]   # [C, kh, kw, in]
        if w[1:3] != [1, 1]:
            continue

        d = single_user(op.outputs[0])
        if d is None or g.op_name(ops[d]) != "DEPTHWISE_CONV_2D":
            continue
        dw = ops[d]
        if dw.inputs[0] != op.outputs[0] or \
                getattr(dw.builtinOptions, "depthMultiplier", 1) != 1:
            continue

        via, t = [], dw.outputs[0]
        j = single_user(t)
        while j is not None and g.op_name(ops[j]) == "MEAN":
            if ops[j].inputs[0] != t or \
                    sorted(_const_ints(g, ops[j].inputs[1])) != [1, 2]:
                j = None
                break
            via.append(j)
            t = ops[j].outputs[0]
            j = single_user(t)

        if j is None or ops[j].inputs[0] != t:
            continue
        kind = g.op_name(ops[j])
        cw = [int(dd) for dd in g.tensor(ops[j].inputs[1]).shape]
        if kind == "CONV_2D" and cw[1:3] == [1, 1] and cw[3] == w[0]:
            pass
        elif kind == "FULLY_CONNECTED" and cw[1] == w[0]:
            pass
        else:
            continue

        dk = [int(dd) for dd in g.tensor(dw.inputs[1]).shape]   # [1, k, k, C]
        groups.append({
            "name": f"op{i:02d}",
            "expand": i, "dw": d, "via": via, "consumer": j,
            "consumer_kind": kind,
            "channels": w[0],
            # bytes of the int8 estimate freed per removed channel
            "bytes_per_channel": (w[3] + dk[1] * dk[2] + cw[0]) * INT8_PER_WEIGHT
            + 2 * INT8_PER_CHANNEL,
        })

    return groups


def int8_size_estimate(g):
    weights = channels = 0
    for op in g.sg.operators:
        if g.op_name(op) in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            shape = [int(d) for d in g.tensor(op.inputs[1]).shape]
            weights += int(np.prod(shape))
            channels += shape[3] if g.op_name(op) == "DEPTHWISE_CONV_2D" \
                else shape[0]
    return weights * INT8_PER_WEIGHT + channels * INT8_PER_CHANNEL + INT8_FIXED


def param_count(g):
    n = 0
    for op in g.sg.operators:
        if g.op_name(op) in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            for t in op.inputs[1:]:
                if t >= 0:
                    n += int(np.prod(g.tensor(t).shape))
    return n


def l1_order(g, group):
    """Channel indices of the group, most important (largest L1) first."""
    w = g.read_float(g.sg.operators[group["expand"]].inputs[1])
    l1 = np.abs(w).reshape(w.shape[0], -1).sum(axis=1)
    return np.argsort(-l1, kind="stable")


# ---------------------------------------------------------------------
# Pruning (and the masked reference used by the check)
# ---------------------------------------------------------------------

def _set_shape(tensor, shape):
    tensor.shape = np.asarray(shape, np.int32)
    if tensor.shapeSignature is not None and len(tensor.shapeSignature):
        sig = np.asarray(tensor.shapeSignature, np.int32).copy()
        sig[-1] = shape[-1]
        tensor.shapeSignature = sig


def prune(src_bytes, keep_idx):
    """keep_idx: {group name: sorted channel indices to keep}."""
    T = None
    g = load_graph(src_bytes)
    T = g.schema.TensorType
    ops = g.sg.operators

    def put(t, array):
        g.write(t, np.ascontiguousarray(array, np.float32), T.FLOAT32)
        _set_shape(g.tensor(t), array.shape)

    for group in find_groups(g):
        idx = keep_idx.get(group["name"])
        if idx is None or len(idx) == group["channels"]:
            continue
        idx = np.asarray(idx)
        exp, dw, con = (ops[group["expand"]], ops[group["dw"]],
                        ops[group["consumer"]])

        put(exp.inputs[1], g.read_float(exp.inputs[1])[idx])
        if len(exp.inputs) > 2 and exp.inputs[2] >= 0:
            put(exp.inputs[2], g.read_float(exp.inputs[2])[idx])
        put(dw.inputs[1], g.read_float(dw.inputs[1])[..., idx])
        if len(dw.inputs) > 2 and dw.inputs[2] >= 0:
            put(dw.inputs[2], g.read_float(dw.inputs[2])[idx])
        cw = g.read_float(con.inputs[1])
        put(con.inputs[1], cw[..., idx] if group["consumer_kind"] == "CONV_2D"
            else cw[:, idx])

        acts = [exp.outputs[0], dw.outputs[0]] + \
               [ops[v].outputs[0] for v in group["via"]]
        for t in acts:
            shape = [int(d) for d in g.tensor(t).shape]
            shape[-1] = len(idx)
            _set_shape(g.tensor(t), shape)

    return g.pack()


def masked(src_bytes, keep_idx):
    """Input model with the removed channels' consumer weights set to 0."""
    g = load_graph(src_bytes)
    T = g.schema.TensorType

    for group in find_groups(g):
        idx = keep_idx.get(group["name"])
        if idx is None or len(idx) == group["channels"]:
            continue
        drop = np.setdiff1d(np.arange(group["channels"]), idx)
        con = g.sg.operators[group["consumer"]]
        w = g.read_float(con.inputs[1]).copy()
        if group["consumer_kind"] == "CONV_2D":
            w[..., drop] = 0
        else:
            w[:, drop] = 0
        g.write(con.inputs[1], w, T.FLOAT32)

    return g.pack()


def keep_count(channels, fraction_removed, round_to, min_channels):
    keep = channels * (1.0 - fraction_removed)
    keep = int(round(keep / round_to)) * round_to
    return int(min(channels, max(min(min_channels, channels), keep)))


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

class ValSet:
    def __init__(self, size, root, limit=None):
        from PIL import Image

        folder, labels, images = ce.load_validation((size, size), root)
        if limit:
            images = images[:limit]
        self.folder = folder
        self.x = np.stack([np.asarray(Image.open(p).convert("RGB"),
                                      np.float32) / 255.0 for p in images])
        self.y = np.stack([labels[int(p.stem)] for p in images])


def predict(model_bytes, x, batch=64):
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=model_bytes)
    inp = interp.get_input_details()[0]
    n = min(batch, len(x))
    interp.resize_tensor_input(inp["index"], [n, *x.shape[1:]])
    interp.allocate_tensors()
    out = interp.get_output_details()[0]
    preds = []

    for start in range(0, len(x), n):
        chunk = x[start:start + n]
        if len(chunk) < n:                 # last partial batch: pad
            chunk = np.concatenate(
                [chunk, np.zeros((n - len(chunk), *x.shape[1:]), np.float32)])
        interp.set_tensor(inp["index"], chunk)
        interp.invoke()
        preds.append(interp.get_tensor(out["index"]).reshape(n, -1).copy())

    flat = np.concatenate(preds)[:len(x)]
    return np.stack([ce.to_xy(f) for f in flat]).astype(np.float64)


def scores(model_bytes, val, batch):
    per = ce.per_image_mnae(predict(model_bytes, val.x, batch), val.y)
    return {"mean": float(per.mean()), "median": float(np.median(per)),
            "p90": float(np.percentile(per, 90))}


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def run(src_path, keep, original_path=None, output=None, report_path=None,
        validation_root=VALIDATION_ROOT, overwrite=False, **opts):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in opts.items() if v is not None})
    src_path = Path(src_path)
    src_bytes = src_path.read_bytes()
    g = load_graph(src_bytes)
    groups = find_groups(g)
    size = int(g.tensor(g.sg.inputs[0]).shape[1])

    if output is None:
        output = src_path.with_name(f"{src_path.stem}_p{round(keep * 100)}"
                                    ".tflite")
    output = Path(output)
    if output.exists() and not overwrite:
        sys.exit(f"{output} already exists. Use --overwrite to replace it.")
    if not groups:
        sys.exit("No prunable expand -> depthwise -> consumer chains found.")

    original_est = int8_size_estimate(
        load_graph(Path(original_path).read_bytes())) if original_path \
        else int8_size_estimate(g)
    current_est = int8_size_estimate(g)
    target = keep * original_est
    low = target * (1 - o["tolerance"])

    print(f"Model: {src_path} ({size}x{size}, {len(groups)} prunable blocks, "
          f"{sum(gr['channels'] for gr in groups)} hidden channels)")
    print(f"int8 size estimate: original {original_est:,} B, current "
          f"{current_est:,} B ({current_est / original_est:.1%}), target "
          f"{target:,.0f} B ({keep:.1%}), accepted [{low:,.0f}, {target:,.0f}]")

    if current_est <= target:
        sys.exit("The model is already at or below the target size; "
                 "nothing to prune.")

    floor = current_est - sum(
        (gr["channels"] - keep_count(gr["channels"], o["max_removal"], o["round_to"],
                                     o["min_channels"]))
        * gr["bytes_per_channel"] for gr in groups)
    if floor > target:
        sys.exit(f"Target not reachable by pruning expansion channels only: "
                 f"every block at its minimum still gives {floor:,} B.")

    # ---- sensitivity
    val = ValSet(size, validation_root, o["sensitivity_images"])
    print(f"\nValidation set {val.folder} [{len(val.x)} images]")
    t0 = time.perf_counter()
    base = scores(src_bytes, val, o["eval_batch"])
    print(f"Unpruned: MNAE mean {base['mean']:.3f}%, median "
          f"{base['median']:.3f}%")

    orders = {gr["name"]: l1_order(g, gr) for gr in groups}
    print(f"\nSensitivity (prune one block alone; MNAE increase in pp at "
          f"removal {', '.join(f'{r:.1%}' for r in o['removals'])}):")
    print(f"  {'block':<6} {'C':>5}  " + "  ".join(
        f"{f'-{r:.0%}':>12}" for r in o["removals"]) + f"  {'s':>8}")
    sens = {}

    for gr in groups:
        drops = []
        for r in o["removals"]:
            k = keep_count(gr["channels"], r, o["round_to"], o["min_channels"])
            idx = np.sort(orders[gr["name"]][:k])
            m = scores(prune(src_bytes, {gr["name"]: idx}), val,
                       o["eval_batch"])["mean"]
            drops.append(m - base["mean"])
        s = float(np.mean(drops))
        sens[gr["name"]] = {"drops": drops, "s": max(s, 0.0)}
        print(f"  {gr['name']:<6} {gr['channels']:>5}  " + "  ".join(
            f"{d:>+11.3f} " for d in drops) + f"  {max(s, 0.0):>8.3f}")
    print(f"  ({time.perf_counter() - t0:.0f} s)")

    # ---- lambda bisection
    def allocation(lam):
        keeps, est = {}, current_est
        for gr in groups:
            f = min(lam / (sens[gr["name"]]["s"] + o["epsilon"]), 1.0,
                    o["max_removal"])
            k = keep_count(gr["channels"], f, o["round_to"], o["min_channels"])
            keeps[gr["name"]] = k
            est -= (gr["channels"] - k) * gr["bytes_per_channel"]
        return keeps, est

    lo, hi = 0.0, max(v["s"] for v in sens.values()) + o["epsilon"]
    best = None
    for it in range(100):
        lam = (lo + hi) / 2
        keeps, est = allocation(lam)
        if est <= target and (best is None or est > best[2]):
            best = (lam, keeps, est)
        if low <= est <= target:
            break
        if est > target:
            lo = lam            # removed too little -> larger lambda
        else:
            hi = lam            # removed too much -> smaller lambda
    lam, keeps, est = best if best else (hi, *allocation(hi))
    in_band = low <= est <= target
    print(f"\nlambda = {lam:.5f} after {it + 1} bisection steps: estimate "
          f"{est:,} B ({est / original_est:.2%} of original)"
          + ("" if in_band else "  (closest below the target; the band "
             "could not be hit exactly because of the rounding to "
             f"{o['round_to']})"))

    print(f"\n  {'block':<6} {'s':>8} {'C':>5} -> {'kept':>5} {'removed':>8}")
    for gr in groups:
        k = keeps[gr["name"]]
        print(f"  {gr['name']:<6} {sens[gr['name']]['s']:>8.3f} "
              f"{gr['channels']:>5} -> {k:>5} {1 - k / gr['channels']:>8.1%}")

    keep_idx = {gr["name"]: np.sort(orders[gr["name"]][:keeps[gr["name"]]])
                for gr in groups}
    pruned = prune(src_bytes, keep_idx)

    # ---- checks
    print("\n========== Checks ==========")
    pg = load_graph(pruned)
    real_est = int8_size_estimate(pg)
    problems = []
    if [g.op_name(op) for op in g.sg.operators] != \
            [pg.op_name(op) for op in pg.sg.operators]:
        problems.append("op types / order changed")
    if real_est != est:
        problems.append(f"size estimate of the written graph ({real_est:,}) "
                        f"differs from the planned one ({est:,})")

    probe = val.x[:32]
    diff = np.abs(predict(pruned, probe) -
                  predict(masked(src_bytes, keep_idx), probe)).max()
    print(f"  pruned vs input-with-removed-channels-zeroed: max |diff| "
          f"{diff:.6f} px (limit 0.01)")
    if not diff <= 0.01:
        problems.append(f"pruned model does not match the masked input "
                        f"model (max |diff| {diff:.4f} px)")

    after = scores(pruned, val, o["eval_batch"])
    print(f"  params {param_count(g):,} -> {param_count(pg):,}; int8 "
          f"estimate {current_est:,} -> {real_est:,} B")
    print(f"  validation MNAE before pruning: mean {base['mean']:.3f}%, "
          f"median {base['median']:.3f}%, p90 {base['p90']:.3f}%")
    print(f"  validation MNAE after pruning:  mean {after['mean']:.3f}%, "
          f"median {after['median']:.3f}%, p90 {after['p90']:.3f}% "
          "(reported only; fine-tuning recovers it)")

    if problems:
        for p in problems:
            print(f"  ALARM: {p}")
        sys.exit("Pruning checks failed; nothing written.")
    print("  OK")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(pruned)
    print(f"\nWrote {output}")

    report = {
        "source": str(src_path),
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "output": str(output),
        "keep": keep, "settings": o, "resolution": size,
        "original_estimate_bytes": original_est,
        "source_estimate_bytes": current_est,
        "target_bytes": target, "estimate_bytes": real_est,
        "fraction_of_original": real_est / original_est,
        "in_band": in_band, "lambda": lam,
        "params_before": param_count(g), "params_after": param_count(pg),
        "val_before": base, "val_after_pruning": after,
        "blocks": [{"name": gr["name"], "channels": gr["channels"],
                    "kept": keeps[gr["name"]], **sens[gr["name"]]}
                   for gr in groups],
    }
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {report_path}")
    return report


def main():
    p = argparse.ArgumentParser(
        description="Prune expansion channels of a float .tflite to a "
                    "target int8 size.")
    p.add_argument("model", type=Path)
    p.add_argument("--keep", type=float, required=True,
                   help="Target size as a fraction of the original model "
                        "(e.g. 0.75, 0.5, 0.3149).")
    p.add_argument("--original", type=Path, default=None,
                   help="The unpruned model that --keep refers to "
                        "(default: the input model).")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None,
                   help="Write a JSON report here.")
    p.add_argument("--validation-root", type=Path, default=VALIDATION_ROOT)
    p.add_argument("--removals", type=float, nargs="+", default=None,
                   help="Removal fractions for the sensitivity sweep "
                        "(default 0.685 0.3425).")
    p.add_argument("--epsilon", type=float, default=None,
                   help="f_B = min(lambda / (s_B + epsilon), 1); default 2.")
    p.add_argument("--round-to", type=int, default=None)
    p.add_argument("--min-channels", type=int, default=None)
    p.add_argument("--max-removal", type=float, default=None,
                   help="Cap on f_B per stage (default 1.0 = no cap).")
    p.add_argument("--tolerance", type=float, default=None,
                   help="Accepted band below the target, as a fraction of "
                        "it (default 0.005).")
    p.add_argument("--sensitivity-images", type=int, default=None,
                   help="Only the first N validation images (default all).")
    p.add_argument("--eval-batch", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    if not 0 < a.keep < 1:
        sys.exit("--keep must be between 0 and 1.")

    run(a.model, a.keep, a.original, a.output, a.report, a.validation_root,
        a.overwrite, removals=a.removals, epsilon=a.epsilon,
        round_to=a.round_to, min_channels=a.min_channels, max_removal=a.max_removal,
        tolerance=a.tolerance, sensitivity_images=a.sensitivity_images,
        eval_batch=a.eval_batch)


if __name__ == "__main__":
    main()
