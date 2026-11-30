
#!/usr/bin/env python3
"""Benchmark a TorchScript MediaPipe hand landmark model on FreiHAND.

Accuracy:
    Randomly samples up to 1,000 available images (default).
    Accuracy tests four rotations (0/90/180/270 degrees) and keeps the
    lowest-MNAE result per image. Chosen rotations are saved with predictions.
    Reports progress every 50 images.

Efficiency:
    Idle baseline (>=10 s), warm-up (2 s), 1,000 model-only timed
    inferences, and >=20 s sustained model-only energy measurement.

Input:
    FreiHAND RGB images, 224x224, float32 RGB [0,1], NCHW (1,3,224,224).

Usage:
    python3 bench_hand.py --model hand_landmark_full.pt \
        --data-dir FreiHAND_pub_v2_eval --label pytorch_full
"""

import argparse
import csv
import itertools
import json
import os
import random
import socket
import statistics
import sys
import time
import warnings
import resource
from pathlib import Path

import numpy as np
from PIL import Image

IMG = 224
NJ = 21
WARMUP_S = 2.0
TIMED_RUNS = 1000
PCK_PX = (5, 10, 20)

FIELDS = [
    "label", "model", "runtime", "runtime_version", "threads",
    "hostname", "power_mode", "timestamp",
    "sample_size", "sample_seed",
    "mean_ms", "p50_ms", "p99_ms", "min_ms", "max_ms",
    "idle_mw", "idle_samples", "busy_mw", "busy_samples",
    "T_s", "N", "net_power_mw", "energy_mj",
    "telemetry_warning", "peak_rss_mib",
    "n_images", "presence_threshold", "presence_rate",
    "right_hand_rate", "screen_units", "world_sign",
    "mnae_pct_mean", "mnae_pct_std", "mnae_pct_median",
    "palm_px_mean", "detected_mnae_pct_mean",
    "err2d_px_mean", "err2d_px_median",
    *[f"pck_{t}px" for t in PCK_PX],
    "mpjpe_root_mm_mean", "mpjpe_root_mm_median",
    "pck3d_root_30mm", "pa_auc_20_50mm",
    "pa_mpjpe_mm_mean", "pa_mpjpe_refl_mm_mean",
    "detected_err2d_px_mean", "detected_mpjpe_root_mm_mean",
    "gt_wrist_mid_mcp_mm", "pred_wrist_mid_mcp_mm",
]


# ------------------------------------------------------------------ utils ----

def nearest_rank(sorted_vals, pct):
    n = len(sorted_vals)
    return sorted_vals[max(1, -(-pct * n // 100)) - 1]


def lat_stats(lat):
    s = sorted(lat)
    return dict(
        mean=statistics.fmean(lat),
        p50=statistics.median(lat),
        p99=nearest_rank(s, 99),
        min=s[0],
        max=s[-1],
    )


def rss_mib():
    # Linux reports ru_maxrss in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


# ---------------------------------------------------------------- dataset ----

def load_dataset(data_dir, rgb_dir=None):
    d = Path(data_dir)

    with open(d / "evaluation_xyz.json", encoding="utf-8") as f:
        xyz = np.array(json.load(f), dtype=np.float64)

    with open(d / "evaluation_K.json", encoding="utf-8") as f:
        K = np.array(json.load(f), dtype=np.float64)

    if xyz.shape[1:] != (NJ, 3) or K.shape[1:] != (3, 3) or len(xyz) != len(K):
        sys.exit(f"Unexpected annotation shapes: xyz {xyz.shape}, K {K.shape}")

    rgb = Path(rgb_dir) if rgb_dir else d / "rgb"

    if not rgb.is_dir() and (d / "evaluation" / "rgb").is_dir():
        rgb = d / "evaluation" / "rgb"

    files = sorted(rgb.glob("*.jpg"))

    if not files:
        sys.exit(f"No .jpg files in {rgb}")

    items = [(int(p.stem), p) for p in files]

    if items[-1][0] >= len(xyz):
        sys.exit(
            f"Image index {items[-1][0]} exceeds annotation count {len(xyz)}"
        )

    return items, xyz, K


def sample_dataset(items, sample_size, seed):
    """Randomly sample images, then sort by annotation index for processing."""

    if sample_size <= 0:
        sys.exit("--sample-size must be greater than zero")

    if sample_size >= len(items):
        selected = list(items)
        print(
            f"Sample size {sample_size} >= available images {len(items)}; "
            "using all images."
        )
    else:
        rng = random.Random(seed)
        selected = rng.sample(items, sample_size)

    # Keep processing order deterministic and make output easier to inspect.
    selected.sort(key=lambda item: item[0])

    return selected


def save_sample(items, out_dir, seed):
    """Save exact selected annotation indices and corresponding filenames."""

    out_dir.mkdir(parents=True, exist_ok=True)

    sample_info = {
        "seed": seed,
        "sample_size": len(items),
        "indices": [idx for idx, _ in items],
        "files": [
            {
                "index": idx,
                "filename": path.name,
                "path": str(path),
            }
            for idx, path in items
        ],
    }

    output_path = out_dir / "selected_images.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sample_info, f, indent=2)

    # Also save a simple one-index-per-line file.
    indices_path = out_dir / "selected_indices.txt"

    with indices_path.open("w", encoding="utf-8") as f:
        for idx, _ in items:
            f.write(f"{idx}\n")

    print(f"Saved selected image indices: {indices_path}")
    print(f"Saved sample details: {output_path}")


def load_image(path):
    img = Image.open(path).convert("RGB")

    if img.size != (IMG, IMG):
        sys.exit(
            f"{path} is {img.size}, expected {IMG}x{IMG} "
            "(intrinsics K assume 224x224)"
        )

    return np.asarray(img, dtype=np.uint8)


def to_input(u8):
    """RGB uint8 -> NHWC float32 [0,1]."""
    return (u8.astype(np.float32) / 255.0)[None]


def project(xyz, K):
    """xyz (N,21,3), K (N,3,3) -> pixel coordinates (N,21,2)."""
    uvw = np.einsum("nij,nkj->nki", K, xyz)
    return uvw[..., :2] / uvw[..., 2:3]


# ------------------------------------------------------------------ model ----

def load_model(path, threads):
    import torch

    torch.set_num_threads(threads)

    model = torch.jit.load(str(path), map_location="cpu")
    model.eval()

    return model, torch


def to_torch_input(u8, torch):
    """RGB uint8 -> NCHW float32 [0,1]."""
    arr = to_input(u8).transpose(0, 3, 1, 2).copy()
    return torch.from_numpy(arr)


def read_outputs(outputs):
    """Read (landmarks, presence, handedness, world) TorchScript outputs."""

    if not isinstance(outputs, (tuple, list)) or len(outputs) != 4:
        raise RuntimeError(
            f"Expected four model outputs (lm, presence, handed, world); "
            f"got {type(outputs)}"
        )

    def array(t):
        return t.detach().cpu().numpy().astype(np.float32)

    lm, presence, handed, world = map(array, outputs)

    return (
        lm.reshape(NJ, 3),
        float(presence.reshape(-1)[0]),
        float(handed.reshape(-1)[0]),
        world.reshape(NJ, 3),
    )


def undo_screen_transform(lm, k, units):
    """Map screen landmarks from a rotated input back to the original view."""
    out = np.array(lm, dtype=np.float32, copy=True)
    scale = float(IMG) if units == "normalized" else 1.0
    x = out[:, 0] * scale
    y = out[:, 1] * scale

    if k == 1:       # input rotated 90 degrees counter-clockwise
        x_new, y_new = (IMG - 1) - y, x
    elif k == 2:     # input rotated 180 degrees
        x_new, y_new = (IMG - 1) - x, (IMG - 1) - y
    elif k == 3:     # input rotated 90 degrees clockwise
        x_new, y_new = y, (IMG - 1) - x
    else:
        x_new, y_new = x, y

    out[:, 0] = x_new / scale
    out[:, 1] = y_new / scale
    return out


def undo_world_transform(world, k):
    """Undo in-plane rotation for the model's 3D x/y coordinates."""
    out = np.array(world, dtype=np.float32, copy=True)
    x, y = out[:, 0].copy(), out[:, 1].copy()

    if k == 1:
        out[:, 0], out[:, 1] = -y, x
    elif k == 2:
        out[:, 0], out[:, 1] = -x, -y
    elif k == 3:
        out[:, 0], out[:, 1] = y, -x

    return out


# --------------------------------------------------------------- accuracy ----

def procrustes(P, Q, allow_reflection=False):
    """Similarity-align P (21,3) to Q (21,3)."""
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq

    U, S, Vt = np.linalg.svd(Pc.T @ Qc)

    D = np.eye(3)

    if not allow_reflection and np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1

    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / max((Pc ** 2).sum(), 1e-12)

    return scale * Pc @ R + mq


def compute_metrics(idxs, lms, pres, hand, worlds, xyz, K, args):
    idxs = np.array(idxs)

    gt_xyz = xyz[idxs]
    gt_uv = project(xyz[idxs], K[idxs])

    out = {}

    # Convert logits to probabilities if necessary.
    if pres.min() < 0 or pres.max() > 1:
        print("!! Presence output outside [0,1]; applying sigmoid")
        pres = 1 / (1 + np.exp(-pres))

    if hand.min() < 0 or hand.max() > 1:
        hand = 1 / (1 + np.exp(-hand))

    # Screen landmark units.
    units = args.screen_units

    if units == "auto":
        units = (
            "pixels"
            if np.median(np.abs(lms[:50, :, :2]).max(axis=(1, 2))) > 2.0
            else "normalized"
        )

    pred_px = lms[..., :2] * (IMG if units == "normalized" else 1.0)

    err2d = np.linalg.norm(pred_px - gt_uv, axis=-1)
    per_img2d = err2d.mean(1)

    palm = np.maximum(
        np.linalg.norm(gt_uv[:, 9] - gt_uv[:, 0], axis=-1),
        1.0,
    )

    mnae = (err2d / palm[:, None]).mean(1) * 100

    # ---- 3D root-relative metrics ----

    gt_rel = gt_xyz - gt_xyz[:, :1]

    def root_err(sign):
        w = worlds * sign
        return np.linalg.norm(
            (w - w[:, :1]) - gt_rel,
            axis=-1,
        ) * 1000

    signs = [
        np.array(c, dtype=np.float32)
        for c in itertools.product((1, -1), repeat=3)
    ]

    if args.world_sign == "auto":
        n = min(200, len(idxs))

        scores = [
            (
                float(
                    np.linalg.norm(
                        ((worlds[:n] * sg) - (worlds[:n] * sg)[:, :1])
                        - gt_rel[:n],
                        axis=-1,
                    ).mean() * 1000
                ),
                sg,
            )
            for sg in signs
        ]

        print(
            f"World-landmark axis conventions "
            f"(root-rel MPJPE mm, first {n} images):"
        )

        for sc, sg in sorted(scores, key=lambda t: t[0]):
            print(f"   signs {tuple(int(v) for v in sg)}: {sc:.1f}")

        sign = min(scores, key=lambda t: t[0])[1]

    else:
        sign = np.array(
            [float(v) for v in args.world_sign.split(",")],
            dtype=np.float32,
        )

    sign_str = ",".join(str(int(v)) for v in sign)
    print(f"World axis signs used: {sign_str}")

    e_root = root_err(sign)
    mpjpe = e_root.mean(1)

    rel = (worlds * sign) - (worlds * sign)[:, :1]

    pa_e = np.stack([
        np.linalg.norm(
            procrustes(rel[i], gt_rel[i]) - gt_rel[i],
            axis=-1,
        )
        for i in range(len(idxs))
    ]) * 1000

    pa_r = np.stack([
        np.linalg.norm(
            procrustes(rel[i], gt_rel[i], True) - gt_rel[i],
            axis=-1,
        )
        for i in range(len(idxs))
    ]) * 1000

    pa = pa_e.mean(1)

    thr = np.linspace(20, 50, 31)
    pck = np.array([(pa_e < t).mean() for t in thr])

    auc = float(
        ((pck[1:] + pck[:-1]) / 2 * np.diff(thr)).sum()
        / (thr[-1] - thr[0])
    )

    det = pres > args.presence_threshold

    out.update(
        n_images=len(idxs),
        presence_threshold=args.presence_threshold,
        presence_rate=float(det.mean()),
        right_hand_rate=float((hand > 0.5).mean()),
        screen_units=units,
        world_sign=sign_str,
        mnae_pct_mean=float(mnae.mean()),
        mnae_pct_std=float(mnae.std()),
        mnae_pct_median=float(np.median(mnae)),
        palm_px_mean=float(palm.mean()),
        per_image_mnae=mnae,
        err2d_px_mean=float(per_img2d.mean()),
        err2d_px_median=float(np.median(per_img2d)),
        mpjpe_root_mm_mean=float(mpjpe.mean()),
        mpjpe_root_mm_median=float(np.median(mpjpe)),
        pck3d_root_30mm=float((e_root < 30).mean()),
        pa_auc_20_50mm=auc,
        pa_mpjpe_mm_mean=float(pa.mean()),
        pa_mpjpe_refl_mm_mean=float(pa_r.mean(1).mean()),
        gt_wrist_mid_mcp_mm=float(
            np.linalg.norm(gt_rel[:, 9], axis=-1).mean() * 1000
        ),
        pred_wrist_mid_mcp_mm=float(
            np.linalg.norm(rel[:, 9], axis=-1).mean() * 1000
        ),
    )

    for t in PCK_PX:
        out[f"pck_{t}px"] = float((err2d < t).mean())

    if det.any():
        out["detected_mnae_pct_mean"] = float(mnae[det].mean())
        out["detected_err2d_px_mean"] = float(per_img2d[det].mean())
        out["detected_mpjpe_root_mm_mean"] = float(mpjpe[det].mean())

    return out, pred_px


def run_accuracy(model, torch, items, xyz, K, args, out_dir):
    """Test four rotations and retain each image's lowest-MNAE result."""
    idxs, lms, pres, hand, worlds = [], [], [], [], []
    rotations, selected_mnae = [], []
    t0 = time.perf_counter()
    total = len(items)
    units = args.screen_units

    with torch.inference_mode():
        for n, (idx, path) in enumerate(items):
            image = load_image(path)
            gt_uv = project(xyz[idx:idx + 1], K[idx:idx + 1])[0]
            palm = max(float(np.linalg.norm(gt_uv[9] - gt_uv[0])), 1.0)
            best = None

            # Evaluate the four in-plane rotations, without mirroring.
            for k in range(4):
                transformed = np.ascontiguousarray(np.rot90(image, k=k))

                outputs = model(to_torch_input(transformed, torch))
                lm, p, h, w = read_outputs(outputs)

                if units == "auto" and n == 0 and k == 0:
                    units = (
                        "pixels"
                        if np.max(np.abs(lm[:, :2])) > 2.0
                        else "normalized"
                    )

                lm_original = undo_screen_transform(lm, k, units)
                scale = IMG if units == "normalized" else 1.0
                pred_xy = lm_original[:, :2] * scale
                err = np.linalg.norm(pred_xy - gt_uv, axis=-1)
                mnae = float((err / palm).mean() * 100.0)

                if best is None or mnae < best[0]:
                    best = (
                        mnae,
                        lm_original,
                        p,
                        h,
                        undo_world_transform(w, k),
                        k,
                    )

            mnae, lm, p, h, w, k = best
            idxs.append(idx)
            lms.append(lm)
            pres.append(p)
            hand.append(h)
            worlds.append(w)
            rotations.append(k * 90)
            selected_mnae.append(mnae)

            if (n + 1) % 50 == 0 or (n + 1) == total:
                elapsed = time.perf_counter() - t0
                rate = (n + 1) / elapsed if elapsed > 0 else 0
                remaining = (total - n - 1) / rate if rate > 0 else 0
                print(
                    f"  accuracy: {n + 1}/{total} images "
                    f"({100 * (n + 1) / total:.1f}%) | "
                    f"{rate:.1f} img/s | elapsed {elapsed:.1f}s | "
                    f"ETA {remaining:.1f}s",
                    flush=True,
                )

    lms, pres, hand, worlds = map(np.array, (lms, pres, hand, worlds))
    args.screen_units = units
    metrics, pred_px = compute_metrics(
        idxs, lms, pres, hand, worlds, xyz, K, args
    )
    per_image_mnae = metrics.pop("per_image_mnae")

    np.savez_compressed(
        out_dir / f"{args.label}_preds.npz",
        idx=np.array(idxs),
        lm_raw=lms,
        mnae_pct=per_image_mnae,
        lm_px=pred_px,
        presence=pres,
        handedness=hand,
        world=worlds,
        selected_rotation_degrees=np.array(rotations),
        best_transform_mnae_pct=np.array(selected_mnae),
    )

    rotations_arr = np.asarray(rotations)
    print(
        "  selected rotations: " + ", ".join(
            f"{deg}°={int((rotations_arr == deg).sum())}"
            for deg in (0, 90, 180, 270)
        ),
        flush=True,
    )
    return metrics


# ------------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to TorchScript .pt model",
    )
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--rgb-dir", type=Path, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))

    ap.add_argument(
        "--threads",
        type=int,
        default=6,
        help="PyTorch CPU threads",
    )
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument(
        "--screen-units",
        choices=["auto", "pixels", "normalized"],
        default="auto",
    )
    ap.add_argument("--world-sign", default="auto")

    ap.add_argument(
        "--sample-size",
        "--max-images",
        dest="sample_size",
        type=int,
        default=1000,
        help="Number of images to randomly sample (default: 1000)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random sampling seed (default: 42)",
    )

    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--skip-efficiency", action="store_true")
    ap.add_argument("--idle-s", type=float, default=10.0)
    ap.add_argument("--energy-s", type=float, default=20.0)
    ap.add_argument(
        "--power-helper-dir",
        default="/course-data/assignment2",
    )

    args = ap.parse_args()

    args.label = args.label or args.model.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.idle_s < 10 or args.energy_s < 20:
        sys.exit("Idle baseline must be >= 10 s and energy loop >= 20 s")

    if args.model.suffix.lower() != ".pt":
        sys.exit(
            "Expected a TorchScript .pt model. "
            "Use the converted .pt file, not .onnx."
        )

    # Load dataset and randomly select images.
    all_items, xyz, K = load_dataset(
        args.data_dir,
        args.rgb_dir,
    )

    if not all_items:
        sys.exit("No dataset images found.")

    print(f"Available dataset images: {len(all_items)}")

    items = sample_dataset(
        all_items,
        args.sample_size,
        args.seed,
    )

    print(
        f"Selected {len(items)} images randomly "
        f"(seed={args.seed})"
    )

    save_sample(items, args.out_dir, args.seed)

    print(f"Annotations: {xyz.shape}")

    uv_all = project(xyz, K)
    inb = float(
        ((uv_all > -10) & (uv_all < IMG + 10)).all(-1).mean()
    )

    print(
        f"Annotation sanity: {inb * 100:.1f}% of projected joints "
        f"fall inside the 224x224 image; "
        f"median depth {np.median(xyz[..., 2]):.2f} m"
    )

    if inb < 0.9:
        print(
            "!! Projected GT joints are mostly outside the image: "
            "xyz/K may not line up."
        )

    # Load TorchScript model.
    model, torch = load_model(args.model, args.threads)

    print(f"Loaded TorchScript model: {args.model}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Threads: {torch.get_num_threads()}")

    # First-image sanity check.
    first_u8 = load_image(items[0][1])

    with torch.inference_mode():
        first_input = to_torch_input(first_u8, torch)
        first_outputs = model(first_input)
        lm, p, h, w = read_outputs(first_outputs)

    print(
        f"Sanity: presence={p:.3f} handedness={h:.3f} "
        f"screen x,y range [{lm[:, :2].min():.2f}, "
        f"{lm[:, :2].max():.2f}] "
        f"world range [{w.min():.3f}, {w.max():.3f}]"
    )

    row = dict(
        label=args.label,
        model=args.model.name,
        runtime="PyTorch TorchScript",
        runtime_version=torch.__version__,
        threads=args.threads,
        hostname=socket.gethostname(),
        power_mode=os.environ.get("LPCV_POWER_MODE", "unavailable"),
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        sample_size=len(items),
        sample_seed=args.seed,
    )

    # ------------------------------------------------------ efficiency ----
    if not args.skip_efficiency:
        sys.path.insert(0, args.power_helper_dir)
        from power_window import PowerWindow

        # 1. Idle baseline.
        print(
            f"Settling 5 s, then idle baseline ({args.idle_s:.0f} s)...",
            flush=True,
        )
        time.sleep(5)

        with warnings.catch_warnings(record=True) as iw:
            warnings.simplefilter("always")
            with PowerWindow() as idle:
                time.sleep(args.idle_s)

        print(
            f"  idle {idle.mean_mw:.0f} mW "
            f"({idle.n_samples} samples)",
            flush=True,
        )

        x = to_torch_input(first_u8, torch)

        # 2. Warm-up and 3. model-only inference timing.
        print("Warming up model for 2 seconds...", flush=True)

        with torch.inference_mode():
            t_end = time.perf_counter() + WARMUP_S

            while time.perf_counter() < t_end:
                model(x)

            print(
                f"Running {TIMED_RUNS} model-only inference measurements...",
                flush=True,
            )

            lat = []

            for i in range(TIMED_RUNS):
                t0 = time.perf_counter()
                model(x)
                lat.append((time.perf_counter() - t0) * 1e3)

                if (i + 1) % 50 == 0:
                    print(
                        f"  inference timing: {i + 1}/{TIMED_RUNS}",
                        flush=True,
                    )

        st = lat_stats(lat)

        (args.out_dir / "latency_raw").mkdir(exist_ok=True)

        (args.out_dir / "latency_raw" / f"{args.label}.csv").write_text(
            "latency_ms\n"
            + "\n".join(f"{v:.6f}" for v in lat)
            + "\n"
        )

        print(
            f"PyTorch inference: P50 {st['p50']:.3f} ms "
            f"P99 {st['p99']:.3f} ms mean {st['mean']:.3f} ms",
            flush=True,
        )

        peak_rss = rss_mib()

        # 4. Sustained energy loop.
        print(
            f"Running sustained energy measurement for "
            f"{args.energy_s:.0f} seconds...",
            flush=True,
        )

        n_inf = 0
        last_report = time.perf_counter()

        with warnings.catch_warnings(record=True) as bw:
            warnings.simplefilter("always")

            with PowerWindow() as busy:
                with torch.inference_mode():
                    t_end = time.perf_counter() + args.energy_s

                    while time.perf_counter() < t_end:
                        model(x)
                        n_inf += 1

                        now = time.perf_counter()

                        if now - last_report >= 5.0:
                            elapsed = now - (t_end - args.energy_s)
                            print(
                                f"  energy loop: {elapsed:.0f}/"
                                f"{args.energy_s:.0f} s | "
                                f"{n_inf} inferences",
                                flush=True,
                            )
                            last_report = now

        T = busy.duration_s
        net = busy.mean_mw - idle.mean_mw

        tw = [
            str(w.message)
            for w in iw + bw
            if issubclass(w.category, RuntimeWarning)
        ]

        idle.append_to(args.out_dir / "power.log", f"{args.label} idle")
        busy.append_to(args.out_dir / "power.log", f"{args.label} inference")

        energy = net * T / n_inf if n_inf else float("nan")

        print(
            f"busy {busy.mean_mw:.0f} mW ({busy.n_samples} samples), "
            f"N={n_inf}, T={T:.2f} s, "
            f"net {net:.0f} mW -> {energy:.3f} mJ/inference",
            flush=True,
        )

        if tw:
            print("!! TELEMETRY WARNING -- rerun and document:", tw)

        if net <= 0:
            print(
                "!! Non-positive net power: board was not idle at baseline. "
                "Rerun."
            )

        row.update(
            mean_ms=st["mean"],
            p50_ms=st["p50"],
            p99_ms=st["p99"],
            min_ms=st["min"],
            max_ms=st["max"],
            idle_mw=idle.mean_mw,
            idle_samples=idle.n_samples,
            busy_mw=busy.mean_mw,
            busy_samples=busy.n_samples,
            T_s=T,
            N=n_inf,
            net_power_mw=net,
            energy_mj=energy,
            telemetry_warning=" | ".join(tw),
            peak_rss_mib=peak_rss,
        )

    # --------------------------------------------------------- accuracy ----
    if not args.skip_accuracy:
        print(
            f"Accuracy pass over {len(items)} randomly selected images...",
            flush=True,
        )

        acc = run_accuracy(
            model,
            torch,
            items,
            xyz,
            K,
            args,
            args.out_dir,
        )

        row.update(acc)

        print(
            f"MNAE {acc['mnae_pct_mean']:.2f}% "
            f"(std {acc['mnae_pct_std']:.2f}, "
            f"median {acc['mnae_pct_median']:.2f}; "
            f"mean palm size {acc['palm_px_mean']:.1f} px)"
        )

        print(
            f"2D error {acc['err2d_px_mean']:.2f} px "
            f"(PCK@10px {acc['pck_10px']:.3f}) | "
            f"root-rel MPJPE {acc['mpjpe_root_mm_mean']:.1f} mm "
            f"(axis signs {acc['world_sign']}) | "
            f"PA-MPJPE {acc['pa_mpjpe_mm_mean']:.1f} mm "
            f"(reflection allowed "
            f"{acc['pa_mpjpe_refl_mm_mean']:.1f}) | "
            f"presence rate {acc['presence_rate']:.3f}"
        )

        print(
            f"Scale check: wrist->middle-MCP GT "
            f"{acc['gt_wrist_mid_mcp_mm']:.1f} mm vs pred "
            f"{acc['pred_wrist_mid_mcp_mm']:.1f} mm; "
            f"screen units: {acc['screen_units']}"
        )

        print(
            f"3D: PA-AUC(20-50mm) {acc['pa_auc_20_50mm']:.3f} | "
            f"root-rel PCK@30mm {acc['pck3d_root_30mm']:.3f}"
        )

        if acc["pa_mpjpe_refl_mm_mean"] < 0.8 * acc["pa_mpjpe_mm_mean"]:
            print(
                "!! Reflection-allowed alignment is much better even after "
                "the sign search: check left/right handling."
            )

    append_csv(args.out_dir / "hand_results.csv", row)

    print(
        f"Appended run '{args.label}' to "
        f"{args.out_dir / 'hand_results.csv'}"
    )


if __name__ == "__main__":
    main()
