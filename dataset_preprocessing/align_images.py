#!/usr/bin/env python3
"""
Rotate every dataset image so the hand points upright (wrist -> middle-finger
MCP pointing straight up), pad any newly exposed area, and save the result to
a new folder. This is closer to the crop MediaPipe's landmark model expects.

Inputs
    --labels      JSON with shape [N, 21, 2], landmark X/Y in image pixels
                  (the 224x224 model-input coordinate system).
    --image-dir   Folder of images named by their JSON index, e.g.
                  00000000.jpg  <->  labels[0]. Some images may be missing;
                  indices are never shifted, so labels[i] always belongs to
                  image i.

Outputs (in --out-dir)
    00000000.png ...             aligned images (only for images that exist)
    labels_aligned.json          [N, 21, 2] landmarks in the aligned frame
                                 (all N entries; same indices as the input)
    alignment_transforms.json    [N, 2, 3] forward affine matrices
                                 (original coords -> aligned coords) so
                                 predictions can be mapped back:
                                 p_orig = inv(A) @ (p_aligned - t)
    overlay/                     (only with --overlay) aligned images with the
                                 skeleton drawn on top, to check the result

How each image is transformed
    1. Rotate about the hand so landmark 9 is directly above landmark 0.
    2. Move the centre of the rotated hand's bounding box to the centre of
       the output frame.
    3. Optionally zoom out (--scale, or --fit to shrink only as much as needed
       to keep all landmarks inside the frame with a margin).
    4. Anything outside the original image is filled with --fill (default 0,
       black).

The transform comes only from the labels, so it is the same whether or not
the image file exists.

Usage
    python align_hand_images.py
    python align_hand_images.py --fit --overlay
    python align_hand_images.py --scale 0.7 --out-dir dataset/images_aligned
    python align_images.py --parallel                 # all CPU cores
    python align_images.py --parallel --workers 6

Parallel mode (--parallel)
    The transforms are still computed in order in the main process (they
    are cheap); only reading, rotating and saving the images is spread
    over worker processes. Every image is processed exactly as in the
    default serial mode, so the output files are identical.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Each worker process imports numpy. With OpenBLAS's default of one thread
# per core, many workers can exhaust memory, so limit it before numpy loads
# (workers inherit this environment).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

WRIST = 0
MIDDLE_MCP = 9

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------

def describe(value):
    """Short description of a JSON value for error messages."""
    if isinstance(value, list):
        return f"a list of {len(value)} item(s)"

    return repr(value)[:60]


def infer_shape(value):
    """
    Describe the nesting of a JSON list as a shape string, e.g. "(3960, 21, 2)".
    Where lengths differ at one level the range is shown ("2-3"), and a level
    mixing lists with plain numbers is shown as "mixed".
    """
    dims = []
    level = [value]

    while level:
        lists = [v for v in level if isinstance(v, list)]

        if not lists:
            break

        if len(lists) != len(level):
            dims.append("mixed")
            break

        lengths = [len(v) for v in lists]
        lo, hi = min(lengths), max(lengths)

        dims.append(str(lo) if lo == hi else f"{lo}-{hi}")

        level = [x for v in lists for x in v]

    return "(" + ", ".join(dims) + ")"


def check_label_structure(data, path):
    """Raise a readable error if data is not a [N][21][2] list of numbers."""
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list, got "
                         f"{describe(data)}.")

    problems = []

    for i, sample in enumerate(data):
        if not isinstance(sample, list) or len(sample) != 21:
            problems.append(
                f"entry {i}: expected 21 landmarks, got {describe(sample)}"
            )
        else:
            for j, point in enumerate(sample):
                ok = (
                    isinstance(point, list)
                    and len(point) == 2
                    and all(
                        isinstance(v, (int, float)) and
                        not isinstance(v, bool)
                        for v in point
                    )
                )

                if not ok:
                    problems.append(
                        f"entry {i}, landmark {j}: expected [x, y], "
                        f"got {describe(point)}"
                    )
                    break

        if len(problems) >= 5:
            break

    if problems:
        raise ValueError(
            f"{path} is not shaped [N, 21, 2].\n"
            f"  Detected shape: {infer_shape(data)}  "
            f"(expected (N, 21, 2); a range like 2-3 means inconsistent "
            f"lengths)\n"
            f"  Top level: {describe(data)}\n  First problems:\n    "
            + "\n    ".join(problems)
            + "\nThe file is probably malformed or was edited by hand. "
              "Re-run the XYZ/K conversion script to regenerate it; it "
              "should report Shape: (N, 21, 2)."
        )


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    check_label_structure(data, path)

    arr = np.asarray(data, dtype=np.float64)

    if arr.ndim != 3 or arr.shape[1:] != (21, 2):
        raise ValueError(
            f"Labels must have shape [N, 21, 2]; received {arr.shape}"
        )

    if not np.isfinite(arr).all():
        raise ValueError("Labels contain NaN or infinite values.")

    return arr


def index_images(image_dir):
    """Map numeric filename stem -> path, e.g. '00000010.jpg' -> 10."""
    directory = Path(image_dir)

    if not directory.is_dir():
        raise FileNotFoundError(f"Image folder not found: {directory}")

    found = {}

    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in IMAGE_EXTS and path.stem.isdigit():
            found.setdefault(int(path.stem), path)

    return found


# ---------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------

def compute_transform(points, out_size, scale, fit, margin):
    """
    Forward affine A (2x3) mapping original pixel coords -> aligned coords.

    Returns (A, aligned_ok). aligned_ok is False when the wrist and middle
    MCP coincide, in which case no rotation is applied.
    """
    v = points[MIDDLE_MCP] - points[WRIST]
    length = math.hypot(v[0], v[1])

    if length < 1e-6:
        delta = 0.0
        aligned_ok = False
    else:
        # Angles are measured in image coords (y down). Pointing up means
        # the vector's angle is -90 degrees.
        theta = math.atan2(v[1], v[0])
        delta = -math.pi / 2.0 - theta
        aligned_ok = True

    c, s = math.cos(delta), math.sin(delta)
    rot = np.array([[c, -s], [s, c]])

    mean = points.mean(axis=0)
    rotated = (points - mean) @ rot.T

    lo = rotated.min(axis=0)
    hi = rotated.max(axis=0)
    mid = (lo + hi) / 2.0
    extent = float(np.max(hi - lo))

    zoom = scale

    if fit and extent > 1e-6:
        zoom = min(zoom, (1.0 - 2.0 * margin) * out_size / extent)

    out_center = np.array([out_size / 2.0, out_size / 2.0])

    linear = zoom * rot
    translation = out_center - zoom * mid - linear @ mean

    transform = np.zeros((2, 3))
    transform[:, :2] = linear
    transform[:, 2] = translation

    return transform, aligned_ok


def apply_transform(transform, points):
    return points @ transform[:, :2].T + transform[:, 2]


def pillow_inverse_coeffs(transform):
    """Pillow's AFFINE wants the output -> input mapping."""
    linear = transform[:, :2]
    inv = np.linalg.inv(linear)
    offset = -inv @ transform[:, 2]

    return (
        inv[0, 0], inv[0, 1], offset[0],
        inv[1, 0], inv[1, 1], offset[1],
    )


# ---------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------

def draw_skeleton(image, points):
    out = image.copy()
    draw = ImageDraw.Draw(out)

    for a, b in HAND_CONNECTIONS:
        draw.line(
            [tuple(points[a]), tuple(points[b])],
            fill=(0, 255, 0),
            width=1
        )

    for x, y in points:
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 0, 0))

    return out


# ---------------------------------------------------------------------
# Per-image work (runs in a worker process with --parallel)
# ---------------------------------------------------------------------

def align_one(task):
    """
    Rotate and save one image. task is
    (idx, path, coeffs, points, size, fill, out_dir, overlay_dir), where
    points are the aligned landmarks (only used for the overlay) and
    overlay_dir is None without --overlay.
    Returns (idx, "saved" | "wrong_size").
    """
    idx, path, coeffs, points, size, fill, out_dir, overlay_dir = task

    image = Image.open(path).convert("RGB")

    if image.size != (size, size):
        return idx, "wrong_size"

    aligned = image.transform(
        (size, size),
        Image.AFFINE,
        coeffs,
        resample=Image.BILINEAR,
        fillcolor=fill
    )

    aligned.save(Path(out_dir) / f"{idx:08d}.png")

    if overlay_dir is not None:
        draw_skeleton(aligned, points).save(
            Path(overlay_dir) / f"{idx:08d}.png"
        )

    return idx, "saved"


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Rotate hand images upright using landmark labels."
    )

    parser.add_argument(
        "--labels",
        default="evaluation_mediapipe_relative.json",
        help="JSON [N,21,2] in pixel coordinates."
    )
    parser.add_argument(
        "--image-dir",
        default="dataset/images",
        help="Folder of images named 00000000.jpg, 00000001.jpg, ..."
    )
    parser.add_argument(
        "--out-dir",
        default="dataset/images_aligned",
        help="Folder for aligned images, labels and transforms."
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Image size in pixels (input and output are square)."
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Zoom factor applied after rotation (<1 zooms out)."
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Also shrink as needed so every landmark stays inside the "
             "frame (never enlarges)."
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.1,
        help="With --fit, fraction of the frame kept empty on each side."
    )
    parser.add_argument(
        "--fill",
        type=int,
        default=0,
        help="Grey value (0-255) for padded areas (default 0 = black)."
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Also save images with the aligned skeleton drawn on them."
    )

    parser.add_argument(
        "--index-offset",
        type=int,
        default=0,
        help="Offset added to each JSON index to find its corresponding image."
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Process the images in several worker processes (same output, "
             "much faster on large datasets)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="With --parallel, number of worker processes (default: all "
             "CPU cores)."
    )

    args = parser.parse_args()

    if not 0.0 <= args.margin < 0.5:
        raise ValueError("--margin must be in [0, 0.5).")

    if args.workers is not None and not args.parallel:
        raise ValueError("--workers only applies with --parallel.")

    if args.workers is not None and args.workers < 1:
        raise ValueError("--workers must be at least 1.")

    labels = load_labels(args.labels)
    n = len(labels)

    images = index_images(args.image_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay_dir = out_dir / "overlay"

    if args.overlay:
        overlay_dir.mkdir(exist_ok=True)

    print(f"Labels:  {n} entries, shape {tuple(labels.shape)}")
    print(f"Images:  {len(images)} found in {args.image_dir}")

    extra = sorted(i for i in images if i >= n)

    if extra:
        print(
            f"  Note: {len(extra)} image(s) have an index beyond the "
            f"labels and are ignored (first: {extra[:5]})."
        )

    aligned_labels = np.zeros_like(labels)
    transforms = np.zeros((n, 2, 3))

    fill = (args.fill, args.fill, args.fill)
    tasks = []

    saved = 0
    missing = []
    wrong_size = []
    degenerate = []
    out_of_frame = 0
    max_angle_error = 0.0

    for idx in range(n):
        points = labels[idx]

        transform, ok = compute_transform(
            points, args.size, args.scale, args.fit, args.margin
        )

        new_points = apply_transform(transform, points)

        aligned_labels[idx] = new_points
        transforms[idx] = transform

        if not ok:
            degenerate.append(idx)
        else:
            v = new_points[MIDDLE_MCP] - new_points[WRIST]
            deviation = abs(math.degrees(math.atan2(v[0], -v[1])))
            max_angle_error = max(max_angle_error, deviation)

        inside = (
            (new_points >= 0).all() and (new_points <= args.size).all()
        )

        if not inside:
            out_of_frame += 1

        image_idx = idx + args.index_offset
        path = images.get(image_idx)
        
        if path is None:
            missing.append(idx)
            continue

        tasks.append((
            idx, str(path), pillow_inverse_coeffs(transform), new_points,
            args.size, fill, str(out_dir),
            str(overlay_dir) if args.overlay else None
        ))

    def record(results):
        count = 0

        for idx, status in results:
            if status == "wrong_size":
                wrong_size.append(idx)
                continue

            count += 1

            if count % 500 == 0:
                print(f"  ... {count} images written")

        return count

    if args.parallel:
        workers = args.workers or os.cpu_count() or 1
        print(f"Processing {len(tasks)} images with {workers} worker "
              "processes...")

        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunk = max(1, min(64, len(tasks) // (workers * 4) or 1))
            saved = record(pool.map(align_one, tasks, chunksize=chunk))
    else:
        saved = record(align_one(t) for t in tasks)

    wrong_size.sort()

    with open(out_dir / "labels_aligned.json", "w") as f:
        json.dump(np.round(aligned_labels, 4).tolist(), f)

    with open(out_dir / "alignment_transforms.json", "w") as f:
        json.dump(np.round(transforms, 6).tolist(), f)

    print("\n================ Summary ================")
    print(f"Aligned images saved:        {saved}")
    print(f"Missing images (skipped):    {len(missing)}", end="")
    print(f"  e.g. {missing[:5]}" if missing else "")

    if wrong_size:
        print(
            f"Wrong image size (skipped):  {len(wrong_size)}  "
            f"e.g. {wrong_size[:5]} (expected {args.size}x{args.size})"
        )

    if degenerate:
        print(
            f"No rotation applied (wrist == middle MCP): "
            f"{len(degenerate)}  e.g. {degenerate[:5]}"
        )

    print(
        f"Samples with a landmark outside the frame: {out_of_frame} of {n}"
        + ("  (try --fit or a smaller --scale)" if out_of_frame else "")
    )
    print(
        f"Max wrist->MCP deviation from vertical: {max_angle_error:.6f} deg"
    )
    print(f"\nOutput folder: {out_dir}")
    print(f"  labels_aligned.json        [{n}, 21, 2]")
    print(f"  alignment_transforms.json  [{n}, 2, 3]")
    print(
        "\nEvaluate with:\n"
        f"  python <eval_script>.py --labels {out_dir / 'labels_aligned.json'}"
        f" --image-dir {out_dir}"
    )


if __name__ == "__main__":
    main()