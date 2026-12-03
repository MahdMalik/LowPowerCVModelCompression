#!/usr/bin/env python3
"""
Create lower-resolution copies of every dataset in datasets/.

For each dataset folder in datasets/ (e.g. training_dataset) and each target
size, this writes

    datasets_true/<dataset>/<S>x<S>/
        images/<same file names>.png    resized to S x S
        <labels>.json                   landmark pixels scaled by S / 224
        <other>.json                    copied unchanged (e.g. source_indices)

Image file names are kept exactly, so labels[i] still belongs to image i,
including datasets whose numbering has gaps (evaluation_dataset).

Labels
    Any JSON shaped [N, 21, 2] is treated as landmark pixel coordinates in
    the source image and multiplied by S / source_size. This assumes the
    usual continuous convention (the image spans 0..source_size, as in
    MediaPipe's x / width normalization), which matches how Pillow resizes.

Images
    Resized with area averaging by default (--resample), which is the
    least aliased choice for downscaling. Saved as PNG (lossless).

Safety
    Before writing, the free disk space is compared with an estimate of the
    output size; the run stops if it will not fit. Existing output folders
    are never replaced unless --overwrite is given.

Usage
    python make_resolutions.py
    python make_resolutions.py --sizes 224 160 128 96      # also copy 224
    python make_resolutions.py --datasets training_dataset --overwrite
    python make_resolutions.py --limit 20 --out-root some/test/folder
"""

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Every worker process imports numpy. With OpenBLAS's default of one thread
# per core, many workers exhaust memory, so limit it before numpy loads.
# (Worker processes inherit this environment.)
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

RESAMPLE = {
    "area": Image.BOX,
    "bilinear": Image.BILINEAR,
    "lanczos": Image.LANCZOS,
}


# ---------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------

def list_images(image_dir):
    return sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and p.stem.isdigit()
    )


def is_landmark_json(data):
    """True for a non-empty [N, 21, 2] list of numbers."""
    try:
        arr = np.asarray(data, dtype=np.float64)
    except (ValueError, TypeError):
        return False

    return arr.ndim == 3 and arr.shape[1:] == (21, 2) and len(arr) > 0


def find_datasets(root, names):
    if names:
        folders = [root / n for n in names]
    else:
        folders = sorted(p for p in root.iterdir() if p.is_dir())

    datasets = []

    for folder in folders:
        if not (folder / "images").is_dir():
            if names:
                sys.exit(f"{folder} has no images/ folder.")
            print(f"Skipping {folder.name}: no images/ folder.")
            continue

        jsons = sorted(folder.glob("*.json"))
        label_files = []

        for path in jsons:
            with open(path, "r", encoding="utf-8") as f:
                if is_landmark_json(json.load(f)):
                    label_files.append(path)

        if not label_files:
            sys.exit(f"{folder} has no [N, 21, 2] labels JSON.")

        datasets.append({
            "name": folder.name,
            "dir": folder,
            "images": list_images(folder / "images"),
            "label_files": label_files,
            "other_files": [p for p in jsons if p not in label_files],
        })

    return datasets


# ---------------------------------------------------------------------
# Work
# ---------------------------------------------------------------------

def resize_one(task):
    """Open one source image once and write every target size."""
    src_path, targets, source_size, resample = task

    with Image.open(src_path) as img:
        img = img.convert("RGB")

        if img.size != (source_size, source_size):
            return f"{src_path}: is {img.size[0]}x{img.size[1]}, " \
                   f"expected {source_size}x{source_size}"

        for size, out_dir in targets:
            out = img if size == source_size else img.resize(
                (size, size), resample=RESAMPLE[resample]
            )
            out.save(out_dir / "images" / f"{src_path.stem}.png")

    return None


def scale_labels(path, factor):
    with open(path, "r", encoding="utf-8") as f:
        arr = np.asarray(json.load(f), dtype=np.float64)

    return np.round(arr * factor, 4).tolist()


def estimate_bytes(datasets, sizes, source_size, limit):
    """PNG size scales roughly with pixel count; add 15% headroom."""
    total = 0

    for ds in datasets:
        images = ds["images"][:limit] if limit else ds["images"]
        src_bytes = sum(p.stat().st_size for p in images)

        for size in sizes:
            total += src_bytes * (size / source_size) ** 2

    return int(total * 1.15)


def verify(out_dir, src_images, size, label_files, factor, source_labels):
    written = list_images(out_dir / "images")

    if [p.stem for p in written] != [p.stem for p in src_images]:
        sys.exit(f"Verification failed: {out_dir} image names differ "
                 "from the source.")

    for p in (written[0], written[-1]):
        with Image.open(p) as img:
            if img.size != (size, size):
                sys.exit(f"Verification failed: {p} is {img.size}.")

    for label_file in label_files:
        with open(out_dir / label_file.name, "r", encoding="utf-8") as f:
            scaled = np.asarray(json.load(f), dtype=np.float64)

        expected = source_labels[label_file.name] * factor

        if scaled.shape != expected.shape or \
                np.abs(scaled - expected).max() > 1e-3:
            sys.exit(f"Verification failed: {out_dir / label_file.name} "
                     "is not the source labels scaled correctly.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Create lower-resolution copies of each dataset."
    )
    parser.add_argument("--source-root", type=Path,
                        default=REPO_ROOT / "datasets")
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "datasets_true")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[160, 128, 96])
    parser.add_argument("--source-size", type=int, default=224)
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Only these dataset folder names "
                             "(default: every folder in --source-root).")
    parser.add_argument("--resample", choices=sorted(RESAMPLE),
                        default="area")
    parser.add_argument("--workers", type=int,
                        default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N images per dataset "
                             "(for a quick test run).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing output folders.")
    args = parser.parse_args()

    sizes = sorted(set(args.sizes), reverse=True)

    if any(s <= 0 or s > args.source_size for s in sizes):
        sys.exit(f"Sizes must be between 1 and {args.source_size}.")

    datasets = find_datasets(args.source_root, args.datasets)

    # -------------------------------------------------------------
    # Check disk space and existing outputs before writing anything
    # -------------------------------------------------------------

    # Measure free space on the drive that will hold the output, without
    # creating anything yet.
    existing = args.out_root.resolve()

    while not existing.exists():
        existing = existing.parent

    needed = estimate_bytes(datasets, sizes, args.source_size, args.limit)
    free = shutil.disk_usage(existing).free

    print(f"Datasets: {[d['name'] for d in datasets]}")
    print(f"Sizes:    {sizes}  (from {args.source_size}x{args.source_size})")
    print(f"Estimated output: {needed / 2**20:.0f} MiB, "
          f"free: {free / 2**20:.0f} MiB")

    if needed > free:
        sys.exit("Not enough free disk space. Free up space or use "
                 "--out-root on another drive.")

    for ds in datasets:
        for size in sizes:
            out_dir = args.out_root / ds["name"] / f"{size}x{size}"

            if out_dir.exists() and any(out_dir.iterdir()) \
                    and not args.overwrite:
                sys.exit(f"{out_dir} already exists. "
                         "Use --overwrite to replace it.")

    # -------------------------------------------------------------
    # Write
    # -------------------------------------------------------------

    for ds in datasets:
        images = ds["images"][:args.limit] if args.limit else ds["images"]
        targets = []

        print(f"\n{ds['name']}: {len(images)} images")

        source_labels = {}

        for label_file in ds["label_files"]:
            with open(label_file, "r", encoding="utf-8") as f:
                source_labels[label_file.name] = np.asarray(
                    json.load(f), dtype=np.float64
                )

        for size in sizes:
            out_dir = args.out_root / ds["name"] / f"{size}x{size}"

            if out_dir.exists():
                shutil.rmtree(out_dir)

            (out_dir / "images").mkdir(parents=True)
            targets.append((size, out_dir))

            factor = size / args.source_size

            for label_file in ds["label_files"]:
                with open(out_dir / label_file.name, "w",
                          encoding="utf-8") as f:
                    json.dump(scale_labels(label_file, factor), f)

            for other in ds["other_files"]:
                shutil.copy2(other, out_dir / other.name)

        tasks = [
            (p, targets, args.source_size, args.resample) for p in images
        ]

        done = 0

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for error in pool.map(resize_one, tasks, chunksize=32):
                if error:
                    sys.exit(f"ERROR: {error}")

                done += 1

                if done % 1000 == 0:
                    print(f"  {done} / {len(images)}")

        for size, out_dir in targets:
            verify(out_dir, images, size, ds["label_files"],
                   size / args.source_size, source_labels)
            print(f"  {size}x{size}: verified -> {out_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
