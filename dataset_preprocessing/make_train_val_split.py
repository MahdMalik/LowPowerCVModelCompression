#!/usr/bin/env python3
"""
Randomly sample a training subset and a disjoint validation subset from
datasets/training_dataset, and write each as its own dataset with
contiguous, zero-based indices.

Source (default: datasets/training_dataset)
    images/00000000.png ...                 one image per label index
    training_mediapipe_relative_rotated.json [N, 21, 2] labels

Outputs (defaults, relative to the repo root)
    datasets/training_new_dataset/
        images/00000000.png ... 00004999.png
        training_new_mediapipe_relative_rotated.json   [5000, 21, 2]
        source_indices.json                            [5000] original index
    datasets/validation_dataset/
        images/00000000.png ... 00000499.png
        validation_mediapipe_relative_rotated.json     [500, 21, 2]
        source_indices.json                            [500] original index

labels[i] always belongs to images/{i:08d}.png, with no gaps.
source_indices.json maps each new index back to the source index, so a
sample can always be traced to its original image and label.

The two subsets never share a source index. Only source samples that have
both an image and a label are eligible. The same --seed always gives the
same split.

Usage (from anywhere):
    python make_train_val_split.py
    python make_train_val_split.py --train-count 5000 --val-count 500 --seed 0
    python make_train_val_split.py --overwrite
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS = REPO_ROOT / "datasets"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_labels_file(source_dir):
    candidates = sorted(source_dir.glob("*.json"))

    if len(candidates) != 1:
        sys.exit(
            f"Expected exactly one labels JSON in {source_dir}, found "
            f"{[c.name for c in candidates]}. Pass --labels explicitly."
        )

    return candidates[0]


def index_images(image_dir):
    """Map numeric filename stem -> path, e.g. 00000010.png -> 10."""
    if not image_dir.is_dir():
        sys.exit(f"Image folder not found: {image_dir}")

    found = {}

    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() in IMAGE_EXTS and path.stem.isdigit():
            found.setdefault(int(path.stem), path)

    return found


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    arr = np.asarray(labels, dtype=np.float64)

    if arr.ndim != 3 or arr.shape[1:] != (21, 2):
        sys.exit(f"{path}: labels must be shaped [N, 21, 2]; got {arr.shape}")

    if not np.isfinite(arr).all():
        sys.exit(f"{path}: labels contain NaN or infinite values.")

    # Keep the original Python lists so values are written back unchanged.
    return labels


def prepare_output_dir(out_dir, overwrite):
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            sys.exit(
                f"{out_dir} already exists and is not empty. "
                "Use --overwrite to replace it."
            )

        shutil.rmtree(out_dir)

    (out_dir / "images").mkdir(parents=True, exist_ok=True)


def write_subset(name, out_dir, source_indices, labels, images, overwrite):
    prepare_output_dir(out_dir, overwrite)

    subset_labels = []

    for new_idx, src_idx in enumerate(source_indices):
        src_path = images[src_idx]
        shutil.copy2(
            src_path,
            out_dir / "images" / f"{new_idx:08d}{src_path.suffix.lower()}"
        )
        subset_labels.append(labels[src_idx])

        if (new_idx + 1) % 1000 == 0:
            print(f"  {name}: {new_idx + 1} images copied")

    labels_path = out_dir / f"{name}_mediapipe_relative_rotated.json"

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(subset_labels, f)

    with open(out_dir / "source_indices.json", "w", encoding="utf-8") as f:
        json.dump([int(i) for i in source_indices], f)

    return labels_path


def verify_subset(out_dir, labels_path, source_indices, labels):
    """Re-read what was written and check counts, gaps and label values."""
    written = index_images(out_dir / "images")
    n = len(source_indices)

    if sorted(written) != list(range(n)):
        sys.exit(f"Verification failed: {out_dir} images are not 0..{n - 1}.")

    with open(labels_path, "r", encoding="utf-8") as f:
        written_labels = json.load(f)

    if len(written_labels) != n:
        sys.exit(f"Verification failed: {labels_path} has "
                 f"{len(written_labels)} entries, expected {n}.")

    for new_idx, src_idx in enumerate(source_indices):
        if written_labels[new_idx] != labels[src_idx]:
            sys.exit(f"Verification failed: label {new_idx} in {labels_path} "
                     f"does not match source label {src_idx}.")


def main():
    parser = argparse.ArgumentParser(
        description="Sample disjoint training and validation datasets."
    )
    parser.add_argument("--source", type=Path,
                        default=DATASETS / "training_dataset",
                        help="Source dataset folder (with images/ and a JSON).")
    parser.add_argument("--labels", type=Path, default=None,
                        help="Source labels JSON (default: the only *.json "
                             "in --source).")
    parser.add_argument("--train-out", type=Path,
                        default=DATASETS / "training_new_dataset")
    parser.add_argument("--val-out", type=Path,
                        default=DATASETS / "validation_dataset")
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed; the same seed gives the same split.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace output folders if they already exist.")
    args = parser.parse_args()

    labels_path = args.labels or find_labels_file(args.source)
    labels = load_labels(labels_path)
    images = index_images(args.source / "images")

    eligible = np.array(
        sorted(i for i in images if 0 <= i < len(labels)), dtype=np.int64
    )

    print(f"Source labels: {labels_path} ({len(labels)} entries)")
    print(f"Source images: {len(images)} in {args.source / 'images'}")
    print(f"Eligible samples (image + label): {len(eligible)}")

    needed = args.train_count + args.val_count

    if args.train_count <= 0 or args.val_count <= 0:
        sys.exit("--train-count and --val-count must be positive.")

    if needed > len(eligible):
        sys.exit(f"Need {needed} samples but only {len(eligible)} are eligible.")

    # One permutation, split into two non-overlapping slices.
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(eligible)[:needed]

    # Sorted so each new dataset keeps the source order.
    train_idx = np.sort(chosen[:args.train_count])
    val_idx = np.sort(chosen[args.train_count:])

    assert not set(train_idx.tolist()) & set(val_idx.tolist())

    for name, out_dir, idx in (
        ("training_new", args.train_out, train_idx),
        ("validation", args.val_out, val_idx),
    ):
        print(f"\nWriting {name}: {len(idx)} samples -> {out_dir}")
        written_labels = write_subset(
            name, out_dir, idx.tolist(), labels, images, args.overwrite
        )
        verify_subset(out_dir, written_labels, idx.tolist(), labels)
        print(f"  Verified: images 0..{len(idx) - 1}, labels {written_labels.name}")

    print("\nDone.")
    print(f"  Seed: {args.seed}")
    print(f"  Training:   {len(train_idx)} samples in {args.train_out}")
    print(f"  Validation: {len(val_idx)} samples in {args.val_out}")
    print("  Overlap between the two: 0 source samples")


if __name__ == "__main__":
    main()
