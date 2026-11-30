#!/usr/bin/env python3
"""Draw model predictions (red) against ground truth (green) on FreiHAND images.

Reads the <label>_preds.npz written by bench_hand_torch.py and builds a
montage of the best, median and worst images by per-image MNAE.

Discovers available RGB images from disk rather than assuming image indices
are contiguous or that every numbered image exists.

    python3 overlay_preds.py --data-dir FreiHAND_pub_v2_eval \
        --preds results/pytorch_1000_preds.npz --n 6
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
S = 224


def project(xyz, K):
    uvw = np.einsum("nij,nkj->nki", K, xyz)
    return uvw[..., :2] / uvw[..., 2:3]


def draw_pose(draw, pts, colour):
    for a, b in BONES:
        draw.line([tuple(pts[a]), tuple(pts[b])], fill=colour, width=1)
    for x, y in pts:
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], outline=colour)


def tile(img_path, gt, pred, text):
    with Image.open(img_path) as source:
        im = source.convert("RGB")

    d = ImageDraw.Draw(im)
    draw_pose(d, gt, (0, 255, 0))
    draw_pose(d, pred, (255, 40, 40))
    d.rectangle([0, 0, 150, 12], fill=(0, 0, 0))
    d.text((2, 0), text, fill=(255, 255, 255))
    return im


def discover_images(rgb_dir):
    """Return {dataset_index: image_path} for images actually present."""
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"RGB image directory not found: {rgb_dir}")

    images = {}

    for path in rgb_dir.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        try:
            dataset_idx = int(path.stem)
        except ValueError:
            continue

        images[dataset_idx] = path

    return images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--n", type=int, default=6, help="images per row")
    ap.add_argument("--out", type=Path, default=Path("pred_overlays.png"))
    a = ap.parse_args()

    if a.n < 1:
        ap.error("--n must be at least 1")

    if not a.preds.is_file():
        raise FileNotFoundError(f"Prediction file not found: {a.preds}")

    # Load predictions.
    with np.load(a.preds) as z:
        idx = np.asarray(z["idx"], dtype=np.int64)
        pred = np.asarray(z["lm_px"], dtype=np.float64)
        mnae = np.asarray(z["mnae_pct"], dtype=np.float64)

    if not (len(idx) == len(pred) == len(mnae)):
        raise ValueError(
            f"Prediction arrays have inconsistent lengths: "
            f"idx={len(idx)}, lm_px={len(pred)}, mnae_pct={len(mnae)}"
        )

    if len(idx) == 0:
        raise ValueError("Prediction file contains no predictions")

    # Load ground-truth annotations.
    with (a.data_dir / "evaluation_xyz.json").open("r") as f:
        xyz = np.asarray(json.load(f), dtype=np.float64)

    with (a.data_dir / "evaluation_K.json").open("r") as f:
        K = np.asarray(json.load(f), dtype=np.float64)

    # Discover the actual images available in the dataset.
    image_paths = discover_images(a.data_dir / "rgb")

    print(f"Discovered {len(image_paths)} RGB images in {a.data_dir / 'rgb'}")

    # Match predictions to images and valid annotation indices.
    valid_rows = []
    missing_images = 0
    invalid_annotations = 0

    for row, dataset_idx in enumerate(idx):
        dataset_idx = int(dataset_idx)

        if dataset_idx not in image_paths:
            missing_images += 1
            continue

        if dataset_idx < 0 or dataset_idx >= len(xyz) or dataset_idx >= len(K):
            invalid_annotations += 1
            continue

        valid_rows.append(row)

    if not valid_rows:
        raise RuntimeError(
            "No predictions could be matched to existing RGB images and "
            "annotations. Check that --preds and --data-dir refer to the "
            "same FreiHAND evaluation set."
        )

    valid_rows = np.asarray(valid_rows, dtype=np.int64)

    valid_idx = idx[valid_rows]
    valid_pred = pred[valid_rows]
    valid_mnae = mnae[valid_rows]

    # Project ground-truth 3D joints into image coordinates.
    gt = project(xyz[valid_idx], K[valid_idx])

    # Rank only predictions with available images.
    order = np.argsort(valid_mnae)

    n = min(a.n, len(order))
    mid = len(order) // 2

    median_start = max(0, min(mid - n // 2, len(order) - n))

    rows = {
        "best": order[:n],
        "median": order[median_start:median_start + n],
        "worst": order[-n:],
    }

    # Build montage.
    canvas = Image.new("RGB", (n * S, 3 * S))

    for r, (name, selected) in enumerate(rows.items()):
        for c, i in enumerate(selected):
            dataset_idx = int(valid_idx[i])
            image_path = image_paths[dataset_idx]

            caption = f"{name} #{dataset_idx} {valid_mnae[i]:.0f}%"

            image = tile(
                image_path,
                gt[i],
                valid_pred[i],
                caption
            )

            if image.size != (S, S):
                image = image.resize((S, S))

            canvas.paste(image, (c * S, r * S))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(a.out)

    print(f"Matched {len(valid_rows)}/{len(idx)} predictions to existing images")

    if missing_images:
        print(f"Skipped {missing_images} predictions with missing RGB images")

    if invalid_annotations:
        print(
            f"Skipped {invalid_annotations} predictions with invalid "
            f"annotation indices"
        )

    print(
        f"Saved {a.out}: rows = best / median / worst by MNAE; "
        "green = ground truth, red = prediction"
    )

    print(
        f"MNAE over {len(valid_mnae)} matched images: "
        f"mean {valid_mnae.mean():.1f}%, "
        f"median {np.median(valid_mnae):.1f}%, "
        f"best {valid_mnae.min():.1f}%, "
        f"worst {valid_mnae.max():.1f}%"
    )


if __name__ == "__main__":
    main()