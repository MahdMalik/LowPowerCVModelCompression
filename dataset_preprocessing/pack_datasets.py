#!/usr/bin/env python3
"""
Pack the datasets into one zip per (dataset, resolution), for uploading to
Google Drive and unzipping on Colab.

    python dataset_preprocessing/pack_datasets.py
    python dataset_preprocessing/pack_datasets.py --sizes 96 --datasets training_dataset
    python dataset_preprocessing/pack_datasets.py --out-dir "G:/My Drive/lowpower_zips"

Output (default: dataset_zips/ in the repo root)
    training_dataset_224x224.zip, training_dataset_160x160.zip, ...
    validation_dataset_224x224.zip, ...

Each zip holds paths relative to datasets/, e.g.
    training_dataset/96x96/images/00000000.png
    training_dataset/96x96/training_new_mediapipe_relative_rotated.json
so unzipping every zip into one folder (e.g. /content/datasets) rebuilds the
same layout as datasets/ here. The dataset-level source_indices.json goes
into every zip of that dataset (it is tiny), so any single zip is complete.

Files are STORED, not compressed: PNGs are already compressed, so deflate
would only slow down packing and unzipping.

Each zip is written to a .part file, re-opened and checked (entry count,
image indices 0..N-1 with no gaps, one labels JSON, CRC of every file),
then renamed. A zip that exists is never replaced without --overwrite.
"""

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS = REPO_ROOT / "datasets"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def resolution_dirs(dataset_dir, sizes):
    found = []

    for d in sorted(dataset_dir.iterdir()):
        if not d.is_dir() or "x" not in d.name:
            continue
        h, _, w = d.name.partition("x")
        if not (h.isdigit() and w.isdigit()):
            continue
        if sizes and int(h) not in sizes:
            continue
        found.append(d)

    return found


def files_for(res_dir):
    images = sorted(p for p in (res_dir / "images").iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and p.stem.isdigit())
    jsons = sorted(res_dir.glob("*.json"))
    extra = sorted(res_dir.parent.glob("*.json"))   # e.g. source_indices.json
    return images, jsons, extra


def verify(path, res_dir, n_images, labels_name):
    """Re-open the zip and check its contents."""
    prefix = f"{res_dir.parent.name}/{res_dir.name}/"

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        bad = z.testzip()

        if bad is not None:
            return f"CRC error in {bad}"

        stems = sorted(int(Path(n).stem) for n in names
                       if n.startswith(prefix + "images/"))
        has_gaps = stems != list(range(len(stems)))

        if len(stems) != n_images or has_gaps:
            return (f"expected images 0..{n_images - 1}, found {len(stems)}"
                    + (" with gaps" if has_gaps else ""))

        labels = [n for n in names
                  if n.startswith(prefix) and n.endswith(".json")]

        if labels != [prefix + labels_name]:
            return f"expected one labels JSON, found {labels}"

        with z.open(prefix + labels_name) as f:
            count = len(json.load(f))

        if count != n_images:
            return f"labels have {count} entries for {n_images} images"

    return None


def main():
    parser = argparse.ArgumentParser(
        description="Zip each dataset resolution for upload.")
    parser.add_argument("--datasets", nargs="+",
                        default=["training_dataset", "validation_dataset"],
                        help="Dataset folders in datasets/ (default: "
                             "training_dataset validation_dataset).")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="Only these resolutions (default: all).")
    parser.add_argument("--out-dir", type=Path,
                        default=REPO_ROOT / "dataset_zips")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    jobs = []

    for name in args.datasets:
        ds = DATASETS / name

        if not ds.is_dir():
            sys.exit(f"Dataset not found: {ds}")

        for res_dir in resolution_dirs(ds, args.sizes):
            jobs.append(res_dir)

    if not jobs:
        sys.exit("Nothing to pack.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for res_dir in jobs:
        out = args.out_dir / f"{res_dir.parent.name}_{res_dir.name}.zip"

        if out.exists() and not args.overwrite:
            sys.exit(f"{out} already exists. Use --overwrite to replace it.")

    for res_dir in jobs:
        out = args.out_dir / f"{res_dir.parent.name}_{res_dir.name}.zip"
        part = out.with_suffix(".zip.part")
        images, jsons, extra = files_for(res_dir)

        if len(jsons) != 1:
            sys.exit(f"{res_dir}: expected one labels JSON, found "
                     f"{[j.name for j in jsons]}")

        start = time.perf_counter()

        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED,
                             allowZip64=True) as z:
            for p in images + jsons + extra:
                z.write(p, p.relative_to(DATASETS).as_posix())

        problem = verify(part, res_dir, len(images), jsons[0].name)

        if problem:
            sys.exit(f"Verification failed for {out.name}: {problem} "
                     f"(kept as {part})")

        os.replace(part, out)
        print(f"  {out.name}: {len(images)} images, "
              f"{out.stat().st_size / 2**20:.0f} MiB, verified "
              f"({time.perf_counter() - start:.0f} s)")

    print(f"\nWrote {len(jobs)} zip(s) to {args.out_dir}")
    print("On Colab, unzip them all into one folder, e.g.\n"
          "  !unzip -q /content/drive/MyDrive/<folder>/<zip> -d "
          "/content/datasets")


if __name__ == "__main__":
    main()
