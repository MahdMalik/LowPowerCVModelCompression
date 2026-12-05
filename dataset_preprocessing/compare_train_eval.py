"""Show a random training image next to a random evaluation image (224x224),
with their ground-truth landmarks drawn on top.

  python dataset_preprocessing/compare_train_eval.py            # new pair each run
  python dataset_preprocessing/compare_train_eval.py --seed 3   # repeatable pair
  python dataset_preprocessing/compare_train_eval.py --save out.png
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATASETS = Path(__file__).resolve().parent.parent / "datasets"
SIZE = 224

# MediaPipe hand skeleton (pairs of keypoint indices).
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def pick(split, rng):
    folder = DATASETS / split / f"{SIZE}x{SIZE}"
    labels_file = next(folder.glob("*.json"))
    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    paths = sorted(p for p in (folder / "images").iterdir() if p.stem.isdigit())
    path = rng.choice(paths)
    kp = np.asarray(labels[int(path.stem)], np.float32)[:, :2]
    if kp.max() <= 1.5:          # stored normalized to [0, 1]
        kp = kp * SIZE
    return np.asarray(Image.open(path).convert("RGB")), kp, path


def draw(ax, img, kp, title):
    ax.imshow(img)
    for a, b in BONES:
        ax.plot(kp[[a, b], 0], kp[[a, b], 1], color="lime", lw=1)
    ax.scatter(kp[:, 0], kp[:, 1], s=10, color="red", zorder=3)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save", default=None, help="write the figure here instead of only showing it")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
    for ax, split, name in ((axes[0], "training_dataset", "Training"),
                            (axes[1], "evaluation_dataset", "Evaluation")):
        img, kp, path = pick(split, rng)
        draw(ax, img, kp, f"{name}: {path.name}")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
