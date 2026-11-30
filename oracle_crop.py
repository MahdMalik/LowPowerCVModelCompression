#!/usr/bin/env python3
"""Oracle (ground-truth-guided) rotated crops for the hand tracker, plus trivial baselines.

MediaPipe's tracker expects an upright, hand-centred crop (normally produced by the palm
detector). FreiHAND images are not upright. This module builds, from the ground-truth 2D
keypoints, a square crop that is
  * rotated so the wrist (joint 0) -> middle-finger MCP (joint 9) vector points UP,
  * centred on the rotated bounding box of the 21 keypoints (shifted up by shift_y),
  * `scale` times the longer side of that box.
That is an approximation of MediaPipe's landmarks-to-ROI step (scale ~2.0, shift_y -0.1).
It uses labels, so results are TRACKER-ONLY (an upper bound without a detector).
Report them separately from the full-pipeline numbers; never use them for timing.

Use in an accuracy loop (u8: HxWx3 uint8 image, gt_uv: (21,2) projected GT pixels):
    crop, T = oracle_crop(u8, gt_uv)                    # crop is 224x224x3 uint8
    ... run the model on crop -> lm (21,3) screen landmarks in crop pixels, world (21,3) ...
    lm_src, world_src = uncrop(lm, world, T)            # back to the original image frame
and then evaluate lm_src / world_src against the ground truth exactly as before
(screen units are pixels of the ORIGINAL image; world axes are the original camera frame).

CLI:
    python3 oracle_crop.py --data-dir FreiHAND_pub_v2_eval --baselines
    python3 oracle_crop.py --data-dir FreiHAND_pub_v2_eval --preview 12 --out-dir crop_preview
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE = 224


def oracle_transform(gt_uv, scale=2.0, shift_y=-0.1, out=SIZE):
    """Affine crop->source transform from GT keypoints gt_uv (21,2) in source pixels."""
    gt_uv = np.asarray(gt_uv, dtype=np.float64)
    v = gt_uv[9] - gt_uv[0]
    n = np.linalg.norm(v)
    ux, uy = (v / n) if n > 1e-6 else (0.0, -1.0)  # direction in the source that becomes "up"
    right = np.array([-uy, ux])                     # crop +x axis expressed in source coords
    down = np.array([-ux, -uy])                     # crop +y axis expressed in source coords
    rel = gt_uv - gt_uv[0]
    r = np.stack([rel @ right, rel @ down], axis=1)  # keypoints in the crop-aligned frame
    lo, hi = r.min(0), r.max(0)
    side = float((hi - lo).max())
    centre_r = (lo + hi) / 2
    centre_r[1] += shift_y * side                    # negative shift_y moves the box up
    c = gt_uv[0] + centre_r[0] * right + centre_r[1] * down
    size = max(side * scale, 8.0)
    k = size / out
    a, b = k * right[0], k * down[0]                 # x_src = a*x + b*y + c0
    d, e = k * right[1], k * down[1]                 # y_src = d*x + e*y + f0
    c0 = c[0] - (out / 2) * (a + b)
    f0 = c[1] - (out / 2) * (d + e)
    return dict(a=a, b=b, c0=c0, d=d, e=e, f0=f0, k=k, right=right, down=down, out=out)


def oracle_crop(u8, gt_uv, scale=2.0, shift_y=-0.1, out=SIZE):
    T = oracle_transform(gt_uv, scale, shift_y, out)
    img = Image.fromarray(u8).transform((out, out), Image.AFFINE,
                                        (T["a"], T["b"], T["c0"], T["d"], T["e"], T["f0"]),
                                        resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    return np.asarray(img, dtype=np.uint8), T


def to_crop(uv_src, T):
    """Source pixel coords (...,2) -> crop pixel coords."""
    M = np.array([[T["a"], T["b"]], [T["d"], T["e"]]])
    off = np.array([T["c0"], T["f0"]])
    return (np.asarray(uv_src) - off) @ np.linalg.inv(M).T


def uncrop(lm, world, T):
    """Model outputs in the crop frame -> original image frame.
    lm: (21,3) screen landmarks in crop pixels (x, y, relative depth); world: (21,3) metres."""
    lm, world = np.asarray(lm, dtype=np.float64), np.asarray(world, dtype=np.float64)
    M = np.array([[T["a"], T["b"]], [T["d"], T["e"]]])
    xy = lm[:, :2] @ M.T + np.array([T["c0"], T["f0"]])
    lm_src = np.concatenate([xy, lm[:, 2:3] * T["k"]], axis=1)   # depth scales like x,y
    R = np.stack([T["right"], T["down"]], axis=1)                # in-plane rotation back
    w_src = np.concatenate([world[:, :2] @ R.T, world[:, 2:3]], axis=1)
    return lm_src.astype(np.float32), w_src.astype(np.float32)


# ------------------------------------------------------------------ data / baselines ----
def load_gt(data_dir):
    d = Path(data_dir)
    xyz = np.array(json.load(open(d / "evaluation_xyz.json")), dtype=np.float64)
    K = np.array(json.load(open(d / "evaluation_K.json")), dtype=np.float64)
    uvw = np.einsum("nij,nkj->nki", K, xyz)
    return xyz, K, uvw[..., :2] / uvw[..., 2:3]


def mnae(pred_uv, gt_uv):
    palm = np.maximum(np.linalg.norm(gt_uv[:, 9] - gt_uv[:, 0], axis=-1), 1.0)
    return (np.linalg.norm(pred_uv - gt_uv, axis=-1) / palm[:, None]).mean(1) * 100


def trivial_baselines(gt_uv, seed=0):
    """Reference MNAEs that need no model, to judge whether a model's MNAE means anything."""
    rng = np.random.default_rng(seed)
    palm = np.maximum(np.linalg.norm(gt_uv[:, 9] - gt_uv[:, 0], axis=-1), 1.0)
    shape = ((gt_uv - gt_uv[:, :1]) / palm[:, None, None]).mean(0)           # mean hand shape (palm units)
    mean_hand = gt_uv[:, :1] + palm[:, None, None] * shape[None]             # true wrist + true scale, no rotation
    centre_hand = np.array([SIZE / 2, SIZE / 2]) + palm[:, None, None] * (shape - shape.mean(0))[None]
    rand = rng.uniform(0, SIZE, gt_uv.shape)                                 # keypoints uniform over the image
    return {"random keypoints (uniform in image)": mnae(rand, gt_uv),
            "mean hand at image centre, true scale": mnae(centre_hand, gt_uv),
            "mean hand at true wrist, true scale, unrotated": mnae(mean_hand, gt_uv)}


def draw(img_u8, pts, colour):
    im = Image.fromarray(img_u8.copy())
    dr = ImageDraw.Draw(im)
    for x, y in pts:
        dr.ellipse([x - 2, y - 2, x + 2, y + 2], outline=colour, width=1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--preview", type=int, default=0, help="save N original|crop previews")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--shift-y", type=float, default=-0.1)
    ap.add_argument("--out-dir", type=Path, default=Path("crop_preview"))
    a = ap.parse_args()
    xyz, K, uv = load_gt(a.data_dir)
    if a.baselines:
        print(f"Trivial baselines over {len(uv)} images (MNAE %, mean / median):")
        for name, v in trivial_baselines(uv).items():
            print(f"  {name:50s} {v.mean():7.2f} / {np.median(v):7.2f}")
    if a.preview:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted((a.data_dir / "rgb").glob("*.jpg"))[: a.preview]
        for p in files:
            i = int(p.stem)
            u8 = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            crop, T = oracle_crop(u8, uv[i], a.scale, a.shift_y)
            left = draw(u8, uv[i], (0, 255, 0))
            right = draw(crop, to_crop(uv[i], T), (0, 255, 0))
            canvas = Image.new("RGB", (2 * SIZE, SIZE))
            canvas.paste(left, (0, 0)); canvas.paste(right, (SIZE, 0))
            canvas.save(a.out_dir / f"{p.stem}.png")
        print(f"Saved {len(files)} previews to {a.out_dir} (left: original + GT, right: crop + GT; "
              "the hand should be upright with fingers pointing up)")


if __name__ == "__main__":
    main()
