#!/usr/bin/env python3
"""
Recovery fine-tune of a float .tflite hand-landmark model, driven by a JSON
config. Meant to run on a GPU machine (Colab), launched from a shell or a
notebook cell:

    !python full_pipeline/fine_tune.py --config runs/configs/finetune_96.json
    !python full_pipeline/fine_tune.py --config ... --smoke     # 2-min test

Normally resolution_pipeline.py writes the config and runs this for you.

What it does
    1. Makes sure the training / validation set for the resolution is on
       local disk; if not, copies <split>_<S>x<S>.zip from "zip_dir" (your
       Google Drive folder) and unzips it into "datasets_root".
    2. Builds an exact PyTorch twin of input_tflite (tflite_torch.py) and
       checks it gives the same outputs as the .tflite (max |diff| <= 0.01
       px) before any training.
    3. Trains with AdamW, warmup + cosine LR, the MNAE loss (with the palm
       length clamped, see below), evaluating validation MNAE every
       eval_every_steps and keeping the best weights (early stopping).
    4. Writes the best weights
         output_tflite   same graph as input_tflite, new weights
         output_pt       torch.export program (loads with
                         torch.export.load, no class needed)
       and checks the written .tflite against the PyTorch model again.
    5. Writes <output_pt stem>_history.json (config, every evaluation,
       best step, before/after validation MNAE).

Early stopping
    Validation MNAE (mean over images, the reported metric) is measured at
    the end of every epoch (or every eval_every_steps, if set). A result
    counts as an improvement only if it beats the best so far by more than
    min_delta percentage points. Training stops after `patience` (default 3)
    evaluations in a row without an improvement, or at max_epochs. The best
    epoch's weights are kept, not the last ones.

Loss
    Per image: mean |pred - label| over the 21 x/y points, divided by
    max(wrist->MCP9 length, palm_floor_fraction * S). The clamp only affects
    the few images with tiny palms (about 4% at 0.1), which would otherwise
    dominate the gradient. Reported MNAE is always the unclamped metric.

Resuming
    If checkpoint_dir is set (put it on Drive), the training state is saved
    there at every evaluation. Rerunning the same config after a Colab
    disconnect continues from the last evaluation.

    Each checkpoint stores a fingerprint: a hash of the input .tflite and of
    every setting that affects training (FINGERPRINT_KEYS). If it differs
    on a rerun (new config or new source model), the old checkpoint is
    renamed to last.stale-<time>.pt and training starts fresh. A finished
    run (early stop or max_epochs) is marked as such; rerunning it skips
    training and only rewrites the outputs from the saved best weights.

Config keys (defaults in DEFAULTS below)
    resolution, input_tflite, output_tflite, output_pt   (required)
    datasets_root, zip_dir, train_count, train_subset ("random" | "first"),
    seed, lr, weight_decay, batch_size, max_epochs, warmup_fraction,
    eval_every_steps, patience, min_delta, palm_floor_fraction,
    augment {brightness, contrast, hflip}, checkpoint_dir, amp,
    load_workers
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "dataset_preprocessing"))   # tflite_torch.py

DEFAULTS = {
    "datasets_root": str(REPO_ROOT / "datasets"),
    "zip_dir": None,
    "train_count": None,            # None = all
    "train_subset": "random",
    "seed": 0,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 10,
    "warmup_fraction": 0.05,
    "eval_every_steps": None,       # None = once per epoch
    "patience": 3,                  # evaluations (= epochs) without improvement
    "min_delta": 0.05,              # percentage points of MNAE
    "palm_floor_fraction": 0.1,
    "augment": {"brightness": 0.15, "contrast": 0.15, "hflip": False},
    "checkpoint_dir": None,
    "amp": False,
    "load_workers": 8,
}

SPLITS = {"train": "training_dataset", "val": "validation_dataset"}

# Settings that change what training does. Paths, data locations and
# load_workers are left out: moving files must not invalidate a checkpoint.
FINGERPRINT_KEYS = (
    "resolution", "train_count", "train_subset", "seed", "lr",
    "weight_decay", "batch_size", "max_epochs", "warmup_fraction",
    "eval_every_steps", "patience", "min_delta", "palm_floor_fraction",
    "augment", "amp",
)


def run_fingerprint(cfg):
    """Hash of the input model bytes + the training settings."""
    import hashlib

    h = hashlib.sha256()
    h.update(Path(cfg["input_tflite"]).read_bytes())
    settings = {k: cfg.get(k) for k in FINGERPRINT_KEYS}
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

def ensure_dataset(datasets_root, zip_dir, split_dir, size):
    """Return the <root>/<split>/<S>x<S> folder, unzipping it if needed."""
    folder = Path(datasets_root) / split_dir / f"{size}x{size}"

    if (folder / "images").is_dir() and any(folder.glob("*.json")):
        return folder

    if not zip_dir:
        sys.exit(f"{folder} is missing and no zip_dir is configured.")

    src = Path(zip_dir) / f"{split_dir}_{size}x{size}.zip"
    if not src.is_file():
        sys.exit(f"{folder} is missing and {src} does not exist.")

    # Copy first: unzipping straight from the Drive mount is much slower.
    local = Path("/content") if Path("/content").is_dir() \
        else Path(datasets_root)
    local.mkdir(parents=True, exist_ok=True)
    tmp = local / src.name

    start = time.perf_counter()
    print(f"Fetching {src.name} ({src.stat().st_size / 2**20:.0f} MiB)...")
    shutil.copy(src, tmp)

    with zipfile.ZipFile(tmp) as z:
        z.extractall(datasets_root)

    tmp.unlink()
    print(f"  unzipped to {folder} in {time.perf_counter() - start:.0f} s")

    if not (folder / "images").is_dir():
        sys.exit(f"{src.name} did not contain {split_dir}/{size}x{size}/.")

    return folder


def load_split(folder, count=None, subset="random", seed=0, workers=8):
    """Images as uint8 [N, S, S, 3] and labels as float32 [N, 21, 2]."""
    from PIL import Image

    jsons = sorted(folder.glob("*.json"))
    if len(jsons) != 1:
        sys.exit(f"{folder}: expected one labels JSON, found "
                 f"{[j.name for j in jsons]}")

    with open(jsons[0], "r", encoding="utf-8") as f:
        labels = np.asarray(json.load(f), np.float32)

    paths = sorted(p for p in (folder / "images").iterdir()
                   if p.stem.isdigit())
    index = np.array([int(p.stem) for p in paths])

    if count is not None and count < len(index):
        if subset == "first":
            pick = np.arange(count)
        else:
            pick = np.sort(np.random.default_rng(seed)
                           .choice(len(index), count, replace=False))
        paths = [paths[i] for i in pick]
        index = index[pick]

    def read(p):
        return np.asarray(Image.open(p).convert("RGB"), np.uint8)

    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        images = np.stack(list(pool.map(read, paths)))

    print(f"  loaded {len(paths)} images from {folder} "
          f"({time.perf_counter() - start:.0f} s)")
    return images, labels[index], index


# ---------------------------------------------------------------------
# Metric / loss
# ---------------------------------------------------------------------

def mnae_per_image(pred, gt, palm_floor=None):
    """pred, gt: [N, 21, 2] tensors. Per-image MNAE in percent."""
    import torch

    palm = torch.linalg.norm(gt[:, 9] - gt[:, 0], dim=1)
    palm = torch.clamp(palm, min=palm_floor if palm_floor else 1e-8)
    return (pred - gt).abs().mean(dim=(1, 2)) / palm * 100.0


def evaluate(net, images, labels, batch=256):
    """Unclamped validation MNAE stats (percent)."""
    import torch

    net.eval()
    errs = []

    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = images[i:i + batch].float() / 255.0
            pred = net(x).reshape(-1, 21, 2)
            errs.append(mnae_per_image(pred, labels[i:i + batch]))

    net.train()
    e = torch.cat(errs).cpu().numpy()
    return {"mean": float(e.mean()), "median": float(np.median(e)),
            "p90": float(np.percentile(e, 90))}


def augment_batch(x, y, size, aug, gen):
    """x: float [B, S, S, 3] in [0, 1]; y: [B, 21, 2]. Photometric + flip."""
    import torch

    b = x.shape[0]

    if aug.get("brightness"):
        x = x + (torch.rand(b, 1, 1, 1, device=x.device, generator=gen)
                 * 2 - 1) * aug["brightness"]

    if aug.get("contrast"):
        c = 1 + (torch.rand(b, 1, 1, 1, device=x.device, generator=gen)
                 * 2 - 1) * aug["contrast"]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * c + mean

    if aug.get("hflip"):
        flip = torch.rand(b, device=x.device, generator=gen) < 0.5
        if flip.any():
            x = x.clone()
            y = y.clone()
            x[flip] = x[flip].flip(2)
            y[flip, :, 0] = size - y[flip, :, 0]      # continuous coords

    return x.clamp(0, 1), y


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def load_config(path, smoke):
    with open(path, "r", encoding="utf-8") as f:
        user = json.load(f)

    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v

    for key in ("resolution", "input_tflite", "output_tflite", "output_pt"):
        if key not in cfg:
            sys.exit(f"Config is missing {key!r}.")

    for key in ("input_tflite", "output_tflite", "output_pt"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else REPO_ROOT / p)

    if smoke:
        cfg.update(train_count=256, max_epochs=2, eval_every_steps=2,
                   patience=100, checkpoint_dir=None, smoke=True)

    return cfg


def main():
    parser = argparse.ArgumentParser(description="Recovery fine-tune.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny run (256 images, 8 steps) to check that "
                             "everything works; outputs get a _smoke suffix.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.smoke)

    import torch
    from tflite_torch import (compare_outputs, load_tflite_as_torch,
                              write_weights_to_tflite)

    size = int(cfg["resolution"])
    out_tflite, out_pt = Path(cfg["output_tflite"]), Path(cfg["output_pt"])

    if args.smoke:
        out_tflite = out_tflite.with_name(out_tflite.stem + "_smoke.tflite")
        out_pt = out_pt.with_name(out_pt.stem + "_smoke.pt")

    history_path = out_pt.with_name(out_pt.stem + "_history.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Fixed input size every step: let cuDNN pick the fastest kernels once.
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg["seed"])

    print(f"=== Fine-tune {size}x{size} on {device} "
          f"({torch.cuda.get_device_name() if device.type == 'cuda' else 'no GPU!'})")
    if device.type != "cuda":
        print("  [warn] no GPU: this will be very slow. On Colab: Runtime > "
              "Change runtime type > T4 GPU.")

    # ---- data
    val_dir = ensure_dataset(cfg["datasets_root"], cfg["zip_dir"],
                             SPLITS["val"], size)
    train_dir = ensure_dataset(cfg["datasets_root"], cfg["zip_dir"],
                               SPLITS["train"], size)

    val_x, val_y, _ = load_split(val_dir, 128 if args.smoke else None,
                                 "first", workers=cfg["load_workers"])
    train_x, train_y, train_idx = load_split(
        train_dir, cfg["train_count"], cfg["train_subset"], cfg["seed"],
        cfg["load_workers"])

    # Everything fits on the GPU (30k x 96x96x3 uint8 = 0.8 GB).
    train_x = torch.from_numpy(train_x).to(device)
    train_y = torch.from_numpy(train_y).to(device)
    val_x_t = torch.from_numpy(val_x).to(device)
    val_y_t = torch.from_numpy(val_y).to(device)

    # ---- model + conversion check
    net = load_tflite_as_torch(cfg["input_tflite"]).to(device)
    check_imgs = val_x[:16].astype(np.float32) / 255.0
    diff, ok = compare_outputs(cfg["input_tflite"], net, check_imgs)
    print(f"PyTorch twin vs input .tflite: max |diff| {diff:.6f} px "
          f"({'ok' if ok else 'MISMATCH'})")
    if not ok:
        sys.exit("The PyTorch model does not reproduce the .tflite; "
                 "not training.")

    # ---- optimizer / schedule
    decay = [p for p in net.parameters() if p.dim() > 1]
    no_decay = [p for p in net.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=cfg["lr"])

    steps_per_epoch = math.ceil(len(train_x) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup = max(1, int(total_steps * cfg["warmup_fraction"]))
    eval_every = cfg["eval_every_steps"] or steps_per_epoch

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")
    palm_floor = cfg["palm_floor_fraction"] * size
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])

    # ---- resume
    state = {"step": 0, "best": None, "best_step": 0, "bad_evals": 0,
             "evals": [], "finished": False}
    ckpt = Path(cfg["checkpoint_dir"]) / "last.pt" \
        if cfg.get("checkpoint_dir") else None
    best_weights = None
    fingerprint = run_fingerprint(cfg)
    print(f"Run fingerprint {fingerprint} (input model + training settings)")

    if ckpt and ckpt.is_file():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        old = saved.get("fingerprint")

        if old is not None and old != fingerprint:
            stale = ckpt.with_name(
                f"last.stale-{time.strftime('%Y%m%d-%H%M%S')}.pt")
            os.replace(ckpt, stale)
            print(f"Checkpoint {ckpt} is from a different run (fingerprint "
                  f"{old}): the config or the source model changed. Moved "
                  f"it to {stale.name}; starting fresh.")
        else:
            if old is None:
                print(f"[warn] {ckpt} has no fingerprint (written by an "
                      "older fine_tune.py); assuming it belongs to this run. "
                      "Delete it if the config or source model changed.")
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            sched.load_state_dict(saved["sched"])
            best_weights = saved["best_weights"]
            state = saved["state"]
            state.setdefault("finished", False)
            print(f"Resumed from {ckpt} at step {state['step']} "
                  f"(best {state['best']:.3f}% at step {state['best_step']})")

    def save_checkpoint():
        if not ckpt:
            return
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "best_weights": best_weights,
                    "state": state,
                    "fingerprint": fingerprint}, str(ckpt) + ".tmp")
        os.replace(str(ckpt) + ".tmp", ckpt)

    before = evaluate(net, val_x_t, val_y_t) if not state["evals"] \
        else state["evals"][0]["val"]
    if not state["evals"]:
        state["evals"].append({"step": 0, "epoch": 0.0, "val": before})
        state["best"] = before["mean"]
        best_weights = {k: v.detach().clone() for k, v in
                        net.state_dict().items()}

    print(f"Train {len(train_x)} images, val {len(val_x)}, batch "
          f"{cfg['batch_size']}, {steps_per_epoch} steps/epoch, up to "
          f"{cfg['max_epochs']} epochs; eval every {eval_every} steps, "
          f"patience {cfg['patience']}")
    print(f"step 0: val MNAE mean {before['mean']:.3f}%  median "
          f"{before['median']:.3f}%  p90 {before['p90']:.3f}%")

    # ---- train
    net.train()
    start = time.perf_counter()
    step = state["step"]

    # A finished run (including older checkpoints without the flag that
    # early-stopped or reached max_epochs) is not trained again; only its
    # outputs are rewritten from the best weights.
    stop = bool(state["finished"]
                or state["bad_evals"] >= cfg["patience"]
                or step >= total_steps)
    if stop:
        print(f"This run already finished at step {step}; skipping training "
              "and writing the outputs from its best weights (step "
              f"{state['best_step']}).")
    perm_gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    running = []

    while step < total_steps and not stop:
        epoch = step // steps_per_epoch
        # Same permutation per epoch on resume: re-seed per epoch.
        perm_gen.manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(train_x), generator=perm_gen).to(device)
        first = step - epoch * steps_per_epoch

        for b in range(first, steps_per_epoch):
            idx = order[b * cfg["batch_size"]:(b + 1) * cfg["batch_size"]]
            x = train_x[idx].float() / 255.0
            y = train_y[idx]
            x, y = augment_batch(x, y, size, cfg["augment"], gen)

            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                pred = net(x).reshape(-1, 21, 2)
            loss = mnae_per_image(pred.float(), y, palm_floor).mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(loss.detach())

            if step % eval_every == 0 or step == total_steps:
                val = evaluate(net, val_x_t, val_y_t)
                improved = val["mean"] < state["best"] - cfg["min_delta"]

                if improved:
                    state.update(best=val["mean"], best_step=step,
                                 bad_evals=0)
                    best_weights = {k: v.detach().clone() for k, v in
                                    net.state_dict().items()}
                else:
                    state["bad_evals"] += 1

                state["step"] = step
                state["evals"].append({
                    "step": step, "epoch": step / steps_per_epoch,
                    "train_loss": float(torch.stack(running).mean()),
                    "val": val,
                    "lr": opt.param_groups[0]["lr"]})
                running = []

                print(f"step {step} (epoch {step / steps_per_epoch:.2f}, "
                      f"{time.perf_counter() - start:.0f} s): train loss "
                      f"{state['evals'][-1]['train_loss']:.3f}  val mean "
                      f"{val['mean']:.3f}%  median {val['median']:.3f}%  p90 "
                      f"{val['p90']:.3f}%" + ("  *best*" if improved else
                                              f"  ({state['bad_evals']}/"
                                              f"{cfg['patience']})"))

                save_checkpoint()

                if state["bad_evals"] >= cfg["patience"]:
                    print(f"Early stop: no improvement > {cfg['min_delta']} "
                          f"pp for {cfg['patience']} evaluations.")
                    stop = True
                    break

            if step >= total_steps:
                break

    if not state["finished"]:
        state["finished"] = True
        save_checkpoint()

    # ---- write the best model
    net.load_state_dict(best_weights)
    net.eval()
    after = evaluate(net, val_x_t, val_y_t)

    write_weights_to_tflite(cfg["input_tflite"], net, out_tflite)
    diff, ok = compare_outputs(out_tflite, net, check_imgs)
    print(f"\nWritten .tflite vs fine-tuned PyTorch: max |diff| {diff:.6f} px "
          f"({'ok' if ok else 'MISMATCH'})")

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, size, size, 3, device="cpu")
    program = torch.export.export(net.cpu(), (example,))
    torch.export.save(program, str(out_pt))

    history = {
        "config": cfg,
        "fingerprint": fingerprint,
        "train_source_indices_used": len(train_idx),
        "steps_per_epoch": steps_per_epoch,
        "best_step": state["best_step"],
        "best_epoch": state["best_step"] / steps_per_epoch,
        "val_before": before,
        "val_after": after,
        "evals": state["evals"],
        "tflite_vs_torch_max_diff_px": diff,
        "minutes": (time.perf_counter() - start) / 60,
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)

    print(f"\nVal MNAE mean {before['mean']:.3f}% -> {after['mean']:.3f}% "
          f"(median {before['median']:.3f}% -> {after['median']:.3f}%, "
          f"p90 {before['p90']:.3f}% -> {after['p90']:.3f}%), best at step "
          f"{state['best_step']} (epoch "
          f"{state['best_step'] / steps_per_epoch:.2f})")
    print(f"Wrote {out_tflite}\nWrote {out_pt}\nWrote {history_path}")

    if not ok:
        sys.exit("The written .tflite does not match the PyTorch model.")


if __name__ == "__main__":
    main()
