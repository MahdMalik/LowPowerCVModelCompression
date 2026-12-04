#!/usr/bin/env python3
"""
Pruning stage of the compression pipeline: for each target size, prune the
expansion channels, fine-tune, and check the result. Every stage starts
from the previous stage's fine-tuned model.

    !python full_pipeline/pruning_changes/pruning_pipeline.py --config full_pipeline/pruning_changes/pruning_pipeline.json --resolution 96
    !python full_pipeline/pruning_changes/pruning_pipeline.py --config ... --resolution 96 --smoke
    !python full_pipeline/pruning_changes/pruning_pipeline.py --config ... --resolution 96 --only 50 31

Run it where the GPU is (a Colab notebook cell; see colab_pruning.ipynb).

Input model
    "base_model" in the config, with {S} replaced by the resolution
    (--resolution, or "resolution" in the config), e.g. the resolution
    stage's output on Drive:
        .../low_power_cv_runs/resolution/{S}x{S}/benchmark_model_{S}x{S}_ft.tflite
    --base-model overrides it. Its input size must be S x S. Its size is
    the 100% that every stage's "keep" refers to.

Per stage (in the order listed; "keep" is a fraction of the ORIGINAL size)
    1. Fetch the training / validation zips for S if they are not on disk.
    2. change_pruning.py: source -> models/tflite/<stem>_p<tag>.tflite
       (kept: "after pruning, before fine-tuning"), with the sensitivity
       sweep and lambda bisection on the validation set; its own checks
       must pass. Report: runs/pruning/<S>x<S>/prune_p<tag>.json.
       If that pruned model and report already exist (here or on Drive)
       for the same source model and settings, they are reused, so a rerun
       after a Colab disconnect resumes the fine-tune checkpoint.
    3. fine_tune.py with runs/pruning/<S>x<S>/configs/finetune_p<tag>.json
       (shared defaults + the stage's overrides) ->
         models/tflite/<stem>_p<tag>_ft.tflite
         models/pytorch/<stem>_p<tag>_ft.pt (+ _history.json)
    4. check_equivalence (structure only) of the pruned model against both
       fine-tuned files: strict op-by-op for the .tflite, layer-by-layer
       for the .pt.
    5. Copy everything to "output_drive_dir"/<S>x<S>/p<tag>.
    The next stage starts from this stage's _ft.tflite. If a stage fails,
    the chain stops. With --only, a stage that is not the first one starts
    from the previous stage's _ft.tflite (local, or copied from Drive).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_PIPELINE = HERE.parent                 # fine_tune.py lives here
REPO_ROOT = FULL_PIPELINE.parent
sys.path.insert(0, str(REPO_ROOT / "conversion_pipeline"))
sys.path.insert(0, str(FULL_PIPELINE))

import check_equivalence as ce  # noqa: E402
from fine_tune import SPLITS, ensure_dataset  # noqa: E402

STAGE_KEYS = {"keep", "tag"}      # every other key in a stage is a
                                  # fine-tune override
PRUNE_FLAGS = {"removals": "--removals", "epsilon": "--epsilon",
               "round_to": "--round-to", "min_channels": "--min-channels",
               "max_removal": "--max-removal",
               "tolerance": "--tolerance",
               "sensitivity_images": "--sensitivity-images",
               "eval_batch": "--eval-batch"}

CHILD_ENV = dict(os.environ, PYTHONUNBUFFERED="1")


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run_logged(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("  $ " + " ".join(str(c) for c in cmd))
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                                cwd=REPO_ROOT, env=CHILD_ENV)
        for line in proc.stdout:
            log.write(line)
            print("    " + line, end="")
        return proc.wait()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tag_of(stage):
    return str(stage.get("tag", round(stage["keep"] * 100)))


def main():
    parser = argparse.ArgumentParser(
        description="Prune + fine-tune, stage by stage.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=None,
                        help="Input resolution S of the model to prune "
                             "(overrides 'resolution' in the config).")
    parser.add_argument("--base-model", type=Path, default=None,
                        help="Override 'base_model' from the config.")
    parser.add_argument("--smoke", action="store_true",
                        help="Pass --smoke to fine_tune.py and use 200 "
                             "images for the sensitivity sweep.")
    parser.add_argument("--only", nargs="+", default=None,
                        help="Only these stage tags (e.g. 50 31).")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    s = args.resolution or cfg.get("resolution")
    if not s:
        sys.exit("Give the input resolution: --resolution S or "
                 "'resolution' in the config.")
    s = int(s)

    base = args.base_model or Path(str(cfg["base_model"]).replace("{S}",
                                                                   str(s)))
    base = base if base.is_absolute() else REPO_ROOT / base
    if not base.is_file():
        sys.exit(f"Base model not found: {base}")
    with open(base, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            sys.exit(f"{rel(base)} is a Git LFS pointer file; run "
                     "'git lfs pull' first.")
    base_hw = ce.load_model(base).input_hw
    if base_hw != (s, s):
        sys.exit(f"{rel(base)} takes {base_hw[0]}x{base_hw[1]} input, not "
                 f"{s}x{s}. Set --resolution to match the model.")

    datasets_root = cfg["datasets_root"]
    zip_dir = cfg.get("zip_dir")
    drive_out = Path(cfg["output_drive_dir"]) / f"{s}x{s}" \
        if cfg.get("output_drive_dir") else None
    run_dir = REPO_ROOT / cfg.get("run_dir", "runs/pruning") / f"{s}x{s}"
    defaults = cfg.get("fine_tune", {})
    prune_opts = dict(cfg.get("pruning", {}))
    stages = cfg["stages"]
    suffix = "_smoke" if args.smoke else ""
    if args.smoke:
        prune_opts["sensitivity_images"] = 200

    tags = [tag_of(st) for st in stages]
    if args.only:
        unknown = set(args.only) - set(tags)
        if unknown:
            sys.exit(f"--only {sorted(unknown)}: not in the config's stages "
                     f"{tags}.")
    if drive_out:
        drive_out.mkdir(parents=True, exist_ok=True)

    stem = base.stem
    models = REPO_ROOT / "models"

    def paths(tag):
        return {
            "pruned": models / "tflite" / f"{stem}_p{tag}.tflite",
            "ft_tflite": models / "tflite" / f"{stem}_p{tag}_ft{suffix}.tflite",
            "ft_pt": models / "pytorch" / f"{stem}_p{tag}_ft{suffix}.pt",
            "report": run_dir / f"prune_p{tag}.json",
            "prune_log": run_dir / "logs" / f"change_pruning_p{tag}.log",
            "ft_log": run_dir / "logs" / f"fine_tune_p{tag}{suffix}.log",
            "ft_config": run_dir / "configs" / f"finetune_p{tag}.json",
            "drive": drive_out / f"p{tag}{suffix}" if drive_out else None,
        }

    def fetch_from_drive(p, key):
        """Copy a missing local file back from the stage's Drive folder."""
        if p[key].is_file() or not p["drive"]:
            return p[key].is_file()
        src = p["drive"] / p[key].name
        if src.is_file():
            p[key].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, p[key])
            print(f"  copied {p[key].name} back from Drive")
        return p[key].is_file()

    def reusable(p, source, keep):
        """Existing pruned model made from this source with these settings?"""
        if not (fetch_from_drive(p, "pruned") and fetch_from_drive(p, "report")):
            return False
        with open(p["report"], "r", encoding="utf-8") as f:
            r = json.load(f)
        same = (r.get("source_sha256") == sha256(source)
                and abs(r.get("keep", -1) - keep) < 1e-9
                and r.get("original_estimate_bytes") is not None
                and all(r["settings"].get(k) == v
                        for k, v in prune_opts.items()))
        return same and sha256(p["pruned"]) == r.get("output_sha256",
                                                     sha256(p["pruned"]))

    for split in SPLITS.values():
        ensure_dataset(datasets_root, zip_dir, split, s)
    val_root = Path(datasets_root) / SPLITS["val"]

    results = {}
    source = base
    start = time.perf_counter()
    print(f"Pruning {rel(base)} ({s}x{s}); stages {tags}")

    for n, stage in enumerate(stages):
        tag = tag_of(stage)
        keep = float(stage["keep"])
        p = paths(tag)

        if args.only and tag not in args.only:
            if n + 1 < len(stages) and tag_of(stages[n + 1]) in args.only:
                if not fetch_from_drive(p, "ft_tflite"):
                    sys.exit(f"Stage p{tag_of(stages[n + 1])} starts from "
                             f"{rel(p['ft_tflite'])}, which does not exist. "
                             f"Run stage p{tag} first.")
                source = p["ft_tflite"]
            continue

        print(f"\n################ p{tag}: keep {keep:.2%} of the original "
              f"size ################")
        print(f"source: {rel(source)}")

        # ---- 2. prune
        if reusable(p, source, keep):
            print(f"  reusing {rel(p['pruned'])} (same source and settings)")
        else:
            cmd = [sys.executable, HERE / "change_pruning.py", source,
                   "--keep", keep, "--original", base,
                   "--output", p["pruned"], "--report", p["report"],
                   "--validation-root", val_root, "--overwrite"]
            for key, flag in PRUNE_FLAGS.items():
                v = prune_opts.get(key)
                if v is not None:
                    cmd += [flag, *(v if isinstance(v, list) else [v])]
            if run_logged(cmd, p["prune_log"]) != 0:
                results[tag] = {"status": "change_pruning failed"}
                print(f"  change_pruning.py failed for p{tag} "
                      f"(see {rel(p['prune_log'])})")
                break
            with open(p["report"], "r", encoding="utf-8") as f:
                r = json.load(f)
            r["output_sha256"] = sha256(p["pruned"])
            with open(p["report"], "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2)
            if p["drive"]:
                p["drive"].mkdir(parents=True, exist_ok=True)
                for key in ("pruned", "report", "prune_log"):
                    shutil.copy2(p[key], p["drive"] / p[key].name)

        with open(p["report"], "r", encoding="utf-8") as f:
            prune_report = json.load(f)

        # ---- 3. fine-tune
        ft_cfg = dict(defaults)
        ft_cfg.update({k: v for k, v in stage.items() if k not in STAGE_KEYS})
        ft_cfg.update({
            "resolution": s,
            "input_tflite": str(p["pruned"]),
            "output_tflite": str(p["ft_tflite"]).replace(suffix + ".tflite",
                                                         ".tflite"),
            "output_pt": str(p["ft_pt"]).replace(suffix + ".pt", ".pt"),
            "datasets_root": datasets_root,
            "zip_dir": zip_dir,
        })
        if drive_out and "checkpoint_dir" not in stage:
            ft_cfg["checkpoint_dir"] = str(drive_out / "checkpoints"
                                           / f"p{tag}{suffix}")
        p["ft_config"].parent.mkdir(parents=True, exist_ok=True)
        with open(p["ft_config"], "w", encoding="utf-8") as f:
            json.dump(ft_cfg, f, indent=2)

        cmd = [sys.executable, FULL_PIPELINE / "fine_tune.py",
               "--config", p["ft_config"]]
        if args.smoke:
            cmd.append("--smoke")
        code = run_logged(cmd, p["ft_log"])
        history = p["ft_pt"].with_name(p["ft_pt"].stem + "_history.json")

        if code != 0 or not p["ft_tflite"].is_file():
            results[tag] = {"status": "fine-tune failed"}
            print(f"  fine_tune.py failed for p{tag} (see {rel(p['ft_log'])})")
            break

        # ---- 4. checks
        print(f"\n---- p{tag}: structure checks (no accuracy) ----")
        r_tfl = ce.check(p["pruned"], p["ft_tflite"], accuracy=False)
        r_pt = ce.check(p["pruned"], p["ft_pt"], accuracy=False,
                        allowed_extra={"pad", "transpose"})
        alarms = len(r_tfl.alarms) + len(r_pt.alarms)

        with open(history, "r", encoding="utf-8") as f:
            h = json.load(f)

        results[tag] = {
            "status": "ok" if alarms == 0 else f"{alarms} check alarm(s)",
            "keep": keep,
            "int8_estimate_bytes": prune_report["estimate_bytes"],
            "fraction_of_original": prune_report["fraction_of_original"],
            "params": prune_report["params_after"],
            "lambda": prune_report["lambda"],
            "val_before_pruning": prune_report["val_before"]["mean"],
            "val_after_pruning": prune_report["val_after_pruning"]["mean"],
            "after": h["val_after"]["mean"],
            "after_median": h["val_after"]["median"],
            "best_epoch": h["best_epoch"],
            "minutes": h["minutes"],
            "kept_channels": {b["name"]: f"{b['kept']}/{b['channels']}"
                              for b in prune_report["blocks"]},
            "files": [rel(p["pruned"]), rel(p["ft_tflite"]), rel(p["ft_pt"])],
        }

        # ---- 5. copy to Drive
        if p["drive"]:
            p["drive"].mkdir(parents=True, exist_ok=True)
            for f_ in (p["pruned"], p["report"], p["prune_log"],
                       p["ft_tflite"], p["ft_pt"], history, p["ft_log"],
                       p["ft_config"]):
                if Path(f_).is_file():
                    shutil.copy2(f_, p["drive"] / Path(f_).name)
            print(f"  copied to {p['drive']}")

        if alarms:
            break
        source = p["ft_tflite"]

    for st in stages:
        t = tag_of(st)
        if t not in results and (not args.only or t in args.only):
            results[t] = {"status": "skipped (chain stopped)"}

    # ---- summary
    print(f"\n================ Pruning stage summary ({s}x{s}) ================")
    print(f"{'stage':>6}  {'status':<22} {'int8 est':>10} {'of orig':>8} "
          f"{'pruned':>8} {'after FT':>9} {'median':>8} {'best ep':>8} "
          f"{'min':>6}")
    for t, r in results.items():
        if "after" in r:
            print(f"{'p' + t:>6}  {r['status']:<22} "
                  f"{r['int8_estimate_bytes'] / 1e3:>8.0f}kB "
                  f"{r['fraction_of_original']:>8.1%} "
                  f"{r['val_after_pruning']:>7.2f}% {r['after']:>8.2f}% "
                  f"{r['after_median']:>7.2f}% {r['best_epoch']:>8.2f} "
                  f"{r['minutes']:>6.1f}")
        else:
            print(f"{'p' + t:>6}  {r['status']}")
    print(f"Total {(time.perf_counter() - start) / 60:.1f} min "
          "(MNAE = validation mean)")

    summary = run_dir / f"summary{suffix}.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    with open(summary, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if drive_out:
        shutil.copy2(summary, drive_out / summary.name)

    if any(r["status"] != "ok" for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
