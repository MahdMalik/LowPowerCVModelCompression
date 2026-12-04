#!/usr/bin/env python3
"""
Resolution stage of the compression pipeline: for each target resolution,
change the input size, fine-tune, and check the result.

    !python full_pipeline/resolution_changes/resolution_pipeline.py --config full_pipeline/configs/resolution_pipeline.json
    !python full_pipeline/resolution_changes/resolution_pipeline.py --config ... --smoke
    !python full_pipeline/resolution_changes/resolution_pipeline.py --config ... --only 96

Run it where the GPU is (a Colab notebook cell; see colab_resolution.ipynb).
Everything, including fine_tune.py, runs on that same machine as plain
subprocesses, so no notebook ever has to be called from a script.

Per resolution S (in the order listed in the config)
    1. Fetch the validation and training zips for S from Drive if they are
       not on local disk yet.
    2. change_resolution.py: source model -> models/tflite/<stem>_<S>x<S>.tflite
       (kept: this is the "after resolution change, before fine-tuning"
       model). Its own checks must pass.
    3. Write runs/configs/finetune_<S>.json (shared defaults + the
       per-resolution overrides) and run fine_tune.py with it, giving
         models/tflite/<stem>_<S>x<S>_ft.tflite
         models/pytorch/<stem>_<S>x<S>_ft.pt (+ _history.json)
    4. check_equivalence (structure only, no accuracy) of the resized model
       against both fine-tuned files: the .tflite with the strict op-by-op
       match, the .pt with the layer-by-layer structure match.
    5. Copy the models, history and logs to "output_drive_dir" so they
       survive the Colab runtime (and sync back to your laptop).

Source model
    "start_from": "base"      every resolution starts from base_model
    "start_from": "previous"  (default config) each resolution starts from
                              the previous resolution's fine-tuned model
                              (list them from large to small; runs one
                              after another; if one fails its checks, the
                              rest are skipped)

Parallel
    "parallel": true starts the fine-tunes of all resolutions at the same
    time (steps 1-2 still run first, one by one). On a single Colab GPU this
    mostly splits the GPU between them, so it is rarely faster; it cannot be
    combined with "start_from": "previous".
"""

import argparse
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

RES_KEYS = {"size"}          # every other key in a resolution entry is a
                             # fine-tune override


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# Child Python processes write into a pipe, where print() output is
# block-buffered and would only appear when the process ends. Unbuffered
# output shows training progress live.
CHILD_ENV = dict(os.environ, PYTHONUNBUFFERED="1")


def run_logged(cmd, log_path, echo=True):
    """Run cmd, write its output to log_path (and the console)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("  $ " + " ".join(str(c) for c in cmd))

    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                                cwd=REPO_ROOT, env=CHILD_ENV)
        for line in proc.stdout:
            log.write(line)
            if echo:
                print("    " + line, end="")
        return proc.wait()


def main():
    parser = argparse.ArgumentParser(
        description="Change resolution + fine-tune for several sizes.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="Pass --smoke to fine_tune.py (tiny runs).")
    parser.add_argument("--only", type=int, nargs="+", default=None,
                        help="Only these resolutions from the config.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base = Path(cfg["base_model"])
    base = base if base.is_absolute() else REPO_ROOT / base
    datasets_root = cfg["datasets_root"]
    zip_dir = cfg.get("zip_dir")
    drive_out = Path(cfg["output_drive_dir"]) if cfg.get("output_drive_dir") \
        else None
    run_dir = REPO_ROOT / cfg.get("run_dir", "runs/resolution")
    start_from = cfg.get("start_from", "base")
    parallel = bool(cfg.get("parallel", False))
    defaults = cfg.get("fine_tune", {})
    entries = [e for e in cfg["resolutions"]
               if not args.only or e["size"] in args.only]

    if parallel and start_from == "previous":
        sys.exit("'parallel' cannot be combined with "
                 "'start_from': 'previous'.")

    if not base.is_file():
        sys.exit(f"Base model not found: {base}")

    with open(base, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            sys.exit(f"{rel(base)} is a Git LFS pointer file, not the model. "
                     "Run 'git lfs pull' in the repo first (the Colab "
                     "notebook's clone cell does this).")

    if drive_out:
        drive_out.mkdir(parents=True, exist_ok=True)

    stem = base.stem
    suffix = "_smoke" if args.smoke else ""
    results = {}
    jobs = []
    source = base

    def plan(entry):
        s = entry["size"]
        resized = REPO_ROOT / "models" / "tflite" / f"{stem}_{s}x{s}.tflite"
        ft_tflite = REPO_ROOT / "models" / "tflite" / f"{stem}_{s}x{s}_ft.tflite"
        ft_pt = REPO_ROOT / "models" / "pytorch" / f"{stem}_{s}x{s}_ft.pt"
        return resized, ft_tflite, ft_pt

    def prepare(entry, source):
        """Steps 1-3 up to writing the fine-tune config."""
        s = entry["size"]
        resized, ft_tflite, ft_pt = plan(entry)
        print(f"\n################ {s}x{s} ################")
        print(f"source: {rel(source)}")

        for split in SPLITS.values():
            ensure_dataset(datasets_root, zip_dir, split, s)

        # change_resolution.py also scores the SOURCE model, at its own
        # resolution (e.g. 224 for the base model), so fetch that
        # validation set too.
        src_size = ce.load_model(source).input_hw[0]
        if src_size != s:
            ensure_dataset(datasets_root, zip_dir, SPLITS["val"], src_size)

        code = run_logged(
            [sys.executable, HERE / "change_resolution.py", source, s,
             "--output", resized, "--overwrite", "--validation-root",
             Path(datasets_root) / SPLITS["val"]],
            run_dir / "logs" / f"change_resolution_{s}.log")

        if code != 0:
            print(f"  change_resolution.py failed for {s}x{s}; skipping it.")
            results[s] = {"status": "change_resolution failed"}
            return None

        ft_cfg = dict(defaults)
        ft_cfg.update({k: v for k, v in entry.items() if k not in RES_KEYS})
        ft_cfg.update({
            "resolution": s,
            "input_tflite": str(resized),
            "output_tflite": str(ft_tflite),
            "output_pt": str(ft_pt),
            "datasets_root": datasets_root,
            "zip_dir": zip_dir,
        })

        if drive_out and "checkpoint_dir" not in entry:
            ft_cfg["checkpoint_dir"] = str(drive_out / "checkpoints"
                                           / f"{s}x{s}{suffix}")

        cfg_path = run_dir / "configs" / f"finetune_{s}.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(ft_cfg, f, indent=2)

        cmd = [sys.executable, FULL_PIPELINE / "fine_tune.py", "--config", cfg_path]
        if args.smoke:
            cmd.append("--smoke")

        return {"size": s, "cmd": cmd, "resized": resized,
                "ft_tflite": ft_tflite, "ft_pt": ft_pt,
                "log": run_dir / "logs" / f"fine_tune_{s}{suffix}.log",
                "config": cfg_path}

    def finish(job, code):
        """Step 4-5 for one finished fine-tune."""
        s = job["size"]
        ft_tflite, ft_pt = job["ft_tflite"], job["ft_pt"]
        if args.smoke:
            ft_tflite = ft_tflite.with_name(ft_tflite.stem + "_smoke.tflite")
            ft_pt = ft_pt.with_name(ft_pt.stem + "_smoke.pt")
        history = ft_pt.with_name(ft_pt.stem + "_history.json")

        if code != 0 or not ft_tflite.is_file():
            print(f"  fine_tune.py failed for {s}x{s} (see {rel(job['log'])})")
            results[s] = {"status": "fine-tune failed"}
            return None

        print(f"\n---- {s}x{s}: structure checks (no accuracy) ----")
        r_tfl = ce.check(job["resized"], ft_tflite, accuracy=False)
        r_pt = ce.check(job["resized"], ft_pt, accuracy=False,
                        allowed_extra={"pad", "transpose"})
        alarms = len(r_tfl.alarms) + len(r_pt.alarms)

        with open(history, "r", encoding="utf-8") as f:
            h = json.load(f)

        results[s] = {
            "status": "ok" if alarms == 0 else f"{alarms} check alarm(s)",
            "before": h["val_before"]["mean"],
            "after": h["val_after"]["mean"],
            "after_median": h["val_after"]["median"],
            "best_epoch": h["best_epoch"],
            "minutes": h["minutes"],
            "files": [rel(job["resized"]), rel(ft_tflite), rel(ft_pt)],
        }

        if drive_out:
            dst = drive_out / f"{s}x{s}{suffix}"
            dst.mkdir(parents=True, exist_ok=True)
            for p in (job["resized"], ft_tflite, ft_pt, history, job["log"],
                      job["config"],
                      run_dir / "logs" / f"change_resolution_{s}.log"):
                if Path(p).is_file():
                    shutil.copy2(p, dst / Path(p).name)
            print(f"  copied to {dst}")

        return ft_tflite

    start = time.perf_counter()

    if parallel:
        for entry in entries:
            job = prepare(entry, base)
            if job:
                jobs.append(job)

        print(f"\nStarting {len(jobs)} fine-tunes in parallel "
              "(output goes to the log files)...")
        procs = []
        for job in jobs:
            job["log"].parent.mkdir(parents=True, exist_ok=True)
            log = open(job["log"], "w", encoding="utf-8")
            procs.append((job, log, subprocess.Popen(
                [str(c) for c in job["cmd"]], stdout=log,
                stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=CHILD_ENV)))

        for job, log, proc in procs:
            code = proc.wait()
            log.close()
            finish(job, code)
    else:
        for n, entry in enumerate(entries):
            job = prepare(entry, source)
            ft = None
            if job:
                code = run_logged(job["cmd"], job["log"])
                ft = finish(job, code)
            if start_from == "previous":
                if ft is None or results[entry["size"]]["status"] != "ok":
                    rest = [e["size"] for e in entries[n + 1:]]
                    if rest:
                        print(f"\n{entry['size']}x{entry['size']} did not "
                              f"pass, so the chain stops here: {rest} would "
                              "start from it. Fix it, then rerun with "
                              f"--only {' '.join(map(str, rest))} and "
                              "'base_model' set to the last good model.")
                        for s in rest:
                            results[s] = {"status": "skipped (chain broken)"}
                    break
                source = ft

    # ---- summary
    print("\n================ Resolution stage summary ================")
    print(f"{'size':>8}  {'status':<24} {'val MNAE before':>16} "
          f"{'after':>8} {'median':>8} {'best ep':>8} {'min':>6}")
    for s, r in results.items():
        if "after" in r:
            print(f"{s:>5}x{s:<3} {r['status']:<24} {r['before']:>15.2f}% "
                  f"{r['after']:>7.2f}% {r['after_median']:>7.2f}% "
                  f"{r['best_epoch']:>8.2f} {r['minutes']:>6.1f}")
        else:
            print(f"{s:>5}x{s:<3} {r['status']}")
    print(f"Total {(time.perf_counter() - start) / 60:.1f} min")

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
