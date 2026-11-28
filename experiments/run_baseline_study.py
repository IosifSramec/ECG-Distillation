"""
Train and evaluate the baseline on 5 person splits x 3 seeds = 15 runs, then summarise the TEST results.

Run:     .venv/bin/python -m experiments.run_baseline_study            (add --workers N to change parallelism)
Output:  results/baseline/runs.csv   one row per run (test and val metrics)
         results/baseline/summary.txt  mean, 95% CIs over the 5 split means
Each run also writes runs/split_seed<S>_seed<K>/ (model.pt, results.json, curves.png, history.csv).
"""
import argparse
import csv
import os
import subprocess
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

SPLIT_SEEDS = [1, 2, 3, 4, 5]
MODEL_SEEDS = [0, 1, 2]
METRICS = ["EER", "top1_beat", "top1_record"]


def run_one(split_seed, model_seed, threads):
    """One training run in its own process, with a limited number of threads (avoids CPU oversubscription)."""
    run = f"split_seed{split_seed}_seed{model_seed}"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    cmd = [sys.executable, "-m", "experiments.train_baseline", "--split", f"splits/split_seed{split_seed}.json",
           "--seed", str(model_seed), "--quiet"]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{run} failed:\n{out.stderr[-2000:]}")
    print(out.stdout.strip().splitlines()[-1], flush=True)
    with open(Path("runs") / run / "results.json") as f:
        return json.load(f)


def split_level_ci(values, n_splits, n_boot=10000, seed=0):
    """
    95% CIs of the mean when runs are grouped by split. Seeds of the same split are NOT independent
    (they share the test persons), so the independent units are the split means, not the single runs.
    Returns (t-interval, cluster bootstrap percentile interval), both over the n_splits split means.
    """
    split_means = np.asarray(values).reshape(n_splits, -1).mean(axis=1)
    half = stats.t.ppf(0.975, n_splits - 1) * split_means.std(ddof=1) / np.sqrt(n_splits)
    rng = np.random.default_rng(seed)
    boot = rng.choice(split_means, size=(n_boot, n_splits), replace=True).mean(axis=1)
    return (split_means.mean() - half, split_means.mean() + half), tuple(np.percentile(boot, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summary-only", action="store_true", help="do not train, re-summarise runs/*/results.json")
    args = ap.parse_args()
    threads = max(1, (os.cpu_count() or 4) // args.workers)

    jobs = [(s, k) for s in SPLIT_SEEDS for k in MODEL_SEEDS]     # ordered by split, then seed
    if args.summary_only:
        results = [json.load(open(Path("runs") / f"split_seed{s}_seed{k}" / "results.json")) for s, k in jobs]
    else:
        print(f"{len(jobs)} runs, {args.workers} in parallel, {threads} threads each")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(lambda job: run_one(*job, threads), jobs))

    Path("results/baseline").mkdir(parents=True, exist_ok=True)
    with open("results/baseline/runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_seed", "model_seed"] + [f"test_{m}" for m in METRICS] + [f"val_{m}" for m in METRICS])
        for (s, k), r in zip(jobs, results):
            w.writerow([s, k] + [f"{r['test'][m]:.5f}" for m in METRICS] + [f"{r['val'][m]:.5f}" for m in METRICS])

    lines = [f"Baseline ECGEncoder, {len(results)} runs ({len(SPLIT_SEEDS)} person splits x {len(MODEL_SEEDS)} seeds), TEST set"]
    lines.append("CIs are over the 5 split means (seeds of one split share the test persons -> not independent)")
    for m in METRICS:
        v = np.array([r["test"][m] for r in results])
        (t_lo, t_hi), (b_lo, b_hi) = split_level_ci(v, len(SPLIT_SEEDS))
        per_split = v.reshape(len(SPLIT_SEEDS), -1).mean(axis=1)
        lines.append(f"{m:12s} mean {v.mean():.2%} | 95% CI t [{t_lo:.2%}, {t_hi:.2%}] bootstrap [{b_lo:.2%}, {b_hi:.2%}] "
                     f"| min {v.min():.2%} max {v.max():.2%} | per split: " + ", ".join(f"{x:.1%}" for x in per_split))
    # how much of the spread comes from the split vs from the seed
    eer = np.array([r["test"]["EER"] for r in results]).reshape(len(SPLIT_SEEDS), len(MODEL_SEEDS))
    lines.append(f"EER spread: std between splits (of split means) {eer.mean(axis=1).std(ddof=1):.2%} | "
                 f"mean std between seeds within a split {eer.std(axis=1, ddof=1).mean():.2%}")
    summary = "\n".join(lines)
    Path("results/baseline/summary.txt").write_text(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
