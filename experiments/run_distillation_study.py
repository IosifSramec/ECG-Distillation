"""
Knowledge distillation study: a narrower student (channels 8/16/32 instead of 16/32/64) on 5 person splits
x 3 seeds, trained with the baseline protocol (50 epochs, Adam lr 1e-3 cosine, last epoch kept).

Variants (compression/distillation.py):
  none       student without teacher (control: the effect of the smaller network alone)
  logits     soft-target KD from the teacher's classifier logits
  embedding  the student's embedding is pulled towards the teacher's (cosine)
Teacher of run (split S, seed K) = baseline runs/split_seedS_seedK/model.pt. A student with seed K starts from
the same initialisation and batch order in every variant, so the variants are paired.

Comparisons (CIs over the 5 split means, paired t-test on split-level deltas):
  student - teacher        cost of the smaller network
  KD student - no-KD       what the teacher adds

Run:     .venv/bin/python -m experiments.run_distillation_study            (add --workers N)
         .venv/bin/python -m experiments.run_distillation_study --summary-only
Output:  results/distillation/runs.csv, results/distillation/summary.txt
         runs/student_<variant>_split_seedS_seedK/ (model.pt, results.json, curves.png, history.csv)
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from compression.pruning import inference_params
from compression.quantization import embedding_fidelity
from compression.distillation import KD_MODES
from evaluation.evaluate_encoder import load_split_paths, prepare_eval_set
from evaluation.statistics import paired_comparison, split_level_ci
from experiments.train_baseline import load_model, make_embed_fn
from model.ecg_encoder import inference_macs

SPLIT_SEEDS = [1, 2, 3, 4, 5]
MODEL_SEEDS = [0, 1, 2]
STUDENT_CHANNELS = [8, 16, 32]
KD_WEIGHT = {"logits": 0.5, "embedding": 1.0}
KD_TEMP = 4.0
METRICS = ["EER", "top1_beat", "top1_record"]
OUT = Path("results/distillation")


def teacher_run(s, k):
    return Path("runs") / f"split_seed{s}_seed{k}"


def student_run(variant, s, k):
    return Path("runs") / f"student_{variant}_split_seed{s}_seed{k}"


def train_one(variant, s, k, threads):
    """One student in its own process, with a limited number of threads."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    cmd = [sys.executable, "-m", "experiments.train_baseline", "--split", f"splits/split_seed{s}.json",
           "--seed", str(k), "--channels", *map(str, STUDENT_CHANNELS), "--kd", variant,
           "--run-name", student_run(variant, s, k).name, "--quiet"]
    if variant != "none":
        cmd += ["--teacher", str(teacher_run(s, k) / "model.pt"), "--kd-weight", str(KD_WEIGHT[variant]),
                "--kd-temp", str(KD_TEMP)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{variant} {s} {k} failed:\n{out.stderr[-2000:]}")
    print(out.stdout.strip().splitlines()[-1], flush=True)


def size_of(run_dir):
    model, _ = load_model(run_dir / "model.pt")
    params, _ = inference_params(model)
    return params, inference_macs(model)


def fidelity(variant, s, k, X_probe):
    """Mean cosine between the student's and the teacher's embedding of the same test probe beats."""
    if variant == "teacher":
        return 1.0
    teacher = make_embed_fn(load_model(teacher_run(s, k) / "model.pt")[0])
    student = make_embed_fn(load_model(student_run(variant, s, k) / "model.pt")[0])
    return embedding_fidelity(teacher, student, X_probe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true", help="do not train, re-summarise runs/student_*")
    args = ap.parse_args()
    threads = max(1, (os.cpu_count() or 4) // args.workers)
    runs = [(s, k) for s in SPLIT_SEEDS for k in MODEL_SEEDS]          # ordered by split, then seed

    if not args.summary_only:
        jobs = [(v, s, k) for v in KD_MODES for s, k in runs]
        print(f"{len(jobs)} student runs, {args.workers} in parallel, {threads} threads each")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(lambda job: train_one(*job, threads), jobs))

    variants = ("teacher",) + KD_MODES
    run_dir = lambda v, s, k: teacher_run(s, k) if v == "teacher" else student_run(v, s, k)
    res = {v: [json.load(open(run_dir(v, s, k) / "results.json"))["test"] for s, k in runs] for v in variants}
    size = {v: size_of(run_dir(v, *runs[0])) for v in variants}
    probes = {s: prepare_eval_set(*[load_split_paths(f"splits/split_seed{s}.json")[key]
                                    for key in ("test_gallery", "test_probe")])["X_prb"] for s in SPLIT_SEEDS}
    for v in variants:
        for (s, k), r in zip(runs, res[v]):
            r["fidelity"] = fidelity(v, s, k, probes[s])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_seed", "model_seed", "variant", "params", "macs"] + METRICS + ["fidelity"])
        for v in variants:
            for (s, k), r in zip(runs, res[v]):
                w.writerow([s, k, v, *size[v]] + [f"{r[m]:.5f}" for m in METRICS + ["fidelity"]])

    n = len(SPLIT_SEEDS)
    get = lambda v, m: np.array([r[m] for r in res[v]])
    p0, m0 = size["teacher"]
    lines = [f"Knowledge distillation, {len(runs)} runs per variant ({n} person splits x {len(MODEL_SEEDS)} seeds), TEST set",
             f"Teacher = baseline ECGEncoder 16/32/64; student = {'/'.join(map(str, STUDENT_CHANNELS))}, "
             f"same protocol (50 epochs, Adam lr 1e-3 cosine, last epoch).",
             f"KD: logits w={KD_WEIGHT['logits']} T={KD_TEMP}; embedding w={KD_WEIGHT['embedding']} (1 - cosine).",
             "CIs and p-values are over the 5 split means (paired t-test on split-level deltas).",
             "cos = mean cosine between student and teacher embeddings of the same test beats.", "",
             f"{'variant':10s} {'params':>7s} {'MACs':>9s} {'smaller':>7s} {'EER':>7s} {'95% CI bootstrap':>18s} "
             f"{'top1 beat':>9s} {'top1 rec':>8s} {'cos':>6s}"]
    for v in variants:
        p, mac = size[v]
        _, (lo, hi) = split_level_ci(get(v, "EER"), n)
        lines.append(f"{v:10s} {p:7d} {mac:9d} {p0 / p:6.2f}x {get(v, 'EER').mean():7.2%} [{lo:6.2%}, {hi:6.2%}] "
                     f"{get(v, 'top1_beat').mean():9.2%} {get(v, 'top1_record').mean():8.2%} {get(v, 'fidelity').mean():6.3f}")

    def compare(title, pairs):
        lines.extend(["", title, f"{'comparison':24s} {'metric':11s} {'delta pp':>8s} {'95% CI bootstrap':>18s} "
                                 f"{'p':>6s} {'worse/better':>12s} {'max|d|':>7s}"])
        for a, b in pairs:
            for m in METRICS:
                pc = paired_comparison(get(a, m), get(b, m), n)
                lines.append(f"{a + ' - ' + b:24s} {m:11s} {pc['mean_delta'] * 100:+8.2f} "
                             f"[{pc['ci_bootstrap'][0] * 100:+6.2f}, {pc['ci_bootstrap'][1] * 100:+6.2f}] "
                             f"{pc['p_paired_t']:6.3f} {pc['runs_worse'] if m == 'EER' else pc['runs_better']:>5d}/"
                             f"{pc['runs_better'] if m == 'EER' else pc['runs_worse']:<6d} {pc['max_abs_delta'] * 100:7.2f}")

    compare("Cost of the smaller network (student - teacher):", [(v, "teacher") for v in KD_MODES])
    compare("What the teacher adds (KD student - no-KD student):", [(v, "none") for v in KD_MODES if v != "none"])
    lines.append("worse/better = number of runs (of 15) where the first variant is worse/better")
    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
