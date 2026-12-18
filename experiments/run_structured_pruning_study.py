"""
Structured (channel) pruning of the 15 baseline models, compared PAIRED with the unpruned float32 version.

For every run (split S, seed K) and every fraction of channels removed per block (25% / 50% / 75%,
i.e. 12/24/48, 8/16/32, 4/8/16 channels):
  - one-shot:   remove the channels with the smallest |BatchNorm gamma| and evaluate directly
  - fine-tuned: then train FT_EPOCHS more epochs on the train persons (same fine-tuning as the unstructured study)
Fine-tuned at 0% is the control (the same fine-tuning on the full network).
At 50% the pruned network has exactly the architecture of the distillation student (8/16/32), so the two
ways of getting that network can be compared: prune the teacher + fine-tune vs train the student.

Run:     .venv/bin/python -m experiments.run_structured_pruning_study            (add --workers N)
         .venv/bin/python -m experiments.run_structured_pruning_study --summary-only
Output:  results/structured_pruning/runs.csv, results/structured_pruning/summary.txt
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from compression.pruning import fine_tune, inference_params
from compression.quantization import EmbeddingNet, embedding_fidelity, make_embed_fn
from compression.structured_pruning import prune_channels
from data_processing.beat_extraction import extract_beats_from_records
from evaluation.evaluate_encoder import evaluate_prepared, load_split_paths, prepare_eval_set
from evaluation.statistics import paired_comparison, split_level_ci
from experiments.run_pruning_study import FT_EPOCHS, FT_LR
from experiments.train_baseline import load_model
from model.ecg_encoder import inference_macs

SPLIT_SEEDS = [1, 2, 3, 4, 5]
MODEL_SEEDS = [0, 1, 2]
AMOUNTS = [0.25, 0.5, 0.75]
FT_AMOUNTS = [0.0] + AMOUNTS          # 0% = fine-tuning-only control
METRICS = ["EER", "top1_beat", "top1_record"]
FIELDS = ["split_seed", "model_seed", "variant", "amount", "channels", "params", "macs"] + METRICS + ["fidelity"]
OUT = Path("results/structured_pruning")


def run_one(job):
    """All amounts and both variants for one (split, seed). Runs in its own process."""
    split_seed, model_seed, threads = job
    torch.set_num_threads(threads)
    split = load_split_paths(f"splits/split_seed{split_seed}.json")
    test = prepare_eval_set(split["test_gallery"], split["test_probe"])
    encoder, label_map = load_model(f"runs/split_seed{split_seed}_seed{model_seed}/model.pt")
    X_train, ids_train = extract_beats_from_records(split["train_records"])
    y_train = np.array([label_map[p] for p in ids_train])
    base_fn = make_embed_fn(EmbeddingNet(encoder).eval())

    def row(variant, amount, model, fn):
        res = evaluate_prepared(fn, test)
        return {"split_seed": split_seed, "model_seed": model_seed, "variant": variant, "amount": amount,
                "channels": "/".join(str(model.features[i].out_channels) for i in (0, 4, 8)),
                "params": inference_params(model)[0], "macs": inference_macs(model),
                **{m: res[m] for m in METRICS}, "fidelity": embedding_fidelity(base_fn, fn, test["X_prb"])}

    rows = [row("baseline", 0.0, encoder, base_fn)]
    for variant, amount in [("oneshot", a) for a in AMOUNTS] + [("finetuned", a) for a in FT_AMOUNTS]:
        model = prune_channels(encoder, amount)
        if variant == "finetuned":
            model = fine_tune(model, X_train, y_train, epochs=FT_EPOCHS, lr=FT_LR, seed=model_seed)
        rows.append(row(variant, amount, model, make_embed_fn(EmbeddingNet(model).eval())))
    print(f"split {split_seed} seed {model_seed} done | baseline EER {rows[0]['EER']:.2%} | "
          + " ".join(f"{r['variant'][:2]}{r['amount']:.0%}:{r['EER']:.1%}" for r in rows[1:]), flush=True)
    return rows


def write_runs(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def read_runs():
    with open(OUT / "runs.csv") as f:
        return [{k: (v if k in ("variant", "channels") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def write_summary(rows):
    n = len(SPLIT_SEEDS)
    pick = lambda variant, amount, key: np.array(
        [r[key] for r in rows if r["variant"] == variant and np.isclose(r["amount"], amount)])
    base_eer = pick("baseline", 0.0, "EER")
    ctrl_eer = pick("finetuned", 0.0, "EER")
    p0 = pick("baseline", 0.0, "params")[0]
    _, (lo, hi) = split_level_ci(base_eer, n)
    fmt_pc = lambda pc: (f"{pc['mean_delta'] * 100:+8.2f} [{pc['ci_bootstrap'][0] * 100:+6.2f}, "
                         f"{pc['ci_bootstrap'][1] * 100:+6.2f}] {pc['p_paired_t']:6.3f} {pc['max_abs_delta'] * 100:7.2f}")
    lines = [f"Structured (channel) pruning of the {len(base_eer)} baseline models "
             f"({n} person splits x {len(MODEL_SEEDS)} seeds), TEST set",
             "Criterion: |BatchNorm gamma|, same fraction of channels removed in every conv block; network rebuilt narrower.",
             f"Fine-tuning: {FT_EPOCHS} epochs, Adam lr {FT_LR} cosine. finetuned 0% = control (same fine-tuning, no pruning).",
             "CIs and p-values are over the 5 split means (paired t-test on split-level deltas).",
             f"baseline: {p0:.0f} inference parameters | EER {base_eer.mean():.2%} [{lo:.2%}, {hi:.2%}]", "",
             "Paired vs baseline (delta = variant - baseline):",
             f"{'variant':10s} {'removed':>7s} {'channels':>9s} {'params':>6s} {'smaller':>7s} {'MACs':>8s} {'EER':>7s} "
             f"{'dEER pp':>8s} {'95% CI bootstrap':>18s} {'p':>6s} {'max|d|':>7s} {'top1 rec':>8s} {'cos':>6s}"]
    for variant, amounts in (("oneshot", AMOUNTS), ("finetuned", FT_AMOUNTS)):
        for amount in amounts:
            sel = [r for r in rows if r["variant"] == variant and np.isclose(r["amount"], amount)]
            eer = pick(variant, amount, "EER")
            params = sel[0]["params"]
            lines.append(f"{variant:10s} {amount:7.0%} {sel[0]['channels']:>9s} {params:6.0f} {p0 / params:6.2f}x "
                         f"{sel[0]['macs']:8.0f} {eer.mean():7.2%} {fmt_pc(paired_comparison(eer, base_eer, n))} "
                         f"{pick(variant, amount, 'top1_record').mean():8.1%} {pick(variant, amount, 'fidelity').mean():6.3f}")
    lines += ["", "Net effect of pruning, paired vs the fine-tuning-only control (delta = finetuned X% - finetuned 0%):",
              f"{'variant':10s} {'removed':>7s} {'dEER pp':>8s} {'95% CI bootstrap':>18s} {'p':>6s} {'max|d|':>7s}"]
    for amount in AMOUNTS:
        lines.append(f"{'finetuned':10s} {amount:7.0%} {fmt_pc(paired_comparison(pick('finetuned', amount, 'EER'), ctrl_eer, n))}")

    # same network 8/16/32 reached two ways: pruned teacher + fine-tuning vs students of the distillation study
    dist = Path("results/distillation/runs.csv")
    if dist.exists():
        with open(dist) as f:
            d = list(csv.DictReader(f))
        lines += ["", "Same 8/16/32 network, two ways (delta = pruned 50% + fine-tuning - student; paired by split and seed):",
                  f"{'student':10s} {'dEER pp':>8s} {'95% CI bootstrap':>18s} {'p':>6s} {'max|d|':>7s}"]
        pruned = pick("finetuned", 0.5, "EER")
        for v in ("none", "logits", "embedding"):
            sel = sorted((r for r in d if r["variant"] == v), key=lambda r: (int(r["split_seed"]), int(r["model_seed"])))
            lines.append(f"{v:10s} {fmt_pc(paired_comparison(pruned, np.array([float(r['EER']) for r in sel]), n))}")
    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n")
    print("\n" + summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary.txt from runs.csv")
    args = ap.parse_args()
    if args.summary_only:
        write_summary(read_runs())
        return
    threads = max(1, (os.cpu_count() or 4) // args.workers)
    jobs = [(s, k, threads) for s in SPLIT_SEEDS for k in MODEL_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for run_rows in ex.map(run_one, jobs) for r in run_rows]     # ordered by split, then seed
    write_runs(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
