"""
Unstructured magnitude pruning of the 15 baseline models, compared PAIRED with the unpruned float32 version.

For every run (split S, seed K) and every sparsity level:
  - one-shot:   prune the trained model and evaluate it directly
  - fine-tuned: prune, then train FT_EPOCHS more epochs on the train persons (pruned weights stay zero)
Fine-tuned at 0% sparsity is the control: the same extra training without pruning. Comparing fine-tuned X%
with it separates the effect of pruning from the effect of the extra training.
All are evaluated on the same test persons as the baseline -> delta = pruned - baseline (or - control).

Run:     .venv/bin/python -m experiments.run_pruning_study            (add --workers N)
         .venv/bin/python -m experiments.run_pruning_study --summary-only  (rebuild summary from runs.csv)
Output:  results/pruning/runs.csv     one row per run, variant and sparsity
         results/pruning/summary.txt  paired deltas per sparsity (CIs over the 5 split means)
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from compression.pruning import (apply_pruning, count_weights, fine_tune, inference_params, make_permanent)
from compression.quantization import EmbeddingNet, embedding_fidelity, make_embed_fn
from data_processing.beat_extraction import extract_beats_from_records
from evaluation.evaluate_encoder import evaluate_prepared, load_split_paths, prepare_eval_set
from evaluation.statistics import paired_comparison, split_level_ci
from model.ecg_encoder import ECGEncoder

SPLIT_SEEDS = [1, 2, 3, 4, 5]
MODEL_SEEDS = [0, 1, 2]
SPARSITIES = [0.3, 0.5, 0.7, 0.8, 0.9]
FT_SPARSITIES = [0.0] + SPARSITIES          # 0% = fine-tuning-only control
FT_EPOCHS = 10
FT_LR = 1e-4
METRICS = ["EER", "top1_beat", "top1_record"]
OUT = Path("results/pruning")


def load_checkpoint(split_seed, model_seed):
    ck = torch.load(f"runs/split_seed{split_seed}_seed{model_seed}/model.pt", weights_only=False)
    model = ECGEncoder(n_classes=len(ck["label_map"]), embedding_dim=ck["args"]["embedding_dim"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["label_map"]


def run_one(job):
    """All sparsity levels and both variants for one (split, seed). Runs in its own process."""
    split_seed, model_seed, threads = job
    torch.set_num_threads(threads)
    split = load_split_paths(f"splits/split_seed{split_seed}.json")
    test = prepare_eval_set(split["test_gallery"], split["test_probe"])
    encoder, label_map = load_checkpoint(split_seed, model_seed)
    X_train, ids_train = extract_beats_from_records(split["train_records"])
    y_train = np.array([label_map[p] for p in ids_train])

    base_fn = make_embed_fn(EmbeddingNet(encoder).eval())
    res = evaluate_prepared(base_fn, test)
    total, _ = inference_params(encoder)
    rows = [{"split_seed": split_seed, "model_seed": model_seed, "variant": "baseline", "sparsity": 0.0,
             "nonzero_params": total, "fidelity": 1.0, **{m: res[m] for m in METRICS}}]

    jobs = [("oneshot", a) for a in SPARSITIES] + [("finetuned", a) for a in FT_SPARSITIES]
    for variant, amount in jobs:
        model = apply_pruning(encoder, amount)
        if variant == "finetuned":
            model = fine_tune(model, X_train, y_train, epochs=FT_EPOCHS, lr=FT_LR, seed=model_seed)
        model = make_permanent(model).eval()
        fn = make_embed_fn(EmbeddingNet(model).eval())
        res = evaluate_prepared(fn, test)
        _, nonzero = inference_params(model)
        w_total, w_nonzero = count_weights(model)
        rows.append({"split_seed": split_seed, "model_seed": model_seed, "variant": variant,
                     "sparsity": 1 - w_nonzero / w_total, "nonzero_params": nonzero,
                     "fidelity": embedding_fidelity(base_fn, fn, test["X_prb"]), **{m: res[m] for m in METRICS}})
    print(f"split {split_seed} seed {model_seed} done | baseline EER {rows[0]['EER']:.2%} | "
          + " ".join(f"{r['variant'][:2]}{r['sparsity']:.0%}:{r['EER']:.1%}" for r in rows[1:]), flush=True)
    return rows


FIELDS = ["split_seed", "model_seed", "variant", "sparsity", "nonzero_params"] + METRICS + ["fidelity"]


def write_runs(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def read_runs():
    with open(OUT / "runs.csv") as f:
        return [{k: (v if k == "variant" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def write_summary(rows):
    n = len(SPLIT_SEEDS)
    pick = lambda variant, amount, key: np.array(
        [r[key] for r in rows if r["variant"] == variant and (variant == "baseline" or np.isclose(r["sparsity"], amount, atol=0.01))])
    base_eer = pick("baseline", 0, "EER")
    ctrl_eer = pick("finetuned", 0.0, "EER")
    total = int(rows[0]["nonzero_params"])
    _, (lo, hi) = split_level_ci(base_eer, n)
    fmt_pc = lambda pc: (f"{pc['mean_delta'] * 100:+8.2f} [{pc['ci_bootstrap'][0] * 100:+6.2f}, "
                         f"{pc['ci_bootstrap'][1] * 100:+6.2f}] {pc['p_paired_t']:6.3f} {pc['max_abs_delta'] * 100:7.2f}")
    lines = [f"Unstructured magnitude pruning (layer-wise L1) of the {len(base_eer)} baseline models "
             f"({n} person splits x {len(MODEL_SEEDS)} seeds), TEST set",
             f"Pruned layers: 3 conv + embedding (biases, BatchNorm, classifier untouched). "
             f"Fine-tuning: {FT_EPOCHS} epochs, Adam lr {FT_LR} cosine, masks fixed.",
             "finetuned 0% = control: the same fine-tuning without pruning.",
             "CIs and p-values are over the 5 split means (paired t-test on split-level deltas).",
             f"baseline: {total} inference parameters | EER {base_eer.mean():.2%} [{lo:.2%}, {hi:.2%}]", "",
             "Paired vs baseline (delta = variant - baseline):",
             f"{'variant':10s} {'sparsity':>8s} {'nonzero':>8s} {'EER':>7s} {'dEER pp':>8s} {'95% CI bootstrap':>18s} "
             f"{'p':>6s} {'max|d|':>7s} {'top1 rec':>8s} {'cos':>6s}"]
    for variant, amounts in (("oneshot", SPARSITIES), ("finetuned", FT_SPARSITIES)):
        for amount in amounts:
            eer = pick(variant, amount, "EER")
            nz = pick(variant, amount, "nonzero_params").mean()
            lines.append(f"{variant:10s} {amount:8.0%} {nz:8.0f} {eer.mean():7.2%} "
                         f"{fmt_pc(paired_comparison(eer, base_eer, n))} "
                         f"{pick(variant, amount, 'top1_record').mean():8.1%} {pick(variant, amount, 'fidelity').mean():6.3f}")
    lines += ["", "Net effect of pruning, paired vs the fine-tuning-only control (delta = finetuned X% - finetuned 0%):",
              f"{'variant':10s} {'sparsity':>8s} {'dEER pp':>8s} {'95% CI bootstrap':>18s} {'p':>6s} {'max|d|':>7s}"]
    for amount in SPARSITIES:
        lines.append(f"{'finetuned':10s} {amount:8.0%} {fmt_pc(paired_comparison(pick('finetuned', amount, 'EER'), ctrl_eer, n))}")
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
