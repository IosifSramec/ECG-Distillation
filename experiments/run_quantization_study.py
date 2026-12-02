"""
Int8 post-training quantization (PTQ) of the 15 baseline models, compared PAIRED with their float32 version.

For every run (split S, seed K):
  - load runs/split_seed<S>_seed<K>/model.pt (float32 baseline, no retraining)
  - calibrate on N_CALIB random beats of the TRAIN persons of split S
  - quantize to int8 in three variants: all layers int8, int8 with the first conv block kept in float32,
    and int8 with the first conv block in float16
  - evaluate float32 and int8 on the same test persons -> delta = int8 - float32

Run:     .venv/bin/python -m experiments.run_quantization_study
Output:  results/quantization/runs.csv     one row per run and variant
         results/quantization/summary.txt  sizes, mean metrics and paired deltas (CIs over the 5 split means)
"""
import csv
from pathlib import Path

import numpy as np
import torch

from compression.quantization import (EmbeddingNet, embedding_fidelity, make_embed_fn, quantize_ptq,
                                      serialized_bytes, weight_bytes)
from data_processing.beat_extraction import extract_beats_from_records
from evaluation.evaluate_encoder import evaluate_prepared, load_split_paths, prepare_eval_set
from evaluation.statistics import paired_comparison, split_level_ci
from model.ecg_encoder import ECGEncoder

SPLIT_SEEDS = [1, 2, 3, 4, 5]
MODEL_SEEDS = [0, 1, 2]
N_CALIB = 1000                     # random train beats used for calibration
VARIANTS = {                       # name -> (layers kept out of int8, of those: layers run in float16)
    "int8_full": ((), ()),
    "int8_first_float": (("features.0",), ()),
    "int8_first_fp16": (("features.0",), ("features.0",)),
}
METRICS = ["EER", "top1_beat", "top1_record"]
OUT = Path("results/quantization")


def load_encoder(split_seed, model_seed):
    ck = torch.load(f"runs/split_seed{split_seed}_seed{model_seed}/model.pt", weights_only=False)
    model = ECGEncoder(n_classes=len(ck["label_map"]), embedding_dim=ck["args"]["embedding_dim"])
    model.load_state_dict(ck["model"])
    return model.eval()


def main():
    torch.manual_seed(0)
    rows = []
    sizes = {}
    for s in SPLIT_SEEDS:
        split = load_split_paths(f"splits/split_seed{s}.json")
        test = prepare_eval_set(split["test_gallery"], split["test_probe"])
        X_train, _ = extract_beats_from_records(split["train_records"])
        for k in MODEL_SEEDS:
            encoder = load_encoder(s, k)
            float_model = EmbeddingNet(encoder).eval()
            float_fn = make_embed_fn(float_model)
            rng = np.random.default_rng(1000 * s + k)
            X_calib = X_train[rng.choice(len(X_train), size=min(N_CALIB, len(X_train)), replace=False)]

            res = evaluate_prepared(float_fn, test)
            float_eer = res["EER"]
            n_params = sum(p.numel() for p in float_model.parameters())
            sizes["float32"] = (n_params * 4, serialized_bytes(float_model))   # BN folded: 4 bytes per parameter
            rows.append({"split_seed": s, "model_seed": k, "variant": "float32", "fidelity": 1.0,
                         **{m: res[m] for m in METRICS}})

            for name, (float_layers, half_layers) in VARIANTS.items():
                qmodel = quantize_ptq(encoder, X_calib, float_layers=float_layers, half_layers=half_layers)
                q_fn = make_embed_fn(qmodel)
                res = evaluate_prepared(q_fn, test)
                sizes[name] = (weight_bytes(qmodel), serialized_bytes(qmodel))
                fid = embedding_fidelity(float_fn, q_fn, test["X_prb"])
                rows.append({"split_seed": s, "model_seed": k, "variant": name, "fidelity": fid,
                             **{m: res[m] for m in METRICS}})
                print(f"split {s} seed {k} {name:17s} | EER {res['EER']:6.2%} (float32 {float_eer:6.2%}) "
                      f"| cos(float, int8) {fid:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["split_seed", "model_seed", "variant"] + METRICS + ["fidelity"]
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    n = len(SPLIT_SEEDS)
    get = lambda variant, m: np.array([r[m] for r in rows if r["variant"] == variant])   # ordered split, seed
    lines = [f"Int8 post-training quantization of the {n * len(MODEL_SEEDS)} baseline models "
             f"({n} person splits x {len(MODEL_SEEDS)} seeds), TEST set",
             f"Calibration: {N_CALIB} random train beats per run. Backend: qnnpack (FX graph mode, full 8-bit activations). Classifier excluded.",
             "CIs and p-values are over the 5 split means (paired t-test on split-level deltas).", "",
             "Size of the embedding network:"]
    fb = sizes["float32"][0]
    for v, (wb, sb) in sizes.items():
        ratio = "reference" if v == "float32" else f"{fb / wb:.2f}x smaller"
        lines.append(f"  {v:17s} weights {wb / 1024:6.1f} KiB ({ratio}) | saved file {sb / 1024:6.1f} KiB")
    lines.append("")
    for v in ["float32"] + list(VARIANTS):
        parts = []
        for m in METRICS:
            vals = get(v, m)
            _, (lo, hi) = split_level_ci(vals, n)
            parts.append(f"{m} {vals.mean():6.2%} [{lo:.2%}, {hi:.2%}]")
        lines.append(f"{v:17s} " + " | ".join(parts) + f" | cos(float, int8) {get(v, 'fidelity').mean():.4f}")
    lines.append("")
    for v in VARIANTS:
        for m in METRICS:
            pc = paired_comparison(get(v, m), get("float32", m), n)
            lines.append(
                f"delta {m:11s} {v:17s} mean {pc['mean_delta'] * 100:+.3f} pp "
                f"| 95% CI t [{pc['ci_t'][0] * 100:+.3f}, {pc['ci_t'][1] * 100:+.3f}] "
                f"bootstrap [{pc['ci_bootstrap'][0] * 100:+.3f}, {pc['ci_bootstrap'][1] * 100:+.3f}] pp "
                f"| p {pc['p_paired_t']:.3f} | runs worse/better {pc['runs_worse']}/{pc['runs_better']} "
                f"| max |delta| {pc['max_abs_delta'] * 100:.2f} pp")
    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
