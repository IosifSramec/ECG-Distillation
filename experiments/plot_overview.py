"""
Overview of all compression methods on one figure: weight memory vs paired delta EER (compressed - baseline).

x = memory of the weights of the embedding network (KiB):
    float32 models: parameters x 4 bytes; int8: the measured weight bytes from results/quantization/summary.txt;
    pruned (weights, unstructured): NON-ZERO weights x 4 bytes, i.e. ideal sparse storage (index overhead not
    counted); pruned (channels, structured): the parameters of the narrower network x 4 bytes (real size).
y = mean paired delta EER over the 15 runs, error bar = 95% cluster bootstrap CI over the 5 split means.
One-shot pruning (+7 to +22 pp, both kinds) is left out so the scale stays readable; it is in results/pruning/summary.txt.

Run:     .venv/bin/python -m experiments.plot_overview
Output:  results/overview.png, results/overview.pdf, results/overview.csv (the plotted numbers)
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.statistics import paired_comparison

N_SPLITS = 5
OUT = Path("results")
COLORS = {"int8 PTQ": "#257de0", "pruning (weights) + fine-tuning": "#f47230", "pruning (channels) + fine-tuning": "#f47230",
          "distillation (student 8/16/32)": "#00b894"}
LINESTYLE = {"pruning (weights) + fine-tuning": "-", "pruning (channels) + fine-tuning": (0, (4, 2))}
DODGE = {("pruning (channels) + fine-tuning", "8/16/32"): 1.10, ("int8 PTQ", "all int8"): 0.97, ("int8 PTQ", "1st block fp16"): 1.03,       # same size: shift sideways
         ("distillation (student 8/16/32)", "no KD"): 0.955, ("distillation (student 8/16/32)", "embedding KD"): 1.045}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def eer(rows, **match):
    """EER of the matching rows, ordered by split, then seed."""
    sel = [r for r in rows if all(r[k] == v for k, v in match.items())]
    sel.sort(key=lambda r: (int(r["split_seed"]), int(r["model_seed"])))
    assert len(sel) == 15, (match, len(sel))
    return np.array([float(r["EER"]) for r in sel])


def point(method, label, x_kib, compressed, baseline):
    pc = paired_comparison(compressed, baseline, N_SPLITS)
    lo, hi = pc["ci_bootstrap"]
    return {"method": method, "label": label, "kib": x_kib, "d_eer_pp": pc["mean_delta"] * 100,
            "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100, "p": pc["p_paired_t"]}


def collect():
    points = []
    # int8 PTQ: measured weight bytes from the quantization summary
    q = read("results/quantization/runs.csv")
    kib = {m.group(1): float(m.group(2)) for m in
           re.finditer(r"^\s+(\S+)\s+weights\s+([\d.]+) KiB", Path("results/quantization/summary.txt").read_text(), re.M)}
    base = eer(q, variant="float32")
    base_kib = kib["float32"]
    for variant, label in (("int8_full", "all int8"), ("int8_first_fp16", "1st block fp16")):
        points.append(point("int8 PTQ", label, kib[variant], eer(q, variant=variant), base))

    # pruning, fine-tuned: non-zero weights x 4 bytes
    p = read("results/pruning/runs.csv")
    for amount in (0.3, 0.5, 0.7, 0.8, 0.9):
        sel = [r for r in p if r["variant"] == "finetuned" and abs(float(r["sparsity"]) - amount) < 0.01]
        sel.sort(key=lambda r: (int(r["split_seed"]), int(r["model_seed"])))
        nonzero = np.mean([float(r["nonzero_params"]) for r in sel])
        points.append(point("pruning (weights) + fine-tuning", f"{amount:.0%}", nonzero * 4 / 1024,
                            np.array([float(r["EER"]) for r in sel]), eer(p, variant="baseline")))

    # structured pruning, fine-tuned: the narrower network, parameters x 4 bytes
    sp = read("results/structured_pruning/runs.csv")
    for amount in (0.25, 0.5, 0.75):
        sel = [r for r in sp if r["variant"] == "finetuned" and abs(float(r["amount"]) - amount) < 0.01]
        sel.sort(key=lambda r: (int(r["split_seed"]), int(r["model_seed"])))
        points.append(point("pruning (channels) + fine-tuning", sel[0]["channels"], float(sel[0]["params"]) * 4 / 1024,
                            np.array([float(r["EER"]) for r in sel]), eer(sp, variant="baseline")))

    # distillation: parameters x 4 bytes
    d = read("results/distillation/runs.csv")
    for variant, label in (("none", "no KD"), ("logits", "logit KD"), ("embedding", "embedding KD")):
        params = int(next(r["params"] for r in d if r["variant"] == variant))
        points.append(point("distillation (student 8/16/32)", label, params * 4 / 1024,
                            eer(d, variant=variant), eer(d, variant="teacher")))
    return points, base_kib


def plot(points, base_kib):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.scatter([base_kib], [0], s=60, color="white", edgecolor=TEXT, lw=1.5, zorder=4)
    ax.annotate("baseline\nfloat32", (base_kib, 0), xytext=(0, -24), textcoords="offset points",
                ha="center", color=TEXT, fontsize=8)

    markers = {"int8 PTQ": "s", "pruning (weights) + fine-tuning": "o", "pruning (channels) + fine-tuning": "^", "distillation (student 8/16/32)": "D"}
    for method, color in COLORS.items():
        pts = [q for q in points if q["method"] == method]
        for q in pts:
            q["x_plot"] = q["kib"] * DODGE.get((method, q["label"]), 1.0)
        if "pruning" in method:
            pts_sorted = sorted(pts, key=lambda q: q["kib"])
            ax.plot([q["x_plot"] for q in pts_sorted], [q["d_eer_pp"] for q in pts_sorted], color=color, lw=2,
                    ls=LINESTYLE[method], zorder=2)
        for q in pts:
            ax.errorbar(q["x_plot"], q["d_eer_pp"], yerr=[[q["d_eer_pp"] - q["ci_lo_pp"]], [q["ci_hi_pp"] - q["d_eer_pp"]]],
                        fmt=markers[method], ms=7, color=color, mec="white", mew=1.5, ecolor=color, elinewidth=1.2,
                        capsize=3, zorder=3)
    handles = [plt.Line2D([], [], marker=markers[m], color=c, mec="white", mew=1.5, ms=7, lw=2 if "pruning" in m else 0,
                          ls=LINESTYLE.get(m, "-"))
               for m, c in COLORS.items()]

    # selective direct labels, placed by hand so they do not collide
    offsets = {("int8 PTQ", "all int8"): (-7, -14, "right"), ("int8 PTQ", "1st block fp16"): (-7, 4, "right"),
               ("pruning (weights) + fine-tuning", "30%"): (0, 9, "center"), ("pruning (weights) + fine-tuning", "50%"): (0, 14, "center"),
               ("pruning (weights) + fine-tuning", "70%"): (-8, 4, "right"), ("pruning (weights) + fine-tuning", "80%"): (7, -3, "left"),
               ("pruning (weights) + fine-tuning", "90%"): (7, -3, "left"),
               ("pruning (channels) + fine-tuning", "12/24/48"): (0, -15, "center"), ("pruning (channels) + fine-tuning", "8/16/32"): (7, -2, "left"),
               ("pruning (channels) + fine-tuning", "4/8/16"): (7, -3, "left"),
               ("distillation (student 8/16/32)", "no KD"): (-7, 4, "right"),
               ("distillation (student 8/16/32)", "logit KD"): (6, -14, "left"),
               ("distillation (student 8/16/32)", "embedding KD"): (8, 2, "left")}
    for q in points:
        dx, dy, ha = offsets[(q["method"], q["label"])]
        ax.annotate(q["label"], (q["x_plot"], q["d_eer_pp"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, color=TEXT2, fontsize=7.5)

    ax.set_xscale("log")
    ax.set_xticks([10, 20, 30, 50, 100])
    ax.set_xticklabels(["10", "20", "30", "50", "100"])
    ax.set_xlim(10, 140)
    ax.set_xlabel("weight memory of the embedding network (KiB, log scale)")
    ax.set_ylabel("ΔEER vs baseline (pp), 95% CI")
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles, list(COLORS), loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Compression of the ECG encoder: size vs paired change in test EER (15 runs, 5 person splits)",
                 fontsize=9, color=TEXT, loc="left")
    fig.text(0.01, 0.01, "Pruning (weights): non-zero weights only (ideal sparse storage, index overhead not counted). "
             "Pruning (channels): real size\nof the narrower network. Points of equal size are shifted slightly sideways. "
             "One-shot pruning (+7 to +22 pp) not shown.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"overview.{ext}", dpi=200)
    plt.close(fig)


def main():
    points, base_kib = collect()
    with open(OUT / "overview.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        for q in points:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in q.items()})
    plot(points, base_kib)
    for q in points:
        print(f"{q['method']:32s} {q['label']:15s} {q['kib']:6.1f} KiB  dEER {q['d_eer_pp']:+6.2f} pp "
              f"[{q['ci_lo_pp']:+6.2f}, {q['ci_hi_pp']:+6.2f}]  p {q['p']:.3f}")


if __name__ == "__main__":
    main()
