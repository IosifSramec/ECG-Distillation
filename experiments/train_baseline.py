"""
Train the ECGEncoder baseline with a FIXED protocol and evaluate it on the test persons.

Protocol (chosen once on the val persons of splits/split_seed42.json, then frozen):
  Adam, lr 1e-3 with cosine decay to 0, 50 epochs, batch size 32, the model after the LAST epoch is kept.
  Training uses ALL records of the train persons (nothing is held out).

Run one:  .venv/bin/python -m experiments.train_baseline --split splits/split_seed1.json --seed 0
Monitor:  - terminal: a progress bar per epoch + one summary line per epoch
          - runs/<run>/curves.png (redrawn every epoch) and runs/<run>/history.csv
Output:   runs/<run>/model.pt and runs/<run>/results.json (val and TEST metrics of the final model)

Monitored every epoch (on the UNSEEN val persons, never used to pick a checkpoint):
  - val loss = prototype loss: cross-entropy of softmax(-cosine distance / 0.1) over the val gallery templates
  - val EER and val top-1 (record level)
The train loss is measured after each epoch in eval mode (the running average in train mode is optimistic
because BatchNorm uses batch statistics; it is kept as train_loss_running).
Train loss (64 classes) and val loss (13 templates) are on different scales: compare trends, not values.

Students (distillation study): --channels 8 16 32 gives a narrower network; --kd logits|embedding --teacher
runs/<run>/model.pt adds a teacher term to the training objective (compression/distillation.py). The train
loss measured in eval mode stays the plain cross-entropy (comparable with the baseline); the running train
loss is the full objective.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from compression.distillation import KD_MODES, DistillationLoss
from data_processing.torch_dataset import ECGDataset
from data_processing.beat_extraction import extract_beats_from_records
from evaluation.evaluate_encoder import evaluate_prepared, load_split_paths, prepare_eval_set
from model.ecg_encoder import ECGEncoder


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--seed", type=int, default=0, help="seed of the model initialisation and batch order")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--embedding-dim", type=int, default=128)
    ap.add_argument("--channels", type=int, nargs=3, default=[16, 32, 64], help="conv channels of the 3 blocks")
    ap.add_argument("--kd", choices=KD_MODES, default="none", help="distillation term (needs --teacher)")
    ap.add_argument("--teacher", default=None, help="model.pt of the teacher (a trained baseline)")
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=4.0, help="temperature (logits KD only)")
    ap.add_argument("--run-name", default=None, help="default: <split name>_seed<seed>")
    ap.add_argument("--quiet", action="store_true", help="no progress bars (for many runs in parallel)")
    return ap.parse_args(argv)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None, desc="", quiet=False, loss_fn=None):
    """One pass over loader. Trains if an optimizer is given, otherwise only evaluates. Returns (loss, acc).
    loss_fn(model, xb, yb) -> (loss, logits) replaces criterion(model(xb), yb) when given (distillation)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        bar = tqdm(loader, desc=desc, leave=False, disable=quiet)
        for xb, yb in bar:
            if loss_fn is not None:
                loss, logits = loss_fn(model, xb, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
            bar.set_postfix(loss=f"{total_loss / n:.4f}")
    return total_loss / n, correct / n


def make_embed_fn(model, batch_size=512):
    """numpy beats (N, 500) -> numpy embeddings (N, d), for the evaluation harness."""
    @torch.no_grad()
    def embed(X):
        model.eval()
        X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        return torch.cat([model.get_embedding(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]).numpy()
    return embed


def load_model(path):
    """ECGEncoder from a model.pt written by this script. Returns (model in eval mode, label_map)."""
    ck = torch.load(path, weights_only=False)
    model = ECGEncoder(n_classes=len(ck["label_map"]), embedding_dim=ck["args"]["embedding_dim"],
                       channels=ck["args"].get("channels", (16, 32, 64)))
    model.load_state_dict(ck["model"])
    return model.eval(), ck["label_map"]


def plot_history(history, path, title):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train loss (eval mode)")
    ax1.plot(epochs, [h["train_loss_running"] for h in history], ls="--", lw=1, color="gray",
             label="train loss, running (train mode)")
    ax1.set_title("train loss (64 classes)"); ax1.set_xlabel("epoch"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, [h["val_loss"] for h in history], color="tab:orange")
    ax2.set_title("val loss (prototype loss, unseen persons)"); ax2.set_xlabel("epoch"); ax2.grid(alpha=0.3)
    ax3.plot(epochs, [h["val_eer"] * 100 for h in history], label="val EER")
    ax3.plot(epochs, [h["val_top1_record"] * 100 for h in history], label="val top-1 record")
    ax3.set_title("val metrics, unseen persons (%)"); ax3.set_xlabel("epoch"); ax3.legend(); ax3.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train_and_evaluate(args):
    """Train with the fixed protocol, keep the last epoch, evaluate on val and test. Returns the results dict."""
    run_name = args.run_name or f"{Path(args.split).stem}_seed{args.seed}"
    out_dir = Path("runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    # ---- data (beats are extracted once, before training) ----
    split = load_split_paths(args.split)
    label_map = {p: i for i, p in enumerate(split["train_persons"])}
    X_tr, ids_tr = extract_beats_from_records(split["train_records"])
    train_ds = ECGDataset(X_tr, np.array([label_map[p] for p in ids_tr]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_ds, batch_size=512)
    val_eval = prepare_eval_set(split["val_gallery"], split["val_probe"])
    if not args.quiet:
        print(f"{run_name}: train {len(X_tr)} beats from {len(split['train_records'])} records of "
              f"{len(label_map)} persons | val {len(split['val_persons'])} unseen persons")

    # ---- model, loss, optimizer, schedule ----
    model = ECGEncoder(n_classes=len(label_map), embedding_dim=args.embedding_dim, channels=args.channels)
    criterion = nn.CrossEntropyLoss()
    loss_fn = None
    if args.kd != "none":
        teacher, teacher_labels = load_model(args.teacher)
        assert teacher_labels == label_map, "teacher was trained on other train persons"
        assert teacher.embedding.out_features == args.embedding_dim
        loss_fn = DistillationLoss(teacher, args.kd, weight=args.kd_weight, temperature=args.kd_temp)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)   # lr -> 0 at the end

    # ---- training loop with monitoring ----
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_eer", "val_top1_record",
              "train_loss_running", "seconds"]
    with open(out_dir / "history.csv", "w", newline="") as f:
        csv.writer(f).writerow(fields)
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        running_loss, _ = run_epoch(model, train_loader, criterion, optimizer,
                                    desc=f"epoch {epoch}/{args.epochs}", quiet=args.quiet, loss_fn=loss_fn)
        scheduler.step()
        train_loss, train_acc = run_epoch(model, train_eval_loader, criterion, desc="train loss", quiet=args.quiet)
        res = evaluate_prepared(make_embed_fn(model), val_eval)

        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": res["proto_loss"], "val_eer": res["EER"], "val_top1_record": res["top1_record"],
               "train_loss_running": running_loss, "seconds": time.time() - t0}
        history.append(row)
        with open(out_dir / "history.csv", "a", newline="") as f:
            csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])
        plot_history(history, out_dir / "curves.png", run_name)
        if not args.quiet:
            print(f"epoch {epoch:3d}/{args.epochs} | lr {lr:.2e} | train loss {train_loss:.4f} acc {train_acc:6.2%} | "
                  f"val loss {res['proto_loss']:.4f} | val EER {res['EER']:6.2%} top-1 rec {res['top1_record']:6.2%} "
                  f"| {row['seconds']:.1f}s")

    # ---- final model = last epoch; evaluate once on the test persons ----
    torch.save({"model": model.state_dict(), "args": vars(args), "label_map": label_map}, out_dir / "model.pt")
    test_res = evaluate_prepared(make_embed_fn(model), prepare_eval_set(split["test_gallery"], split["test_probe"]))
    results = {"run": run_name, "split": args.split, "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
               "channels": args.channels, "kd": args.kd, "teacher": args.teacher, "kd_weight": args.kd_weight,
               "kd_temp": args.kd_temp, "val": res, "test": test_res}
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"{run_name}: TEST EER {test_res['EER']:6.2%} | top-1 beat {test_res['top1_beat']:6.2%} "
          f"| top-1 record {test_res['top1_record']:6.2%}  (val EER {res['EER']:6.2%}) -> {out_dir}")
    return results


if __name__ == "__main__":
    train_and_evaluate(parse_args())
