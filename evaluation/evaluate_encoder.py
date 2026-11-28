"""
Evaluation harness for ECG encoders.

Any encoder is a function  embed_fn(X) -> E  that maps beats X (N, L) to embeddings E (N, d).
For each split (val / test), on persons the encoder has never seen:
  1. gallery beats -> embeddings -> mean per person = one template per person
  2. probe beats   -> embeddings -> cosine distance to every template
  3. genuine  = distance to the template of the correct person
     imposter = distances to the templates of all other persons
  4. report EER and top-1 identification accuracy (beat level and record level)
"""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from data_processing.beat_extraction import extract_beats_from_records
from evaluation.eer import calculate_eer

ROOT = Path("data/ecgiddb")
PROTO_TEMPERATURE = 0.1   # cosine distances lie in [0, 2]; dividing by 0.1 makes the softmax sharp enough


def load_split_paths(path="splits/split_seed42.json"):
    """Read the saved split; record strings become Path objects. Train records = all records of train persons."""
    with open(path) as f:
        split = json.load(f)
    for key in ("val_gallery", "val_probe", "test_gallery", "test_probe"):
        split[key] = [Path(r) for r in split[key]]
    split["train_records"] = [
        hea.with_suffix("")
        for p in split["train_persons"]
        for hea in sorted((ROOT / p).glob("rec_*.hea"))
    ]
    return split


def l2_normalize(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


def prepare_eval_set(gallery, probe):
    """Extract the gallery/probe beats once, so they can be scored many times (e.g. every epoch)."""
    X_gal, ids_gal = extract_beats_from_records(gallery)
    # probe beats one record at a time, to remember the record of origin of every beat
    per_record = [(r, *extract_beats_from_records([r])) for r in probe]
    X_prb = np.concatenate([X for _, X, _ in per_record])
    ids_prb = np.concatenate([ids for _, _, ids in per_record])
    rec_prb = np.concatenate([[str(r)] * len(X) for r, X, _ in per_record])
    return {"X_gal": X_gal, "ids_gal": ids_gal, "X_prb": X_prb, "ids_prb": ids_prb, "rec_prb": rec_prb}


def evaluate(embed_fn, gallery, probe):
    """Return a dict with EER and top-1 accuracy of embed_fn on one gallery/probe set."""
    return evaluate_prepared(embed_fn, prepare_eval_set(gallery, probe))


def evaluate_prepared(embed_fn, data):
    """Same as evaluate(), on beats already extracted by prepare_eval_set()."""
    X_gal, ids_gal = data["X_gal"], data["ids_gal"]
    X_prb, ids_prb, rec_prb = data["X_prb"], data["ids_prb"], data["rec_prb"]

    # one template per person = mean of its gallery embeddings
    E_gal = l2_normalize(embed_fn(X_gal))
    persons = np.array(sorted(set(ids_gal)))
    templates = l2_normalize(np.stack([E_gal[ids_gal == p].mean(axis=0) for p in persons]))

    E_prb = l2_normalize(embed_fn(X_prb))
    dist = 1 - E_prb @ templates.T                     # cosine distance, shape (n_probe_beats, n_persons)

    true_col = np.searchsorted(persons, ids_prb)       # column of the correct person for each probe beat
    is_true = np.zeros_like(dist, dtype=bool)
    is_true[np.arange(len(dist)), true_col] = True

    genuine = dist[is_true]
    imposter = dist[~is_true]
    eer, threshold = calculate_eer(genuine, imposter)

    # prototype loss: cross-entropy of softmax(-distance / T) over the templates (a val loss for unseen persons)
    logits = -dist / PROTO_TEMPERATURE
    logits = logits - logits.max(axis=1, keepdims=True)                 # numerically stable log-softmax
    log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    proto_loss = -log_prob[np.arange(len(dist)), true_col].mean()

    # beat level: closest template; record level: average distances over all beats of the record
    top1_beat = np.mean(persons[dist.argmin(axis=1)] == ids_prb)
    rec_ids = np.unique(rec_prb)
    rec_pred = [persons[dist[rec_prb == r].mean(axis=0).argmin()] for r in rec_ids]
    rec_true = [ids_prb[rec_prb == r][0] for r in rec_ids]
    top1_record = np.mean(np.array(rec_pred) == np.array(rec_true))

    return {
        "persons": len(persons),
        "probe_beats": len(X_prb),
        "probe_records": len(rec_ids),
        "EER": float(eer),
        "threshold": float(threshold),
        "top1_beat": float(top1_beat),
        "top1_record": float(top1_record),
        "proto_loss": float(proto_loss),
    }


def print_results(name, results):
    for split_name, r in results.items():
        print(f"{name:12s} {split_name:5s} | EER {r['EER']:6.2%} | top-1 beat {r['top1_beat']:6.2%} "
              f"| top-1 record {r['top1_record']:6.2%} | {r['persons']} persons, "
              f"{r['probe_records']} probe records, {r['probe_beats']} probe beats")


if __name__ == "__main__":
    split = load_split_paths()

    # Baseline 1: the normalized beat itself is the embedding (no learning at all)
    def raw_embed(X):
        return X

    # Baseline 2: PCA fitted ONLY on train persons (val/test persons stay unseen)
    X_train, _ = extract_beats_from_records(split["train_records"])
    pca = PCA(n_components=32, random_state=42).fit(X_train)

    def pca_embed(X):
        return pca.transform(X)

    # Sanity check: random embeddings must give EER ≈ 50% and top-1 ≈ 1 / n_persons
    rng = np.random.default_rng(0)

    def random_embed(X):
        return rng.normal(size=(len(X), 32))

    for name, fn in [("random", random_embed), ("raw beat", raw_embed), ("PCA-32", pca_embed)]:
        results = {s: evaluate(fn, split[f"{s}_gallery"], split[f"{s}_probe"]) for s in ("val", "test")}
        print_results(name, results)
