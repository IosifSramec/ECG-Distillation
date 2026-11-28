import wfdb
import matplotlib.pyplot as plt
from pathlib import Path
import random as rn
import json
import numpy as np
from data_processing.beat_extraction import extract_beats_from_records



def load_people_dict(root=Path('data/ecgiddb')):
    """{'Person_01': [data/ecgiddb/Person_01/rec_1, ...], ...} for the local copy of ECG-ID."""
    people_dict = {}
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        people_dict[person_dir.name] = [
            hea.with_suffix('')                          # data/ecgiddb/Person_01/rec_1 
            for hea in sorted(person_dir.glob('rec_*.hea'))
        ]
    return people_dict


def split_persons(people_dict, n_val= 0.15, n_test=0.15, seed=42):
    """
    Split the people_dict into train, validation and test sets."""
    rng=rn.Random(seed)
    eligable_people = sorted(p for p, recs in people_dict.items() if len(recs) >= 2)
    rng.shuffle(eligable_people)
    test_p=eligable_people[:int(len(eligable_people) * n_test)]
    val_p=eligable_people[int(len(eligable_people) * n_test):int(len(eligable_people) * n_test) + int(len(eligable_people) * n_val)]
    train_p=[p for p in people_dict if p not in test_p and p not in val_p]
    return train_p, val_p, test_p
def gallery_probe(persons, people_dict, seed=42):
    """
    Create a gallery and probe set from the given persons and people_dict."""
    rng=rn.Random(seed)
    gallery = []
    probe = []
    for person in persons:
        recs = people_dict[person].copy()
        rng.shuffle(recs)
        gallery.append(recs[0])
        probe.extend(recs[1:])
    return gallery, probe

def save_split(path, seed, train_p, val_p, test_p, val_gallery, val_probe, test_gallery, test_probe):
    """Save the split to a JSON file. Path objects are stored as strings."""
    split = {
        "seed": seed,
        "train_persons": train_p,
        "val_persons": val_p,
        "test_persons": test_p,
        "val_gallery": [str(r) for r in val_gallery],
        "val_probe": [str(r) for r in val_probe],
        "test_gallery": [str(r) for r in test_gallery],
        "test_probe": [str(r) for r in test_probe],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)


def load_split(path):
    """Load a split saved by save_split. Record strings become Path objects again."""
    with open(path) as f:
        split = json.load(f)
    for key in ("val_gallery", "val_probe", "test_gallery", "test_probe"):
        split[key] = [Path(r) for r in split[key]]
    return split


if __name__ == "__main__":
    rec = wfdb.rdrecord('rec_1', pn_dir='ecgiddb/Person_01')
    people_dict = load_people_dict()

    train_p, val_p, test_p = split_persons(people_dict, n_val=0.15, n_test=0.15, seed=42)
    assert not set(train_p) & (set(val_p) | set(test_p)),"Train, validation, and test sets must be disjoint, no element in common."
    train_pairs=[(p,r) for p in train_p for r in people_dict[p]]
    val_gallery,  val_probe  = gallery_probe(val_p,  people_dict)
    test_gallery, test_probe = gallery_probe(test_p, people_dict)
    label_map={}
    for i, p in enumerate(train_p):
        label_map[p] = i

    print(f"Train: {len(train_p)} persons, {sum(len(people_dict[p]) for p in train_p)} records")
    print(f"Validation: {len(val_p)} persons, {sum(len(people_dict[p]) for p in val_p)} records")
    print(f"Test: {len(test_p)} persons, {sum(len(people_dict[p]) for p in test_p)} records")

    save_split("splits/split_seed42.json", 42, train_p, val_p, test_p,
               val_gallery, val_probe, test_gallery, test_probe)


    X_train, ids_train = extract_beats_from_records([r for _, r in train_pairs])
    y_train = np.array([label_map[p] for p in ids_train])

    X_val,  ids_val  = extract_beats_from_records(val_probe)
    X_test, ids_test = extract_beats_from_records(test_probe)   
    print(X_train.shape)        # (N, 500), N in the thousands
    print(len(set(y_train)))    # 64 = number of persons (classes)
