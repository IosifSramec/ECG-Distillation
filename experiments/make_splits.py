"""
Run: .venv/bin/python -m experiments.make_splits
Create the person-disjoint splits used for the baseline statistics.

splits/split_seed42.json  -> tuning split (used to choose lr and number of epochs)
splits/split_seed{1..5}.json -> evaluation splits (5 different train/val/test partitions of the persons)
"""
from data_processing.person_split import gallery_probe, load_people_dict, save_split, split_persons

EVAL_SPLIT_SEEDS = [1, 2, 3, 4, 5]


def make_split(people_dict, seed):
    train_p, val_p, test_p = split_persons(people_dict, n_val=0.15, n_test=0.15, seed=seed)
    assert not set(train_p) & (set(val_p) | set(test_p)), "Train, validation, and test sets must be disjoint."
    val_gallery, val_probe = gallery_probe(val_p, people_dict, seed=seed)
    test_gallery, test_probe = gallery_probe(test_p, people_dict, seed=seed)
    save_split(f"splits/split_seed{seed}.json", seed, train_p, val_p, test_p,
               val_gallery, val_probe, test_gallery, test_probe)
    return train_p, val_p, test_p


if __name__ == "__main__":
    people_dict = load_people_dict()
    for seed in EVAL_SPLIT_SEEDS:
        train_p, val_p, test_p = make_split(people_dict, seed)
        print(f"split_seed{seed}: {len(train_p)} train / {len(val_p)} val / {len(test_p)} test persons")
