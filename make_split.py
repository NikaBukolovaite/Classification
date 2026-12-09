# Bendras padalijimas pagal pacientus, naudojamas visai grupei.
import sys

import numpy as np
import pandas as pd

from common import load_data, patient_of
from config import CLASS_COLUMN, CLASSES, N_FOLDS, RANDOM_STATE, SPLIT_FILE, TEST_SHARE

TEST_TRIALS = 200_000
CV_TRIALS = 300_000


def class_counts(table):
    return (pd.crosstab(table["pacientas"], table[CLASS_COLUMN])
            .reindex(columns=CLASSES, fill_value=0))


def choose_test(counts):
    patients, matrix = counts.index.to_numpy(), counts.to_numpy()
    target = matrix.sum(axis=0) * TEST_SHARE
    rng = np.random.default_rng(RANDOM_STATE)
    best, best_score = None, np.inf
    for _ in range(TEST_TRIALS):
        mask = rng.random(len(patients)) < TEST_SHARE
        sizes = matrix[mask].sum(axis=0)
        if (sizes == 0).any():
            continue
        score = np.abs(sizes - target).max() / target.max()
        if score < best_score:
            best, best_score = mask.copy(), score
    return set(patients[best]), best_score


def choose_folds(counts):
    patients, matrix = counts.index.to_numpy(), counts.to_numpy()
    target = matrix.sum(axis=0) / N_FOLDS
    rng = np.random.default_rng(RANDOM_STATE)
    best, best_score = None, np.inf
    for _ in range(CV_TRIALS):
        fold = rng.integers(0, N_FOLDS, len(patients))
        sizes = np.stack([matrix[fold == k].sum(axis=0) for k in range(N_FOLDS)])
        if (sizes == 0).any():
            continue
        score = (((sizes - target) / target) ** 2).sum()
        if score < best_score:
            best, best_score = fold.copy(), score
    return dict(zip(patients, best))


def build_split():
    data = load_data()
    data["pacientas"] = patient_of(data["irasas"])

    test_patients, deviation = choose_test(class_counts(data))
    train = data[~data["pacientas"].isin(test_patients)]
    fold_of = choose_folds(class_counts(train))

    split = data[["id", "irasas", "pacientas", CLASS_COLUMN]].copy()
    split["imtis"] = np.where(split["pacientas"].isin(test_patients), "testavimo", "mokymo")
    split["cv_dalis"] = split["pacientas"].map(fold_of).fillna(-1).astype(int)
    print(f"Testo pacientai: {sorted(test_patients)} (didžiausias nuokrypis {deviation * 100:.1f} %)")
    return split


def main():
    split = build_split()
    if "--rasyti" in sys.argv:
        split.to_csv(SPLIT_FILE, index=False, lineterminator="\n")
        print(f"Įrašyta: {SPLIT_FILE}")
        return
    saved = pd.read_csv(SPLIT_FILE, dtype=str)
    same = saved.equals(split.reset_index(drop=True).astype(str))
    print("Sutampa su data/padalijimas.csv" if same else "NESUTAMPA su data/padalijimas.csv")


if __name__ == "__main__":
    main()
