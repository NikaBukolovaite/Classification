# Bendras padalijimas pagal pacientus, naudojamas visai grupei.
import sys

import numpy as np
import pandas as pd

from common import load_data, patient_of
from config import CLASS_COLUMN, CLASSES, N_FOLDS, RANDOM_STATE, SPLIT_FILE, TEST_SHARE

TEST_TRIALS = 200_000
CV_RESTARTS = 300


def class_counts(table):
    return (pd.crosstab(table["pacientas"], table[CLASS_COLUMN])
            .reindex(columns=CLASSES, fill_value=0))


def test_targets(counts):
    # Testo imtyje – tas pats klasių santykis kaip visoje aibėje (20 % kiekvienos klasės)
    return np.round(counts.to_numpy().sum(axis=0) * TEST_SHARE).astype(int)


def choose_test(counts):
    """Visi paciento dūžiai patenka į tą pačią imtį. Ieškoma pacientų aibės, kurioje
    kiekvienos klasės yra bent tikslinis skaičius, o perteklius mažiausias."""
    patients, matrix = counts.index.to_numpy(), counts.to_numpy()
    target = test_targets(counts)
    rng = np.random.default_rng(RANDOM_STATE)
    best, best_surplus = None, np.inf
    for _ in range(TEST_TRIALS):
        mask = rng.random(len(patients)) < TEST_SHARE
        sizes = matrix[mask].sum(axis=0)
        if (sizes < target).any():
            continue
        surplus = int((sizes - target).sum())
        if surplus < best_surplus:
            best, best_surplus = mask.copy(), surplus
    assert best is not None, "Nerasta testo pacientų aibė su pakankamu kiekvienos klasės kiekiu"
    return set(patients[best]), best_surplus


def trim_surplus(split, target):
    """Testo pacientų dūžių perteklius atsitiktinai (fiksuota sėkla) pažymimas 'atmesta'.
    Šie dūžiai nenaudojami nei mokymui, nei testavimui, todėl testo pacientai į mokymą nepatenka."""
    rng = np.random.default_rng(RANDOM_STATE)
    for c, n in zip(CLASSES, target):
        ids = np.sort(split.loc[(split["imtis"] == "testavimo") & (split[CLASS_COLUMN] == c), "id"])
        if len(ids) > n:
            dropped = rng.choice(ids, size=len(ids) - n, replace=False)
            split.loc[split["id"].isin(dropped), "imtis"] = "atmesta"
    return split


def fold_score(sizes, target):
    # Nuokrypis santykiniu (log) masteliu: beveik tuščia klasė dalyje baudžiama stipriai,
    # o neišvengiamai didelė dalis (232 įrašas – 535 A dūžiai) nenustelbia kitų dalių
    if (sizes == 0).any():
        return np.inf
    return float((np.log(sizes / target) ** 2).sum())


def choose_folds(counts):
    """Pacientai skirstomi į N_FOLDS dalių, kad kiekvienos klasės dalis būtų kuo panašesnė.
    Atsitiktiniai startai + vietinė paieška (po vieną pacientą perkeliant į kitą dalį)."""
    patients, matrix = counts.index.to_numpy(), counts.to_numpy()
    target = matrix.sum(axis=0) / N_FOLDS
    rng = np.random.default_rng(RANDOM_STATE)
    best, best_score = None, np.inf
    for _ in range(CV_RESTARTS):
        fold = rng.integers(0, N_FOLDS, len(patients))
        sizes = np.stack([matrix[fold == k].sum(axis=0) for k in range(N_FOLDS)])
        score = fold_score(sizes, target)
        improved = True
        while improved:
            improved = False
            for i in rng.permutation(len(patients)):
                for k in range(N_FOLDS):
                    if k == fold[i]:
                        continue
                    moved = sizes.copy()
                    moved[fold[i]] -= matrix[i]
                    moved[k] += matrix[i]
                    new_score = fold_score(moved, target)
                    if new_score < score:
                        fold[i], sizes, score, improved = k, moved, new_score, True
        if score < best_score:
            best, best_score = fold.copy(), score
    return dict(zip(patients, best))


def build_split():
    data = load_data()
    data["pacientas"] = patient_of(data["irasas"])

    counts = class_counts(data)
    test_patients, surplus = choose_test(counts)
    train = data[~data["pacientas"].isin(test_patients)]
    fold_of = choose_folds(class_counts(train))

    split = data[["id", "irasas", "pacientas", CLASS_COLUMN]].copy()
    split["imtis"] = np.where(split["pacientas"].isin(test_patients), "testavimo", "mokymo")
    split = trim_surplus(split, test_targets(counts))
    split["cv_dalis"] = split["pacientas"].map(fold_of).fillna(-1).astype(int)
    print(f"Testo pacientai: {sorted(test_patients)}; atmesta perteklinių dūžių: {surplus}")
    return split.reset_index(drop=True)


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
