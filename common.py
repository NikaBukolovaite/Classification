import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from config import (CLASS_COLUMN, CLASSES, DROPPED_CLASSES, EXPECTED_OBJECTS, EXPECTED_RR_ERRORS, FEATURES,
                    INPUT_FILE, META_COLUMNS, N_FOLDS, PRIMARY_METRIC, RANDOM_STATE, ROOT,
                    RR_VID_ERROR_MS, SAME_PATIENT, SPLIT_FILE)

SCALERS = {
    "atsparusis": RobustScaler,      # Mediana ir IQR
    "standartinis": StandardScaler,  # Vidurkis ir SD
    "min-max": MinMaxScaler,         # į [0, 1]
    "be normavimo": None,
}

# Atranka pagal makro F1, skaičiuojami abu matai
SCORING = {PRIMARY_METRIC: "f1_macro", "subalansuotas_tikslumas": "balanced_accuracy"}


def check_versions():
    from importlib.metadata import PackageNotFoundError, version

    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append(f"Python {sys.version.split()[0]} (reikia 3.12)")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        name, _, wanted = line.strip().partition("==")
        if not wanted:
            continue
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "neįdiegta"
        if installed != wanted:
            problems.append(f"{name} {installed} (reikia {wanted})")
    if problems:
        print("ĮSPĖJIMAS: aplinka skiriasi nuo requirements.txt: " + "; ".join(problems))
    return not problems


def scaler_name(value):
    if isinstance(value, str):
        return "be normavimo"
    for name, scaler in SCALERS.items():
        if scaler is not None and isinstance(value, scaler):
            return name
    raise ValueError(f"Nežinomas normavimas: {value!r}")


def scaler_options():
    return [scaler() if scaler else "passthrough" for scaler in SCALERS.values()]


def patient_of(records):
    return records.astype(str).replace(SAME_PATIENT)


def load_data():
    data = pd.read_csv(INPUT_FILE)
    data.insert(0, "id", range(len(data)))  # ID – eilutės numeris pradiniame faile

    # Paliekamos tik N, A, V klasės (L ir R pašalinamos)
    data = data[~data[CLASS_COLUMN].isin(DROPPED_CLASSES)]
    assert set(data[CLASS_COLUMN]) == set(CLASSES), f"Klasės: {sorted(set(data[CLASS_COLUMN]))}"
    assert len(data) == EXPECTED_OBJECTS, f"Tikėtasi {EXPECTED_OBJECTS}, gauta {len(data)}"

    is_error = data["RR_vid"] > RR_VID_ERROR_MS
    assert is_error.sum() == EXPECTED_RR_ERRORS, f"RR_vid klaidų: {is_error.sum()}"
    data.loc[is_error, "RR_sant_vid"] = np.nan

    return data[META_COLUMNS + FEATURES].copy()


def load_split():
    data = load_data()
    split = pd.read_csv(SPLIT_FILE, dtype={"pacientas": str})
    needed = {"id", "irasas", "pacientas", "klase", "imtis", "cv_dalis"}
    assert needed <= set(split.columns), (
        f"{SPLIT_FILE.name} neturi stulpelių {sorted(needed - set(split.columns))}. "
        "Tikriausiai tai senas padalijimas pagal dūžius.")

    merged = data.merge(split[["id", "irasas", "klase", "pacientas", "imtis", "cv_dalis"]],
                        on="id", suffixes=("", "_padalijime"), validate="one_to_one")
    assert len(merged) == len(data), "Padalijimo failas neatitinka duomenų"
    assert (merged["irasas"] == merged["irasas_padalijime"]).all(), "Nesutampa įrašai"
    assert (merged["klase"] == merged["klase_padalijime"]).all(), "Nesutampa klasės"
    assert (patient_of(merged["irasas"]) == merged["pacientas"]).all(), "Nesutampa pacientai"
    return merged.drop(columns=["irasas_padalijime", "klase_padalijime"])


def train_test_data():
    data = load_split()
    train = data[data["imtis"] == "mokymo"].reset_index(drop=True)
    test = data[data["imtis"] == "testavimo"].reset_index(drop=True)
    folds = [(np.flatnonzero(train["cv_dalis"] != k), np.flatnonzero(train["cv_dalis"] == k))
             for k in range(N_FOLDS)]
    return train, test, folds


def xy(table):
    return table[FEATURES], table[CLASS_COLUMN]


def make_preprocessor(scaler="atsparusis"):
    scaler_class = SCALERS[scaler]
    numeric = Pipeline([
        ("uzpildymas", SimpleImputer(strategy="median")),
        ("normavimas", scaler_class() if scaler_class else "passthrough"),
    ])
    return ColumnTransformer([("skaitiniai", numeric, FEATURES)])


def mean_minus_sd(cv_results):
    # Atranka pagal makro F1 įvertinant kintamumą: didžiausias (vidurkis − SD)
    scores = fold_scores(cv_results)
    return int(np.argmax(scores.mean(axis=1) - scores.std(axis=1, ddof=1)))


def grid_search(pipeline, param_grid, X, y, folds):
    search = GridSearchCV(pipeline, param_grid, scoring=SCORING, refit=mean_minus_sd,
                          cv=folds, n_jobs=-1)
    return search.fit(X, y)


def fold_scores(cv_results, metric=PRIMARY_METRIC):
    return np.column_stack([np.asarray(cv_results[f"split{i}_test_{metric}"], dtype=float)
                            for i in range(N_FOLDS)])


def shuffled_training(seed=RANDOM_STATE):
    train, _, folds = train_test_data()
    X, y = xy(train)
    rng = np.random.default_rng(seed)
    shuffled = X.copy()
    for column in FEATURES:
        shuffled[column] = rng.permutation(shuffled[column].to_numpy())
    return shuffled, y, folds
