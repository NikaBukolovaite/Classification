"""Eksperimentas: ar santykinis QRS plotis pagerina naivųjį Bajeso klasifikatorių?

Palyginami du požymių rinkiniai (po 5 požymius):
  dabartiniai – RR_sant_vid, RR_pre, RR_sant_post, QRS,      QTc   (pagrindinis darbas)
  QRS_sant    – RR_sant_vid, RR_pre, RR_sant_post, QRS_sant, QTc   (QRS pakeistas santykiniu)
QRS ne pridedamas, o pakeičiamas: abu matuoja tą patį plotį ir stipriai koreliuoja,
o NB laiko požymius sąlygiškai nepriklausomais (skaidrės 50, 55).

Abiem rinkiniams taikoma ta pati procedūra kaip nb/nb_params.py: tos pačios 5 CV dalys,
mediana užpildymas ir standartinis normavimas mokymo dalyje, paieška per apriorines
tikimybes ir var_smoothing, atranka pagal didžiausią (vidurkis − SD).
Rinkinys parenkamas tik pagal CV. Testavimo imtis – tik su --testas, kaip papildomas rezultatas.

Prieš tai: python eksperimentas/qrs_sant.py <duziai.csv>
Paleidimas: python eksperimentas/nb_eksperimentas.py [--testas]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nb"))

from nb_common import CHOSEN_FILE as MAIN_CHOSEN_FILE, PARAM_GRID, PRIORS, SCALER, priors_label
from nb_params import score_columns

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from common import (SCALERS, SCORING, check_versions, fold_scores, grid_search, train_test_data)
from config import CLASS_COLUMN, CLASSES, DATA_DIR, FEATURES, PRIMARY_METRIC, RANDOM_STATE, RESULTS_DIR
from evaluation import (class_metrics, confusion_table, lt, one_vs_rest_curves, plot_confusion,
                        plot_curves, summary_metrics)

QRS_SANT_FILE = DATA_DIR / "qrs_sant.csv"
OUTPUT_DIR = RESULTS_DIR / "eksperimentas" / "nb"
FIGURES_DIR = OUTPUT_DIR / "grafikai"
MAIN_DIR = RESULTS_DIR / "nb"

FEATURE_SETS = {
    "dabartiniai": FEATURES,
    "QRS_sant": [("QRS_sant" if f == "QRS" else f) for f in FEATURES],
}


def load():
    train, test, folds = train_test_data()
    ratio = pd.read_csv(QRS_SANT_FILE, usecols=["id", "QRS_sant"])
    train = train.merge(ratio, on="id", how="left", validate="one_to_one")
    test = test.merge(ratio, on="id", how="left", validate="one_to_one")
    return train, test, folds


def make_pipeline(features, priors="empirines", var_smoothing=1e-9):
    numeric = Pipeline([
        ("uzpildymas", SimpleImputer(strategy="median")),
        ("normavimas", SCALERS[SCALER]()),
    ])
    return Pipeline([
        ("apdorojimas", ColumnTransformer([("skaitiniai", numeric, features)])),
        ("nb", GaussianNB(priors=PRIORS[priors], var_smoothing=var_smoothing)),
    ])


def search(features, X, y, folds):
    result = grid_search(make_pipeline(features), PARAM_GRID, X[features], y, folds)
    cv = result.cv_results_
    table = pd.DataFrame({
        "priors": [priors_label(p["nb__priors"]) for p in cv["params"]],
        "var_smoothing": [p["nb__var_smoothing"] for p in cv["params"]],
        **score_columns(fold_scores(cv, PRIMARY_METRIC), fold_scores(cv, "subalansuotas_tikslumas")),
    })
    return table, table.iloc[result.best_index_]


def out_of_fold(features, chosen, X, y, folds):
    """Kiekvienas mokymo dūžis prognozuojamas modeliu, kuris jo nematė (CV dalys)."""
    pipeline = make_pipeline(features, chosen["priors"], chosen["var_smoothing"])
    return cross_val_predict(pipeline, X[features], y, cv=folds, n_jobs=-1)


def shuffled_check(features, chosen, X, y, folds):
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = X[features].copy()
    for column in features:
        shuffled[column] = rng.permutation(shuffled[column].to_numpy())
    pipeline = make_pipeline(features, chosen["priors"], chosen["var_smoothing"])
    scores = cross_validate(pipeline, shuffled, y, cv=folds, scoring=SCORING)[f"test_{PRIMARY_METRIC}"]
    return scores.mean(), scores.std(ddof=1)


def save(table, name):
    rounded = table.copy()
    for column in rounded.columns:
        if column != "var_smoothing" and pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].round(4)
    rounded.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def cross_validation(train, folds):
    X, y = train, train[CLASS_COLUMN]
    rows, per_class, confusions = [], [], {}
    for name, features in FEATURE_SETS.items():
        table, chosen = search(features, X, y, folds)
        save(table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable"),
             f"cv_visi_deriniai_{name}.csv")
        predicted = out_of_fold(features, chosen, X, y, folds)
        metrics = class_metrics(y, predicted)
        metrics.insert(0, "rinkinys", name)
        per_class.append(metrics)
        confusions[name] = confusion_table(y, predicted)
        shuffled_mean, shuffled_sd = shuffled_check(features, chosen, X, y, folds)
        rows.append({"rinkinys": name, "pozymiai": ", ".join(features), **chosen.to_dict(),
                     "sumaisyti_makro_F1_vid": shuffled_mean, "sumaisyti_makro_F1_SD": shuffled_sd})
    comparison = pd.DataFrame(rows)
    per_class = pd.concat(per_class, ignore_index=True)

    # Dabartinis rinkinys turi atkartoti pagrindinio darbo parinkimą (ta pati procedūra)
    main = pd.read_csv(MAIN_CHOSEN_FILE).iloc[0]
    current = comparison.iloc[0]
    assert (current["priors"], current["var_smoothing"]) == (main["priors"], main["var_smoothing"]), \
        f"Dabartinis rinkinys neatkartoja nb/ parinkimo: {main.to_dict()}"

    winner = comparison.loc[comparison["makro_F1_vid_minus_SD"].idxmax(), "rinkinys"]
    comparison["parinktas_pagal_CV"] = comparison["rinkinys"] == winner
    save(comparison, "cv_palyginimas.csv")
    save(per_class, "cv_klases.csv")
    for name, confusion in confusions.items():
        confusion.to_csv(OUTPUT_DIR / f"cv_klaidu_matrica_{name}.csv", encoding="utf-8-sig",
                         lineterminator="\n")
    comparison[["rinkinys", "priors", "var_smoothing"]].to_csv(
        OUTPUT_DIR / "pasirinkti_parametrai.csv", index=False, lineterminator="\n")

    columns = ["rinkinys", "priors", "var_smoothing", "makro_F1_vid", "makro_F1_SD",
               "makro_F1_vid_minus_SD", "subalansuotas_tikslumas_vid"]
    print("CV (tos pačios 5 dalys, mokymo imtis):")
    print(comparison[columns].round(4).to_string(index=False, formatters={"var_smoothing": "{:.0e}".format}))
    print("\nMakro F1 pagal CV dalis:")
    print(comparison[["rinkinys"] + [f"makro_F1_dalis_{i}" for i in range(len(folds))]]
          .round(3).to_string(index=False))
    print("\nKlasių rodikliai iš CV prognozių (kiekvienas dūžis – modeliu, kuris jo nematė):")
    print(per_class.round(3).to_string(index=False))
    for name, confusion in confusions.items():
        print(f"\nCV klaidų matrica – {name} (eilutės – tikra klasė):")
        print(confusion.to_string())
    print("\nSumaišyti požymiai (turi būti apie 1/3):")
    print(comparison[["rinkinys", "sumaisyti_makro_F1_vid", "sumaisyti_makro_F1_SD"]]
          .round(3).to_string(index=False))
    print(f"\nPagal CV (didžiausias vidurkis − SD) parinktas rinkinys: {winner}")


def test_evaluation(train, test):
    """Papildomas testavimo rezultatas abiem rinkiniams (sprendimas jau priimtas pagal CV)."""
    chosen = pd.read_csv(OUTPUT_DIR / "pasirinkti_parametrai.csv")
    rows, per_class = [], []
    for _, row in chosen.iterrows():
        name, features = row["rinkinys"], FEATURE_SETS[row["rinkinys"]]
        model = make_pipeline(features, row["priors"], row["var_smoothing"])
        model.fit(train[features], train[CLASS_COLUMN])
        y_test = test[CLASS_COLUMN]
        y_pred = model.predict(test[features])
        proba = model.predict_proba(test[features])
        curves, aucs = one_vs_rest_curves(y_test, proba, list(model.classes_))
        rows.append({"rinkinys": name, **summary_metrics(y_test, y_pred),
                     "ROC_AUC_vid": aucs.iloc[-1]["ROC_AUC"], "PR_AUC_vid": aucs.iloc[-1]["PR_AUC"]})
        metrics = class_metrics(y_test, y_pred)
        metrics.insert(0, "rinkinys", name)
        per_class.append(metrics)
        confusion = confusion_table(y_test, y_pred)
        confusion.to_csv(OUTPUT_DIR / f"test_klaidu_matrica_{name}.csv", encoding="utf-8-sig",
                         lineterminator="\n")
        plot_confusion(confusion, FIGURES_DIR / f"test_klaidu_matrica_{name}.png")
        plot_curves(curves, aucs, FIGURES_DIR / f"test_roc_pr_{name}.png")
        print(f"\nTestavimo klaidų matrica – {name}:")
        print(confusion.to_string())
    summary = pd.DataFrame(rows)
    per_class = pd.concat(per_class, ignore_index=True)

    # Dabartinio rinkinio testas turi sutapti su pagrindiniu nb/nb_final.py rezultatu
    main = pd.read_csv(MAIN_DIR / "test_rodikliai.csv").iloc[0]
    assert np.isclose(summary.iloc[0]["makro_F1"], main["makro_F1"], atol=5e-5), \
        "Dabartinio rinkinio testas nesutampa su rezultatai/nb/test_rodikliai.csv"

    save(summary, "test_rodikliai.csv")
    save(per_class, "test_klases.csv")
    print("\nTestavimo imtis (papildomas rezultatas):")
    print(summary.round(4).to_string(index=False))
    print("\nKlasių rodikliai:")
    print(per_class.round(3).to_string(index=False))


def main():
    check_versions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if not QRS_SANT_FILE.exists():
        sys.exit(f"Nėra {QRS_SANT_FILE}. Pirma paleiskite: python eksperimentas/qrs_sant.py <duziai.csv>")
    train, test, folds = load()
    if "--testas" in sys.argv:
        test_evaluation(train, test)
    else:
        cross_validation(train, folds)
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
