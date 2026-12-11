import sys
import time

from knn_common import FIGURES_DIR, OUTPUT_DIR, load_chosen, make_pipeline

import pandas as pd

from common import train_test_data, xy
from config import FEATURES
from evaluation import (class_metrics, confusion_table, lt, one_vs_rest_curves,
                        plot_confusion, plot_curves, save_test_predictions, summary_metrics)


def misclassified(test, y_pred, proba, model_classes):
    """Klaidingai klasifikuoti testo dūžiai su pradinėmis požymių reikšmėmis."""
    probabilities = pd.DataFrame(proba, columns=model_classes)
    table = test.copy()
    table["prognoze"] = y_pred
    table["p_prognozes"] = [probabilities.loc[i, c] for i, c in enumerate(y_pred)]
    table["p_tikros"] = [probabilities.loc[i, c] for i, c in enumerate(test["klase"])]
    table["uzpildyta"] = test[FEATURES].isna().any(axis=1)
    wrong = table[table["klase"] != table["prognoze"]]
    columns = ["id", "irasas", "pacientas", "R", "ritmas", "klase", "prognoze", "p_prognozes",
               "p_tikros", "uzpildyta"] + FEATURES
    return wrong[columns].sort_values("p_prognozes", ascending=False)


def main():
    if "--testas" not in sys.argv:
        sys.exit("Testavimo imtis vertinama vieną kartą, kai visos baigia paiešką.\n"
                 "Tada paleiskite: python knn/knn_final.py --testas")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    params = load_chosen()
    train, test, _ = train_test_data()
    X_train, y_train = xy(train)
    X_test, y_test = xy(test)

    start = time.perf_counter()
    model = make_pipeline(**params).fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_seconds = time.perf_counter() - start
    proba = model.predict_proba(X_test)
    model_classes = list(model.classes_)

    summary = pd.DataFrame([summary_metrics(y_test, y_pred)])
    per_class = class_metrics(y_test, y_pred)
    confusion = confusion_table(y_test, y_pred)
    curves, aucs = one_vs_rest_curves(y_test, proba, model_classes)
    errors = misclassified(test, y_pred, proba, model_classes)

    save_test_predictions(OUTPUT_DIR, test, y_pred, proba, model_classes, fit_seconds,
                          predict_seconds)
    summary.round(4).to_csv(OUTPUT_DIR / "test_rodikliai.csv", index=False, lineterminator="\n")
    per_class.round(4).to_csv(OUTPUT_DIR / "test_klases.csv", index=False, lineterminator="\n")
    confusion.to_csv(OUTPUT_DIR / "klaidu_matrica.csv", encoding="utf-8-sig", lineterminator="\n")
    aucs.round(4).to_csv(OUTPUT_DIR / "test_auc.csv", index=False, lineterminator="\n")
    errors.round(4).to_csv(OUTPUT_DIR / "klaidingi.csv", index=False, encoding="utf-8-sig",
                        lineterminator="\n")
    plot_confusion(confusion, FIGURES_DIR / "klaidu_matrica.png")
    plot_curves(curves, aucs, FIGURES_DIR / "roc_pr.png")

    print(f"Parinkti nustatymai: {params}")
    print(f"Testavimo imtis: {len(test)} dūžių")
    for name, value in summary.iloc[0].items():
        print(f"  {name}: {lt(value)}")
    print("\nKlasių rodikliai:")
    print(per_class.round(3).to_string(index=False))
    print("\nKlaidų matrica (eilutės – tikra klasė):")
    print(confusion.to_string())
    print("\nPlotai po kreivėmis:")
    print(aucs.round(3).to_string(index=False))

    print(f"\nKlaidingai klasifikuota: {len(errors)} iš {len(test)}")
    pairs = errors.groupby(["klase", "prognoze"]).size().sort_values(ascending=False)
    print("Dažniausios painiavos (tikra -> prognozuota):")
    print(pairs.head(6).to_string())
    print("\nPacientai su daugiausia klaidų:")
    print(errors["pacientas"].value_counts().head(5).to_string())
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
