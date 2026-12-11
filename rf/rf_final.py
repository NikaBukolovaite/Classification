import sys
import time

from rf_common import FIGURES_DIR, OUTPUT_DIR, load_chosen, make_pipeline

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from common import train_test_data, xy
from config import FEATURES, PRIMARY_METRIC, RANDOM_STATE
from evaluation import (TEXT, class_metrics, confusion_table, lt, one_vs_rest_curves,
                        plot_confusion, plot_curves, save_test_predictions, summary_metrics)

BAR_COLOR = "#6a4ce2"
N_REPEATS = 30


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


def feature_importance(model, X_test, y_test):
    """MDI – iš mokymo imties medžių (priemaišos sumažėjimas).
    Perstatymo svarba – makro F1 sumažėjimas testavimo imtyje, kai požymis sumaišomas.
    Tik interpretacijai: požymiai neatrenkami, testas parametrams nenaudojamas."""
    mdi = model.named_steps["rf"].feature_importances_
    perm = permutation_importance(model, X_test, y_test, scoring=PRIMARY_METRIC,
                                  n_repeats=N_REPEATS, random_state=RANDOM_STATE, n_jobs=-1)
    table = pd.DataFrame({"pozymis": FEATURES, "MDI": mdi,
                          "perstatymo_svarba_vid": perm.importances_mean,
                          "perstatymo_svarba_SD": perm.importances_std})
    return table.sort_values("MDI", ascending=False).reset_index(drop=True)


def plot_importance(table, path):
    """Du matai skirtingose skalėse – dvi atskiros ašys, ne viena su dviem skalėmis."""
    order = table.sort_values("MDI")
    fig, (ax_mdi, ax_perm) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    ax_mdi.barh(order["pozymis"], order["MDI"], color=BAR_COLOR, height=0.6)
    ax_perm.barh(order["pozymis"], order["perstatymo_svarba_vid"],
                 xerr=order["perstatymo_svarba_SD"], color=BAR_COLOR, height=0.6,
                 error_kw={"ecolor": TEXT, "lw": 1, "capsize": 3})
    spreads = (0 * order["MDI"], order["perstatymo_svarba_SD"])
    for ax, column, spread in zip((ax_mdi, ax_perm), ("MDI", "perstatymo_svarba_vid"), spreads):
        for y, (value, sd) in enumerate(zip(order[column], spread)):
            # Etiketė už klaidos juostos galo
            ax.annotate(lt(value), (max(value, 0) + sd, y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 2)))
        ax.margins(x=0.18)
    ax_mdi.set(title="MDI (mokymo imtis)", xlabel="Priemaišos sumažėjimo dalis")
    ax_perm.set(title=f"Perstatymo svarba (testavimo imtis, {N_REPEATS} kartų)",
                xlabel="Makro F1 sumažėjimas")
    for ax in (ax_mdi, ax_perm):
        ax.title.set_fontsize(10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    if "--testas" not in sys.argv:
        sys.exit("Testavimo imtis vertinama vieną kartą, kai visos baigia paiešką.\n"
                 "Tada paleiskite: python rf/rf_final.py --testas")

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
    importance = feature_importance(model, X_test, y_test)

    save_test_predictions(OUTPUT_DIR, test, y_pred, proba, model_classes, fit_seconds,
                          predict_seconds)
    summary.round(4).to_csv(OUTPUT_DIR / "test_rodikliai.csv", index=False, lineterminator="\n")
    per_class.round(4).to_csv(OUTPUT_DIR / "test_klases.csv", index=False, lineterminator="\n")
    confusion.to_csv(OUTPUT_DIR / "klaidu_matrica.csv", encoding="utf-8-sig", lineterminator="\n")
    aucs.round(4).to_csv(OUTPUT_DIR / "test_auc.csv", index=False, lineterminator="\n")
    errors.round(4).to_csv(OUTPUT_DIR / "klaidingi.csv", index=False, encoding="utf-8-sig",
                           lineterminator="\n")
    importance.round(4).to_csv(OUTPUT_DIR / "pozymiu_svarba.csv", index=False, lineterminator="\n")
    plot_confusion(confusion, FIGURES_DIR / "klaidu_matrica.png")
    plot_curves(curves, aucs, FIGURES_DIR / "roc_pr.png")
    plot_importance(importance, FIGURES_DIR / "pozymiu_svarba.png")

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
    print("\nPožymių svarba:")
    print(importance.round(3).to_string(index=False))

    print(f"\nKlaidingai klasifikuota: {len(errors)} iš {len(test)}")
    pairs = errors.groupby(["klase", "prognoze"]).size().sort_values(ascending=False)
    print("Dažniausios painiavos (tikra -> prognozuota):")
    print(pairs.head(6).to_string())
    print("\nPacientai su daugiausia klaidų:")
    print(errors["pacientas"].value_counts().head(5).to_string())
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
