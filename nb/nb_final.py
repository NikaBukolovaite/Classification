import sys

from nb_common import FIGURES_DIR, OUTPUT_DIR, load_chosen, make_pipeline

import numpy as np
import pandas as pd

from common import train_test_data, xy
from config import CLASSES, FEATURES
from evaluation import (class_metrics, confusion_table, lt, one_vs_rest_curves, plot_confusion,
                        plot_curves, summary_metrics)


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


def learned_parameters(model):
    """Išmokti parametrai (skaidrės 49, 51): P(Ci) ir kiekvienos klasės bei požymio μ ir σ.
    Vienetai – po normavimo (jei normavimas parinktas)."""
    nb = model.named_steps["nb"]
    rows = []
    for i, c in enumerate(nb.classes_):
        for j, f in enumerate(FEATURES):
            rows.append({"klase": c, "P(Ci)": nb.class_prior_[i], "pozymis": f,
                         "mu": nb.theta_[i, j], "sigma": np.sqrt(nb.var_[i, j])})
    return pd.DataFrame(rows)


def gauss(x, mu, sigma):
    # g(x, μ, σ) = 1 / (√(2π)·σ) · exp(−(x − μ)² / (2σ²))   (skaidrė 51)
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)


def worked_example(model, row):
    """Vieno dūžio klasifikavimas rankiniu būdu pagal skaidres 50–53:
    P(X|Ci) = Π P(x_k|Ci), P(x_k|Ci) = g(x_k, μ_Ci, σ_Ci); klasė – didžiausia P(X|Ci)·P(Ci).
    Rezultatas tikrinamas su modelio predict_proba."""
    nb = model.named_steps["nb"]
    x = model.named_steps["apdorojimas"].transform(row[FEATURES].to_frame().T)[0]
    rows = []
    for i, c in enumerate(nb.classes_):
        densities = gauss(x, nb.theta_[i], np.sqrt(nb.var_[i]))
        likelihood = float(np.prod(densities))
        rows.append({"klase": c, **{f"P({f}|Ci)": d for f, d in zip(FEATURES, densities)},
                     "P(X|Ci)": likelihood, "P(Ci)": nb.class_prior_[i],
                     "P(X|Ci)P(Ci)": likelihood * nb.class_prior_[i]})
    table = pd.DataFrame(rows)
    table["P(Ci|X)"] = table["P(X|Ci)P(Ci)"] / table["P(X|Ci)P(Ci)"].sum()
    proba = model.predict_proba(row[FEATURES].to_frame().T)[0]
    assert np.allclose(table["P(Ci|X)"], proba), "Rankinis skaičiavimas nesutampa su modeliu"
    return table


def main():
    if "--testas" not in sys.argv:
        sys.exit("Testavimo imtis vertinama vieną kartą, kai visos baigia paiešką.\n"
                 "Tada paleiskite: python nb/nb_final.py --testas")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    params = load_chosen()
    train, test, _ = train_test_data()
    X_train, y_train = xy(train)
    X_test, y_test = xy(test)

    # Visa grandinė iš naujo mokoma visa mokymo imtimi (užduoties 3 ir 6 skaidrės)
    model = make_pipeline(**params).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    model_classes = list(model.classes_)

    summary = pd.DataFrame([summary_metrics(y_test, y_pred)])
    per_class = class_metrics(y_test, y_pred)
    confusion = confusion_table(y_test, y_pred)
    curves, aucs = one_vs_rest_curves(y_test, proba, model_classes)
    errors = misclassified(test, y_pred, proba, model_classes)
    parameters = learned_parameters(model)

    # Pavyzdžiai pagal skaidrę 53: vienas teisingas ir vienas klaidingas (užtikrinčiausias) dūžis
    correct_ids = test.loc[y_test.to_numpy() == y_pred, "id"]
    examples = {"teisingas": test[test["id"] == correct_ids.min()].iloc[0]}
    if len(errors):
        examples["klaidingas"] = test[test["id"] == errors.iloc[0]["id"]].iloc[0]
    example_tables = []
    for name, row in examples.items():
        table = worked_example(model, row)
        table.insert(0, "pavyzdys", name)
        table.insert(1, "id", row["id"])
        table.insert(2, "tikra_klase", row["klase"])
        example_tables.append(table)
    worked = pd.concat(example_tables, ignore_index=True)

    summary.round(4).to_csv(OUTPUT_DIR / "test_rodikliai.csv", index=False, lineterminator="\n")
    per_class.round(4).to_csv(OUTPUT_DIR / "test_klases.csv", index=False, lineterminator="\n")
    confusion.to_csv(OUTPUT_DIR / "klaidu_matrica.csv", encoding="utf-8-sig", lineterminator="\n")
    aucs.round(4).to_csv(OUTPUT_DIR / "test_auc.csv", index=False, lineterminator="\n")
    errors.round(4).to_csv(OUTPUT_DIR / "klaidingi.csv", index=False, encoding="utf-8-sig",
                           lineterminator="\n")
    parameters.round(6).to_csv(OUTPUT_DIR / "ismokti_parametrai.csv", index=False,
                               lineterminator="\n")
    worked.to_csv(OUTPUT_DIR / "pavyzdys_skaidre53.csv", index=False, encoding="utf-8-sig",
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
    print("\nIšmokti parametrai (P(Ci), μ, σ):")
    print(parameters.round(4).to_string(index=False))
    print("\nRankinis pavyzdys pagal skaidrę 53 (sutampa su predict_proba):")
    print(worked[["pavyzdys", "id", "tikra_klase", "klase", "P(X|Ci)", "P(Ci)", "P(Ci|X)"]]
          .to_string(index=False))

    print(f"\nKlaidingai klasifikuota: {len(errors)} iš {len(test)}")
    pairs = errors.groupby(["klase", "prognoze"]).size().sort_values(ascending=False)
    print("Dažniausios painiavos (tikra -> prognozuota):")
    print(pairs.head(6).to_string())
    print("\nPacientai su daugiausia klaidų:")
    print(errors["pacientas"].value_counts().head(5).to_string())
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
