"""Testavimo imties klaidų vizualizacija PCA projekcijoje (tik vizualizacija).

Klasifikatoriai mokomi ir vertinami originalioje 5 požymių erdvėje. Čia testo dūžiai tik
nupiešiami dviejose pagrindinėse komponentėse: užpildymas mediana, standartizavimas ir PCA
išmokomi mokymo imtimi ir pritaikomi testui, todėl testas projekcijos nekeičia.
Rodomos tik visų trijų metodų bendros klaidos; priskirta klasė -- dauguma iš trijų metodų
(kiekvienai bendrai klaidai bent du metodai sutampa).
Skaito rezultatai/<metodas>/test_prognozes.csv (rf, knn, nb).
Rezultatai:
  grafikai/pca_bendros_klaidos.png     -- vienas grafikas, klaidos pažymėtos, grupės užrašytos;
  grafikai/pca_klaidos_pagal_klase.png -- trys skydeliai pagal tikrąją klasę,
                                          klaidos spalvinamos priskirta klase;
  pca_svoriai.csv, pca_koordinates.csv.
Paleisti iš saugyklos šaknies: python vizualizacija_pca.py
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import trustworthiness
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluation  # nustato bendrą matplotlib stilių
from common import train_test_data, xy
from config import CLASS_COLORS, CLASSES, FEATURES, RANDOM_STATE, RESULTS_DIR
from evaluation import TEXT, TEXT_SECONDARY, lt

import matplotlib.pyplot as plt

METHODS = {"RF": "rf", "kNN": "knn", "NB": "nb"}
OUT = RESULTS_DIR / "klaidos"
FIG = OUT / "grafikai"
BACKGROUND = "#d4d4d4"
ERROR_COLOR = "#191919"
MIN_LABELLED = 15  # užrašomos tik gausios klaidų grupės
CSV = dict(index=False, lineterminator="\n", encoding="utf-8-sig")


def load_predictions(test):
    preds = {}
    for name, folder in METHODS.items():
        table = pd.read_csv(RESULTS_DIR / folder / "test_prognozes.csv").set_index("id")
        assert set(table.index) == set(test["id"]), f"{name}: testo id nesutampa"
        table = table.loc[test["id"]]
        assert (table["klase"].to_numpy() == test["klase"].to_numpy()).all()
        preds[name] = table["prognoze"].to_numpy()
    return preds


def plot_labelled(P, y_true, y_pred, wrong, patients, axis_labels, note, path):
    """Teisingi dūžiai blankiai pagal tikrąją klasę, klaidos juodos, gausios grupės užrašytos."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for c in CLASSES:
        rows = (y_true == c) & ~wrong
        ax.scatter(P[rows, 0], P[rows, 1], s=12, alpha=0.35, color=CLASS_COLORS[c], linewidths=0,
                   label=f"Klasė {c}")
    ax.scatter(P[wrong, 0], P[wrong, 1], s=22, color=ERROR_COLOR, linewidths=0,
               label="Klaida (visi 3 metodai)")
    for c in CLASSES:
        for p in CLASSES:
            rows = wrong & (y_true == c) & (y_pred == p)
            if rows.sum() < MIN_LABELLED:
                continue
            top = pd.Series(patients[rows]).value_counts()
            cx, cy = np.median(P[rows], axis=0)
            ax.annotate(f"{c} → {p}: {rows.sum()}\n(pacientas {top.index[0]}: {top.iloc[0]})",
                        xy=(cx, cy), xytext=(cx + 1.6, cy + (-0.9 if cy < 0 else 0.9)),
                        fontsize=9, color=TEXT, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.8))
    ax.set(xlabel=axis_labels[0], ylabel=axis_labels[1])
    ax.set_title(f"Visų trijų metodų bendros klaidos: {wrong.sum()} iš {len(y_true)}\n({note})",
                 fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def plot_by_true_class(P, y_true, y_pred, wrong, axis_labels, note, path):
    """Po skydelį tikrajai klasei: kitos klasės pilkos, klaidos spalvinamos priskirta klase."""
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 4.8), sharex=True, sharey=True)
    for ax, c in zip(axes, CLASSES):
        own = y_true == c
        ax.scatter(P[~own, 0], P[~own, 1], s=10, alpha=0.35, color=BACKGROUND, linewidths=0)
        ax.scatter(P[own & ~wrong, 0], P[own & ~wrong, 1], s=12, alpha=0.35,
                   color=CLASS_COLORS[c], linewidths=0)
        parts = []
        for p in CLASSES:
            rows = own & wrong & (y_pred == p)
            if rows.any():
                ax.scatter(P[rows, 0], P[rows, 1], s=30, color=CLASS_COLORS[p],
                           edgecolors=ERROR_COLOR, linewidths=0.6)
                parts.append(f"→ {p}: {rows.sum()}")
        ax.set_title(f"Tikroji klasė {c}: {(own & wrong).sum()} klaidos ({', '.join(parts)})",
                     fontsize=11)
        ax.set_xlabel(axis_labels[0])
    axes[0].set_ylabel(axis_labels[1])
    handles = [plt.scatter([], [], s=30, color=CLASS_COLORS[p], edgecolors=ERROR_COLOR,
                           linewidths=0.6) for p in CLASSES]
    fig.legend(handles, [f"priskirta {p}" for p in CLASSES], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.06), fontsize=10)
    fig.suptitle(f"Visų trijų metodų bendros klaidos pagal tikrąją klasę ({note})",
                 fontsize=12, color=TEXT_SECONDARY)
    fig.savefig(path)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, test, _ = train_test_data()
    X_train, _ = xy(train)
    X_test, y_test = xy(test)

    prep = Pipeline([("uzpildymas", SimpleImputer(strategy="median")),
                     ("normavimas", StandardScaler())]).fit(X_train)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(prep.transform(X_train))
    Z_test = prep.transform(X_test)
    P = pca.transform(Z_test)
    explained = pca.explained_variance_ratio_
    trust = trustworthiness(Z_test, P, n_neighbors=5)
    preds = load_predictions(test)

    y_true = y_test.to_numpy()
    wrong = np.logical_and.reduce([y_pred != y_true for y_pred in preds.values()])
    votes = pd.DataFrame(preds)
    majority = votes.mode(axis=1)[0].to_numpy()
    assert (votes.eq(majority, axis=0).sum(axis=1)[wrong] >= 2).all()

    axis_labels = (f"PC1 ({lt(explained[0] * 100, 1)} %)", f"PC2 ({lt(explained[1] * 100, 1)} %)")
    note = f"paaiškinta dispersija {lt(explained.sum() * 100, 1)} %, patikimumas {lt(trust, 2)}"
    patients = test["pacientas"].astype(str).to_numpy()
    plot_labelled(P, y_true, majority, wrong, patients, axis_labels, note,
                  FIG / "pca_bendros_klaidos.png")
    plot_by_true_class(P, y_true, majority, wrong, axis_labels, note,
                       FIG / "pca_klaidos_pagal_klase.png")

    loadings = pd.DataFrame(pca.components_.T, index=FEATURES, columns=["PC1", "PC2"])
    loadings.round(4).rename_axis("pozymis").reset_index().to_csv(OUT / "pca_svoriai.csv", **CSV)
    coords = test[["id", "irasas", "pacientas", "klase"]].copy()
    coords["PC1"], coords["PC2"] = P[:, 0], P[:, 1]
    for name, y_pred in preds.items():
        coords[f"prognoze_{name}"] = y_pred
    coords.round(4).to_csv(OUT / "pca_koordinates.csv", **CSV)

    print(f"Paaiškinta dispersija: PC1 {lt(explained[0])}, PC2 {lt(explained[1])}, "
          f"kartu {lt(explained.sum())}")
    print(f"Patikimumas (5 kaimynai, testo imtis): {lt(trust)}")
    print("\nKomponenčių svoriai (standartizuoti požymiai):")
    print(loadings.round(3).to_string())
    print(f"\nBendros visų trijų klaidos: {int(wrong.sum())}")
    print(pd.crosstab(y_true[wrong], majority[wrong], rownames=["tikroji"],
                      colnames=["priskirta"]).to_string())
    print(f"\nIšsaugota: {FIG}")


if __name__ == "__main__":
    main()
