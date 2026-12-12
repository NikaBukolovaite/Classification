"""Grupės požymių analizė: kurie požymiai labiausiai lemia klasifikavimą (tik analizė).

Du lygmenys:
1. Duomenys (be modelio, tik mokymo imtis, trūkstamos reikšmės kiekvienam požymiui
   išmetamos). Kiekvienam požymiui -- skaidrių [s.15-28] požymio parinkimo matai,
   skaičiuojami geriausiam dvejetainiam skaidymui A <= slenkstis ir A > slenkstis
   (slenkstis -- gretimų surikiuotų reikšmių vidurio taškas [s.24-25]); skaidymą randa
   scikit-learn vieno skaidymo sprendimų medis (DecisionTreeClassifier(max_depth=1)):
     - informacinė nauda Gain(A) = Info(D) - Info_A(D), bitais [s.15-18];
     - naudos santykis GainRatio(A) = Gain(A) / SplitInfo_A(D) [s.26-27];
     - Gini sumažėjimas gini(D) - gini_A(D) [s.28];
   ir Kruskalo ir Voliso efekto dydis epsilon^2 (kaip klaidu_analize.py).
2. Modeliai. Kiekvieno metodo galutinis modelis (parinkti parametrai iš
   rezultatai/<metodas>/pasirinkti_parametrai.csv) išmokomas visa mokymo imtimi, kaip
   *_final.py. Patikrinama, kad jo testo prognozės sutampa su test_prognozes.csv.
   Perstatymo svarba: vieno požymio reikšmės testavimo imtyje sumaišomos atsitiktine
   tvarka (plg. metodikos 9 žingsnį) ir matuojamas makro F1 sumažėjimas; 30 kartojimų,
   tie patys nustatymai kaip rf_final.py. Visiems metodams ta pati procedūra, todėl
   stulpeliai palyginami.
Požymiai neatrenkami, modeliai neperrenkami, testas parametrams nenaudojamas.
Rezultatai: rezultatai/pozymiai/*.csv ir rezultatai/pozymiai/grafikai/perstatymo_svarba.png.
Paleisti iš saugyklos šaknies (po visų *_final.py --testas): python pozymiu_analize.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for folder in ("nb", "knn", "rf"):
    sys.path.insert(0, str(ROOT / folder))

import nb_common
import knn_common
import rf_common

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from common import train_test_data, xy
from config import CLASSES, FEATURES, PRIMARY_METRIC, RANDOM_STATE, RESULTS_DIR
from evaluation import TEXT, lt, plt

METHODS = {"RF": rf_common, "kNN": knn_common, "NB": nb_common}
METHOD_COLORS = {"RF": "#1b9e77", "kNN": "#d95f02", "NB": "#7570b3"}  # kaip palyginimas.py
N_REPEATS = 30  # kaip rf_final.py
OUT = RESULTS_DIR / "pozymiai"
FIG = OUT / "grafikai"
CSV = dict(index=False, lineterminator="\n", encoding="utf-8-sig")


def best_split(x, y, criterion):
    """Skaidrių [s.24-25] dvejetainis skaidymas tolydžiam požymiui: vieno skaidymo sprendimų
    medis (scikit-learn) surikiuoja reikšmes, tikrina gretimų reikšmių vidurio taškus ir
    renkasi mažiausią priemaišą. Grąžina (priemaišos sumažėjimas, slenkstis, kairės dalies dalis).
    criterion="entropy" -- informacinė nauda bitais [s.15-18], "gini" -- Gini sumažėjimas [s.28]."""
    tree = DecisionTreeClassifier(max_depth=1, criterion=criterion,
                                  random_state=RANDOM_STATE).fit(x.reshape(-1, 1), y).tree_
    left, right = tree.children_left[0], tree.children_right[0]
    n = tree.weighted_n_node_samples
    after = (n[left] * tree.impurity[left] + n[right] * tree.impurity[right]) / n[0]
    return tree.impurity[0] - after, tree.threshold[0], n[left] / n[0]


def split_info(share):
    """SplitInfo_A(D) dviem dalims [s.27], bitais."""
    p = np.array([share, 1 - share])
    return -(p * np.log2(p)).sum()


def data_measures(train):
    k = len(CLASSES)
    rows = []
    for f in FEATURES:
        known = train[f].notna()
        x, y = train.loc[known, f].to_numpy(float), train.loc[known, "klase"].to_numpy()
        gain, threshold, share = best_split(x, y, "entropy")
        gini_drop, gini_threshold, _ = best_split(x, y, "gini")
        h = kruskal(*[x[y == c] for c in CLASSES]).statistic
        rows.append({"pozymis": f, "n": int(known.sum()),
                     "info_nauda": gain, "slenkstis_info": threshold,
                     "naudos_santykis": gain / split_info(share),
                     "gini_sumazejimas": gini_drop, "slenkstis_gini": gini_threshold,
                     "epsilon2": (h - k + 1) / (len(x) - k)})
    return pd.DataFrame(rows)


def model_importance(train, test):
    X_train, y_train = xy(train)
    X_test, y_test = xy(test)
    rows, repeats = [], []
    for name, module in METHODS.items():
        model = module.make_pipeline(**module.load_chosen()).fit(X_train, y_train)
        saved = pd.read_csv(module.OUTPUT_DIR / "test_prognozes.csv").set_index("id")
        assert (model.predict(X_test) == saved.loc[test["id"], "prognoze"].to_numpy()).all(), \
            f"{name}: modelio prognozės nesutampa su test_prognozes.csv (perleiskite *_final.py --testas)"
        baseline = f1_score(y_test, model.predict(X_test), average="macro")
        perm = permutation_importance(model, X_test, y_test, scoring=PRIMARY_METRIC,
                                      n_repeats=N_REPEATS, random_state=RANDOM_STATE, n_jobs=-1)
        for f, values in zip(FEATURES, perm.importances):
            repeats += [{"metodas": name, "pozymis": f, "kartojimas": r, "makro_F1_sumazejimas": v}
                        for r, v in enumerate(values)]
        for f, mean, sd in zip(FEATURES, perm.importances_mean, perm.importances_std):
            rows.append({"metodas": name, "pozymis": f, "makro_F1_visi_pozymiai": baseline,
                         "makro_F1_sumazejimas_vid": mean, "makro_F1_sumazejimas_SD": sd,
                         "sumazejimas_proc": 100 * mean / baseline})
    table = pd.DataFrame(rows)
    table["rangas"] = (table.groupby("metodas")["makro_F1_sumazejimas_vid"]
                       .rank(ascending=False, method="min").astype(int))
    return table, pd.DataFrame(repeats)


def plot_importance(table, repeats, order, path):
    """Kaip scikit-learn pavyzdyje: horizontalios stačiakampės diagramos, viena požymiui,
    iš 30 kartojimų makro F1 sumažėjimų; punktyras ties 0 (požymis nepadeda).
    Po skydelį metodui, ta pati požymių tvarka ir x skalė."""
    names = list(METHODS)
    fig, axes = plt.subplots(1, len(names), figsize=(4.1 * len(names), 3.3), sharey=True,
                             sharex=True)
    for ax, name in zip(axes, names):
        data = [repeats.query("metodas == @name and pozymis == @f")["makro_F1_sumazejimas"]
                for f in order]
        ax.boxplot(data, orientation="horizontal", whis=10, widths=0.55, patch_artist=True,
                   boxprops={"facecolor": METHOD_COLORS[name], "alpha": 0.75, "linewidth": 0.8},
                   medianprops={"color": TEXT, "linewidth": 1.2},
                   whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8})
        ax.axvline(0, color=TEXT, ls="--", lw=0.9)
        means = table[table["metodas"] == name].set_index("pozymis").loc[order]
        for i, (mean, top) in enumerate(zip(means["makro_F1_sumazejimas_vid"],
                                            [d.max() for d in data]), start=1):
            ax.annotate(lt(mean), (max(top, 0), i), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        base = means["makro_F1_visi_pozymiai"].iloc[0]
        ax.set_title(f"{name} (makro F1 su visais požymiais {lt(base)})", fontsize=10)
        ax.set_xlabel("Makro F1 sumažėjimas")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 2)))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(1, len(order) + 1), order)
    axes[0].invert_yaxis()
    fig.suptitle(f"Perstatymo svarba (testavimo imtis, {N_REPEATS} kartojimų)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, test, _ = train_test_data()

    data = data_measures(train)
    importance, repeats = model_importance(train, test)
    order = (importance.groupby("pozymis")["makro_F1_sumazejimas_vid"].mean()
             .sort_values(ascending=False).index.tolist())

    for column in ["info_nauda", "naudos_santykis", "gini_sumazejimas", "epsilon2"]:
        data[f"rangas_{column}"] = data[column].rank(ascending=False, method="min").astype(int)
    ranks = importance.pivot(index="pozymis", columns="metodas", values="rangas")[list(METHODS)]
    ranks.columns = [f"rangas_{c}" for c in ranks.columns]
    summary = data.set_index("pozymis")[["rangas_info_nauda", "rangas_naudos_santykis",
                                         "rangas_gini_sumazejimas", "rangas_epsilon2"]]
    summary = summary.join(ranks).loc[order].reset_index()

    data.round(4).to_csv(OUT / "pozymiu_informatyvumas.csv", **CSV)
    importance.round(4).to_csv(OUT / "perstatymo_svarba.csv", **CSV)
    summary.to_csv(OUT / "pozymiu_rangai.csv", **CSV)
    repeats.round(5).to_csv(OUT / "perstatymo_kartojimai.csv", **CSV)
    plot_importance(importance, repeats, order, FIG / "perstatymo_svarba.png")

    print("Duomenų lygmuo (mokymo imtis, geriausias dvejetainis skaidymas):")
    print(data.round(4).to_string(index=False))
    print("\nModelių lygmuo (makro F1 sumažėjimas testavimo imtyje):")
    print(importance.pivot(index="pozymis", columns="metodas",
                           values="makro_F1_sumazejimas_vid")[list(METHODS)].loc[order]
          .round(4).to_string())
    print("\nRangai (1 -- svarbiausias):")
    print(summary.to_string(index=False))
    print(f"\nIšsaugota: {OUT}")


if __name__ == "__main__":
    main()
