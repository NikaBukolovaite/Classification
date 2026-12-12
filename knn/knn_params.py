import time

from knn_common import (BEYOND_K, CHOSEN_FILE, DEFAULT, FIGURES_DIR, OUTPUT_DIR, PARAM_GRID,
                        SCALER_PARAM, make_pipeline)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate

from common import (check_versions, fold_scores, grid_search, scaler_name, shuffled_training,
                    train_test_data, xy)
from config import CLASSES, N_FOLDS, PRIMARY_METRIC
from evaluation import REFERENCE, TEXT_SECONDARY, lt

PARAMS = ["normavimas", "k", "svoriai", "p"]
CHOSEN_COLOR = "#6a4ce2"
OTHER_COLORS = ["#4d4d4d", "#8c8c8c", "#bdbdbd"]


def results_table(cv_results):
    """Viena eilutė kiekvienam deriniui, tokia pačia tvarka kaip cv_results_."""
    f1 = fold_scores(cv_results, PRIMARY_METRIC)
    balanced = fold_scores(cv_results, "subalansuotas_tikslumas")
    table = pd.DataFrame({
        "normavimas": [scaler_name(v) for v in cv_results[f"param_{SCALER_PARAM}"]],
        "k": np.asarray(cv_results["param_knn__n_neighbors"], dtype=int),
        "svoriai": np.asarray(cv_results["param_knn__weights"], dtype=str),
        "p": np.asarray(cv_results["param_knn__p"], dtype=int),
        "makro_F1_vid": f1.mean(axis=1),
        "makro_F1_SD": f1.std(axis=1, ddof=1),
        "subalansuotas_tikslumas_vid": balanced.mean(axis=1),
        "subalansuotas_tikslumas_SD": balanced.std(axis=1, ddof=1),
    })
    table["makro_F1_vid_minus_SD"] = table["makro_F1_vid"] - table["makro_F1_SD"]
    for i in range(N_FOLDS):
        table[f"makro_F1_dalis_{i}"] = f1[:, i]
    table["rangas"] = table["makro_F1_vid_minus_SD"].rank(ascending=False, method="min").astype(int)
    return table


def find(table, normavimas, k, svoriai, p):
    match = table[(table["normavimas"] == normavimas) & (table["k"] == k)
                  & (table["svoriai"] == svoriai) & (table["p"] == p)]
    assert len(match) == 1
    return match.iloc[0]


def describe(row):
    return (f"{row['normavimas']}, k = {row['k']}, {row['svoriai']}, p = {row['p']} -> "
            f"{lt(row['makro_F1_vid'])} ± {lt(row['makro_F1_SD'])} "
            f"(vid. − SD = {lt(row['makro_F1_vid'] - row['makro_F1_SD'])})")


def save(table, name):
    table.round(4).to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def beyond_grid(chosen, X, y, folds):
    """Parinktas normavimas, svoriai ir p su didesniais k nei tinklelyje."""
    rows = []
    for k in BEYOND_K:
        pipeline = make_pipeline(chosen["normavimas"], k, chosen["svoriai"], int(chosen["p"]))
        scores = cross_val_score(pipeline, X, y, cv=folds, scoring=PRIMARY_METRIC, n_jobs=-1)
        rows.append({"k": k, "makro_F1_vid": scores.mean(), "makro_F1_SD": scores.std(ddof=1)})
    beyond = pd.DataFrame(rows)
    beyond["makro_F1_vid_minus_SD"] = beyond["makro_F1_vid"] - beyond["makro_F1_SD"]
    return beyond


def training_curve(chosen, X, y, folds):
    """Mokymo ir validavimo dalių makro F1 kiekvienam tinklelio k su parinktu
    normavimu, svoriais ir p (tos pačios CV dalys ir ta pati grandinė)."""
    rows = []
    for k in PARAM_GRID["knn__n_neighbors"]:
        pipeline = make_pipeline(chosen["normavimas"], k, chosen["svoriai"], int(chosen["p"]))
        scores = cross_validate(pipeline, X, y, cv=folds, scoring=PRIMARY_METRIC,
                                return_train_score=True, n_jobs=-1)
        rows.append({"k": k,
                     "mokymo_vid": scores["train_score"].mean(),
                     "mokymo_SD": scores["train_score"].std(ddof=1),
                     "validavimo_vid": scores["test_score"].mean(),
                     "validavimo_SD": scores["test_score"].std(ddof=1)})
    return pd.DataFrame(rows)


def plot_k(table, chosen, curve, path):
    """Makro F1 priklausomybė nuo k kiekvienam normavimui, kai svoriai ir atstumas
    yra parinktieji. Parinktam normavimui rodomos ±SD juostos (SD tarp 5 CV dalių)
    ir, jei curve nėra None, mokymo dalių kreivė."""
    same = table[(table["svoriai"] == chosen["svoriai"]) & (table["p"] == chosen["p"])]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    others = iter(OTHER_COLORS)
    for name in table["normavimas"].unique():
        line = same[same["normavimas"] == name].sort_values("k")
        if name == chosen["normavimas"]:
            ax.fill_between(line["k"], line["makro_F1_vid"] - line["makro_F1_SD"],
                            line["makro_F1_vid"] + line["makro_F1_SD"],
                            color=CHOSEN_COLOR, alpha=0.15, lw=0,
                            label=f"{name}, validavimo dalys ± SD")
            ax.plot(line["k"], line["makro_F1_vid"], lw=2, color=CHOSEN_COLOR,
                    label=f"{name}, validavimo dalys")
            if curve is not None:
                ax.fill_between(curve["k"], curve["mokymo_vid"] - curve["mokymo_SD"],
                                curve["mokymo_vid"] + curve["mokymo_SD"],
                                color=CHOSEN_COLOR, alpha=0.15, lw=0,
                                label=f"{name}, mokymo dalys ± SD")
                ax.plot(curve["k"], curve["mokymo_vid"], lw=2, ls="--", color=CHOSEN_COLOR,
                        label=f"{name}, mokymo dalys")
        else:
            ax.plot(line["k"], line["makro_F1_vid"], lw=1.4, color=next(others),
                    label=f"{name}, validavimo dalys")

    ax.axvline(chosen["k"], color=REFERENCE, ls="--", lw=1)
    ax.annotate(f"parinktas k = {chosen['k']}", (chosen["k"], 1), xycoords=("data", "axes fraction"),
                xytext=(-4, -4), textcoords="offset points", ha="right", va="top",
                color=TEXT_SECONDARY, fontsize=9)

    ax.set(xlabel="Kaimynų skaičius k", ylabel="Makro F1 (5 CV dalių vidurkis)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 2)))
    ax.legend(title="Normavimas", fontsize=9, title_fontsize=9,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path)
    plt.close(fig)


def main():
    check_versions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train, _, folds = train_test_data()
    X, y = xy(train)
    n_combinations = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(f"Mokymo imtis: {len(train)} dūžių, {train['pacientas'].nunique()} pacientai, "
          f"{N_FOLDS} CV dalys, derinių: {n_combinations}")

    start = time.time()
    search = grid_search(make_pipeline(), PARAM_GRID, X, y, folds)
    print(f"Paieška užtruko {time.time() - start:.0f} s")

    table = results_table(search.cv_results_)
    chosen = table.iloc[search.best_index_]
    best_mean = table.loc[table["makro_F1_vid"].idxmax()]
    default = find(table, **DEFAULT)

    comparison = pd.DataFrame([
        {"nustatymai": "numatytieji", **default.to_dict()},
        {"nustatymai": "didžiausias CV vidurkis", **best_mean.to_dict()},
        {"nustatymai": "parinkti (didžiausias vidurkis − SD)", **chosen.to_dict()},
    ])
    by_scaler = (table.loc[table.groupby("normavimas")["makro_F1_vid_minus_SD"].idxmax()]
                 .sort_values("makro_F1_vid_minus_SD", ascending=False))
    beyond = beyond_grid(chosen, X, y, folds)

    save(table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable"),
         "cv_visi_deriniai.csv")
    save(comparison, "cv_palyginimas.csv")
    save(by_scaler, "cv_normavimai.csv")
    save(beyond, "k_uz_tinklelio.csv")
    chosen[PARAMS].to_frame().T.to_csv(CHOSEN_FILE, index=False, lineterminator="\n")
    curve = None
    if chosen["svoriai"] == "uniform":
        curve = training_curve(chosen, X, y, folds)
        grid_line = table[(table["normavimas"] == chosen["normavimas"])
                          & (table["svoriai"] == chosen["svoriai"])
                          & (table["p"] == chosen["p"])].sort_values("k")
        assert np.abs(curve["validavimo_vid"].to_numpy()
                      - grid_line["makro_F1_vid"].to_numpy()).max() < 1e-9
        save(curve, "k_mokymo_kreive.csv")
    plot_k(table, chosen, curve, FIGURES_DIR / "k_itaka.png")

    print("\nCV makro F1 (vidurkis ± SD):")
    print(f"  numatytieji:             {describe(default)}")
    print(f"  didžiausias CV vidurkis: {describe(best_mean)}")
    print(f"  parinkti:                {describe(chosen)}")
    columns = PARAMS + ["makro_F1_vid", "makro_F1_SD", "makro_F1_vid_minus_SD"]
    print("\n5 geriausi deriniai pagal vid. − SD:")
    top = table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable").head(5)
    print(top[columns].round(4).to_string(index=False))
    print("\nGeriausias derinys kiekvienam normavimui:")
    print(by_scaler[columns].round(4).to_string(index=False))
    print(f"\nUž tinklelio ribų (k = {BEYOND_K[0]}–{BEYOND_K[-1]}) didžiausias vid. − SD: "
          f"{lt(beyond['makro_F1_vid_minus_SD'].max())} "
          f"(parinkto {lt(chosen['makro_F1_vid_minus_SD'])})")

    if curve is None:
        print("\nMokymo kreivė praleista: su atstuminiais (distance) svoriais mokymo įvertis "
              "visada 1, nes kiekvienas dūžis yra savo paties kaimynas 0 atstumu.")
    else:
        print("\nMokymo − validavimo makro F1 skirtumas:")
        for k in (curve["k"].iloc[0], chosen["k"], curve["k"].iloc[-1]):
            row = curve[curve["k"] == k].iloc[0]
            print(f"  k = {k}: {lt(row['mokymo_vid'], 4)} − {lt(row['validavimo_vid'], 4)} = "
                  f"{lt(row['mokymo_vid'] - row['validavimo_vid'], 4)}")

    X_shuffled, y_shuffled, _ = shuffled_training()
    shuffled_search = grid_search(make_pipeline(), PARAM_GRID, X_shuffled, y_shuffled, folds)
    shuffled = results_table(shuffled_search.cv_results_)
    assert (shuffled[PARAMS] == table[PARAMS]).all().all(), "Skiriasi derinių tvarka"
    shuffled_rows = pd.DataFrame([
        {"derinys": "parinktas tikruose duomenyse", **shuffled.iloc[search.best_index_].to_dict()},
        {"derinys": "geriausias sumaišytuose duomenyse",
         **shuffled.iloc[shuffled_search.best_index_].to_dict()},
    ])
    save(shuffled_rows, "sumaisyti_pozymiai.csv")
    chance = 1 / len(CLASSES)
    print(f"\nSu sumaišytomis požymių reikšmėmis (tikimasi apie {lt(chance)} ar mažiau):")
    print(f"  parinktas derinys: {describe(shuffled_rows.iloc[0])}")
    print(f"  geriausias derinys: {describe(shuffled_rows.iloc[1])}")
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
