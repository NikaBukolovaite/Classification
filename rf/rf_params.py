import time

from rf_common import (CHOSEN_FILE, DEFAULT, FIGURES_DIR, MORE_TREES, N_TREES, OUTPUT_DIR,
                       PARAM_GRID, SCALER, depth_label, make_pipeline, to_params, weights_label)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from common import (SCALERS, SCORING, check_versions, fold_scores, grid_search,
                    shuffled_training, train_test_data, xy)
from config import CLASSES, N_FOLDS, PRIMARY_METRIC
from evaluation import REFERENCE, TEXT_SECONDARY, lt

PARAMS = ["normavimas", "n_estimators", "max_depth", "min_samples_leaf", "max_features",
          "class_weight"]
CHOSEN_COLOR = "#6a4ce2"
TRAIN_COLOR = "#8c8c8c"


def score_columns(f1, balanced):
    """f1 ir balanced: masyvai (derinių sk. × N_FOLDS)."""
    columns = {
        "makro_F1_vid": f1.mean(axis=1),
        "makro_F1_SD": f1.std(axis=1, ddof=1),
        "subalansuotas_tikslumas_vid": balanced.mean(axis=1),
        "subalansuotas_tikslumas_SD": balanced.std(axis=1, ddof=1),
    }
    columns["makro_F1_vid_minus_SD"] = columns["makro_F1_vid"] - columns["makro_F1_SD"]
    for i in range(N_FOLDS):
        columns[f"makro_F1_dalis_{i}"] = f1[:, i]
    return columns


def results_table(cv_results):
    """Viena eilutė kiekvienam deriniui, tokia pačia tvarka kaip cv_results_."""
    params = cv_results["params"]
    table = pd.DataFrame({
        "normavimas": SCALER,
        "n_estimators": N_TREES,
        "max_depth": [depth_label(p["rf__max_depth"]) for p in params],
        "min_samples_leaf": [p["rf__min_samples_leaf"] for p in params],
        "max_features": [p["rf__max_features"] for p in params],
        "class_weight": [weights_label(p["rf__class_weight"]) for p in params],
        **score_columns(fold_scores(cv_results, PRIMARY_METRIC),
                        fold_scores(cv_results, "subalansuotas_tikslumas")),
    })
    table["rangas"] = table["makro_F1_vid_minus_SD"].rank(ascending=False, method="min").astype(int)
    return table


def cv_row(pipeline, X, y, folds, train_scores=False):
    """Viena grandinė su tomis pačiomis CV dalimis kaip paieškoje."""
    result = cross_validate(pipeline, X, y, cv=folds, scoring=SCORING, n_jobs=-1,
                            return_train_score=train_scores)
    row = {name: values[0] for name, values in score_columns(
        result[f"test_{PRIMARY_METRIC}"][None, :],
        result["test_subalansuotas_tikslumas"][None, :]).items()}
    if train_scores:
        row["mokymo_makro_F1_vid"] = result[f"train_{PRIMARY_METRIC}"].mean()
        row["mokymo_makro_F1_SD"] = result[f"train_{PRIMARY_METRIC}"].std(ddof=1)
    return row


def describe(row):
    return (f"gylis = {row['max_depth']}, lapas ≥ {row['min_samples_leaf']}, "
            f"požymių = {row['max_features']}, svoriai = {row['class_weight']}, "
            f"medžių = {row['n_estimators']} -> "
            f"{lt(row['makro_F1_vid'])} ± {lt(row['makro_F1_SD'])} "
            f"(vid. − SD = {lt(row['makro_F1_vid'] - row['makro_F1_SD'])})")


def save(table, name):
    table.round(4).to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def default_row(X, y, folds):
    pipeline = make_pipeline(SCALER, **DEFAULT)
    return pd.Series({"normavimas": SCALER, "n_estimators": DEFAULT["n_estimators"],
                      "max_depth": depth_label(DEFAULT["max_depth"]),
                      "min_samples_leaf": DEFAULT["min_samples_leaf"],
                      "max_features": "sqrt (2)",
                      "class_weight": weights_label(DEFAULT["class_weight"]),
                      **cv_row(pipeline, X, y, folds)})


def scaler_check(chosen, X, y, folds):
    """Parinktas derinys su kiekvienu normavimu: medžiams rezultatas turi nesikeisti."""
    rows = [{"normavimas": name, **cv_row(make_pipeline(name, **to_params(chosen)), X, y, folds)}
            for name in SCALERS]
    return pd.DataFrame(rows)


def depth_curve(chosen, X, y, folds):
    """Parinkti kiti parametrai, keičiamas tik gylis. Mokymo ir validavimo makro F1."""
    rows = []
    for depth in PARAM_GRID["rf__max_depth"]:
        params = {**to_params(chosen), "max_depth": depth}
        rows.append({"max_depth": depth_label(depth),
                     **cv_row(make_pipeline(SCALER, **params), X, y, folds, train_scores=True)})
    return pd.DataFrame(rows)


def trees_curve(chosen, X, y, folds):
    """Parinktas derinys su skirtingu medžių skaičiumi."""
    rows = []
    for n in MORE_TREES:
        params = {**to_params(chosen), "n_estimators": n}
        rows.append({"n_estimators": n, **cv_row(make_pipeline(SCALER, **params), X, y, folds)})
    return pd.DataFrame(rows)


def plot_depth(curve, chosen, path):
    """Persimokymo grafikas: mokymo ir validavimo dalių makro F1 pagal medžio gylį."""
    x = np.arange(len(curve))
    labels = [str(d) for d in curve["max_depth"]]
    val, val_sd = curve["makro_F1_vid"], curve["makro_F1_SD"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(x, curve["mokymo_makro_F1_vid"], color=TRAIN_COLOR, lw=2, marker="o", ms=5,
            label="Mokymo dalių vidurkis")
    ax.fill_between(x, val - val_sd, val + val_sd, color=CHOSEN_COLOR, alpha=0.15, lw=0,
                    label="Validavimo ± SD")
    ax.plot(x, val, color=CHOSEN_COLOR, lw=2, marker="s", ms=5, label="Validavimo dalių vidurkis")

    chosen_x = labels.index(str(chosen["max_depth"]))
    ax.axvline(chosen_x, color=REFERENCE, ls="--", lw=1)
    ax.annotate(f"parinktas gylis = {chosen['max_depth']}", (chosen_x, 0),
                xycoords=("data", "axes fraction"), xytext=(4, 4), textcoords="offset points",
                ha="left", va="bottom", color=TEXT_SECONDARY, fontsize=9)

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.02)
    ax.set(xlabel="Didžiausias medžio gylis (max_depth)", ylabel="Makro F1 (CV vidurkis)",
           title=(f"Lapas ≥ {chosen['min_samples_leaf']}, požymių = {chosen['max_features']}, "
                  f"svoriai = {chosen['class_weight']}, medžių = {chosen['n_estimators']}"))
    ax.title.set_color(TEXT_SECONDARY)
    ax.title.set_fontsize(9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 1)))
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path)
    plt.close(fig)


def plot_trees(curve, path):
    n, val, sd = curve["n_estimators"], curve["makro_F1_vid"], curve["makro_F1_SD"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.fill_between(n, val - sd, val + sd, color=CHOSEN_COLOR, alpha=0.15, lw=0, label="± SD")
    ax.plot(n, val, color=CHOSEN_COLOR, lw=2, marker="s", ms=5, label="Validavimo dalių vidurkis")
    ax.axvline(N_TREES, color=REFERENCE, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(list(n), [str(v) for v in n])
    ax.minorticks_off()
    ax.set(xlabel="Medžių skaičius (n_estimators)", ylabel="Makro F1 (CV vidurkis)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 2)))
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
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
          f"{N_FOLDS} CV dalys, derinių: {n_combinations} (po {N_TREES} medžių)")

    start = time.time()
    search = grid_search(make_pipeline(), PARAM_GRID, X, y, folds)
    print(f"Paieška užtruko {time.time() - start:.0f} s")

    table = results_table(search.cv_results_)
    chosen = table.iloc[search.best_index_]
    best_mean = table.loc[table["makro_F1_vid"].idxmax()]
    default = default_row(X, y, folds)

    comparison = pd.DataFrame([
        {"nustatymai": "numatytieji", **default.to_dict()},
        {"nustatymai": "didžiausias CV vidurkis", **best_mean.to_dict()},
        {"nustatymai": "parinkti (didžiausias vidurkis − SD)", **chosen.to_dict()},
    ])
    scalers = scaler_check(chosen, X, y, folds)
    depth = depth_curve(chosen, X, y, folds)
    trees = trees_curve(chosen, X, y, folds)

    save(table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable"),
         "cv_visi_deriniai.csv")
    save(comparison, "cv_palyginimas.csv")
    save(scalers, "cv_normavimai.csv")
    save(depth, "gylio_itaka.csv")
    save(trees, "medziu_skaicius.csv")
    chosen[PARAMS].to_frame().T.to_csv(CHOSEN_FILE, index=False, lineterminator="\n")
    plot_depth(depth, chosen, FIGURES_DIR / "gylio_itaka.png")
    plot_trees(trees, FIGURES_DIR / "medziu_skaicius.png")

    print("\nCV makro F1 (vidurkis ± SD):")
    print(f"  numatytieji:             {describe(default)}")
    print(f"  didžiausias CV vidurkis: {describe(best_mean)}")
    print(f"  parinkti:                {describe(chosen)}")
    columns = PARAMS[2:] + ["makro_F1_vid", "makro_F1_SD", "makro_F1_vid_minus_SD"]
    print("\n5 geriausi deriniai pagal vid. − SD:")
    top = table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable").head(5)
    print(top[columns].round(4).to_string(index=False))

    print("\nParinktas derinys su skirtingais normavimais (medžiams turi sutapti):")
    print(scalers[["normavimas", "makro_F1_vid", "makro_F1_SD"]].round(4).to_string(index=False))
    spread = scalers["makro_F1_vid"].max() - scalers["makro_F1_vid"].min()
    print(f"  skirtumas tarp normavimų: {spread:.2e}")

    print("\nGylio įtaka (mokymo ir validavimo makro F1):")
    print(depth[["max_depth", "mokymo_makro_F1_vid", "makro_F1_vid", "makro_F1_SD"]]
          .round(4).to_string(index=False))
    print("\nMedžių skaičiaus įtaka:")
    print(trees[["n_estimators", "makro_F1_vid", "makro_F1_SD", "makro_F1_vid_minus_SD"]]
          .round(4).to_string(index=False))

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
    # Atsitiktinio spėjimo lygis: makro F1 ≈ 1 / klasių skaičius
    print(f"\nSu sumaišytomis požymių reikšmėmis (tikimasi apie {lt(1 / len(CLASSES), 2)} ar mažiau):")
    print(f"  parinktas derinys: {describe(shuffled_rows.iloc[0])}")
    print(f"  geriausias derinys: {describe(shuffled_rows.iloc[1])}")
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
