import time

from nb_common import (CHOSEN_FILE, CURVE_SMOOTHING, DEFAULT, FIGURES_DIR, OUTPUT_DIR, PARAM_GRID,
                       SCALER, VAR_SMOOTHING, make_pipeline, priors_label)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from common import (SCALERS, SCORING, check_versions, fold_scores, grid_search,
                    shuffled_training, train_test_data, xy)
from config import CLASS_COLORS, CLASS_COLUMN, CLASSES, FEATURES, N_FOLDS, PRIMARY_METRIC
from evaluation import REFERENCE, TEXT_SECONDARY, lt

PARAMS = ["normavimas", "priors", "var_smoothing"]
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
        "priors": [priors_label(p["nb__priors"]) for p in params],
        "var_smoothing": [p["nb__var_smoothing"] for p in params],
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
    return (f"normavimas = {row['normavimas']}, apriorinės = {row['priors']}, "
            f"var_smoothing = {row['var_smoothing']:.0e} -> "
            f"{lt(row['makro_F1_vid'])} ± {lt(row['makro_F1_SD'])} "
            f"(vid. − SD = {lt(row['makro_F1_vid'] - row['makro_F1_SD'])})")


def save(table, name):
    # var_smoothing neapvalinamas (reikšmės iki 1e-12)
    rounded = table.copy()
    for column in rounded.columns:
        if column != "var_smoothing" and pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].round(4)
    rounded.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def default_row(X, y, folds):
    pipeline = make_pipeline(DEFAULT["normavimas"], DEFAULT["priors"], DEFAULT["var_smoothing"])
    return pd.Series({**DEFAULT, **cv_row(pipeline, X, y, folds)})


def scaler_check(chosen, X, y, folds):
    """Parinktas derinys su kiekvienu normavimu. Normuotiems požymiams rezultatai sutampa;
    be normavimo var_smoothing skaičiuojamas nuo QTc dispersijos (ms²) ir išpučia RR santykių σ."""
    rows = [{"normavimas": name, **cv_row(make_pipeline(name, chosen["priors"],
                                                        chosen["var_smoothing"]), X, y, folds)}
            for name in SCALERS]
    return pd.DataFrame(rows)


def smoothing_curve(chosen, X, y, folds):
    """Parinktos apriorinės tikimybės, keičiamas tik var_smoothing – ir už paieškos ribų
    (iki 1e3), kad matytųsi, kas nutinka, kai σ nebėra klasės standartinis nuokrypis.
    Mokymo ir validavimo dalių makro F1 – persimokymo grafikui."""
    rows = []
    for value in CURVE_SMOOTHING:
        pipeline = make_pipeline(chosen["normavimas"], chosen["priors"], value)
        rows.append({"var_smoothing": value, **cv_row(pipeline, X, y, folds, train_scores=True),
                     "max_sigma_padidejimas_proc": sigma_inflation(pipeline, X, y)})
    return pd.DataFrame(rows)


def sigma_inflation(pipeline, X, y):
    """Kiek procentų var_smoothing padidina σ, palyginti su klasės standartiniu nuokrypiu
    (didžiausias per visas klases ir požymius; modelis mokomas visa mokymo imtimi).
    Mažas skaičius reiškia, kad σ tebėra skaidrės 51 σ_Ci."""
    nb = pipeline.fit(X, y).named_steps["nb"]
    raw = nb.var_ - nb.epsilon_
    return float((np.sqrt(nb.var_ / raw).max() - 1) * 100)


def class_correlations(train):
    """Sąlyginio nepriklausomumo prielaida (skaidrės 50, 55): požymių koreliacija kiekvienoje
    klasėje atskirai. Tik mokymo imtis; trūkstamos reikšmės praleidžiamos poromis."""
    rows = []
    for c in CLASSES:
        corr = train.loc[train[CLASS_COLUMN] == c, FEATURES].corr(method="pearson")
        for i, a in enumerate(FEATURES):
            for b in FEATURES[i + 1:]:
                rows.append({"klase": c, "pozymis_1": a, "pozymis_2": b, "pearson_r": corr.loc[a, b]})
    return pd.DataFrame(rows)


def gaussian_fit(train):
    """Gauso prielaida (skaidrė 51): kiekvienos klasės ir požymio vidurkis ir SD mokymo imtyje."""
    rows = []
    for c in CLASSES:
        part = train.loc[train[CLASS_COLUMN] == c, FEATURES]
        for f in FEATURES:
            values = part[f].dropna()
            rows.append({"klase": c, "pozymis": f, "n": len(values), "vidurkis": values.mean(),
                         "SD": values.std(ddof=0), "asimetrija": values.skew()})
    return pd.DataFrame(rows)


def plot_smoothing(curve, chosen, path):
    x = curve["var_smoothing"]
    val, val_sd = curve["makro_F1_vid"], curve["makro_F1_SD"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(x, curve["mokymo_makro_F1_vid"], color=TRAIN_COLOR, lw=2, marker="o", ms=4,
            label="Mokymo dalių vidurkis")
    ax.fill_between(x, val - val_sd, val + val_sd, color=CHOSEN_COLOR, alpha=0.15, lw=0,
                    label="Validavimo ± SD")
    ax.plot(x, val, color=CHOSEN_COLOR, lw=2, marker="s", ms=4, label="Validavimo dalių vidurkis")
    ax.axvspan(max(VAR_SMOOTHING), max(x), color=REFERENCE, alpha=0.12, lw=0,
               label="Už paieškos ribų")
    ax.axvline(chosen["var_smoothing"], color=REFERENCE, ls="--", lw=1)
    ax.annotate(f"parinkta = {chosen['var_smoothing']:.0e}", (chosen["var_smoothing"], 0),
                xycoords=("data", "axes fraction"), xytext=(4, 4), textcoords="offset points",
                ha="left", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set(xlabel="var_smoothing (log skalė)", ylabel="Makro F1 (CV vidurkis)",
           title=f"Normavimas = {chosen['normavimas']}, apriorinės tikimybės = {chosen['priors']}")
    ax.title.set_color(TEXT_SECONDARY)
    ax.title.set_fontsize(9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 1)))
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path)
    plt.close(fig)


def plot_gaussians(train, path):
    """Kiekvieno požymio histograma pagal klases ir pritaikytas Gauso tankis (mokymo imtis)."""
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(3.2 * len(FEATURES), 3.2))
    for ax, f in zip(axes, FEATURES):
        values = train[f].dropna()
        low, high = values.quantile([0.005, 0.995])
        grid = np.linspace(low, high, 300)
        bins = np.linspace(low, high, 40)
        for c in CLASSES:
            v = train.loc[train[CLASS_COLUMN] == c, f].dropna()
            ax.hist(v.clip(low, high), bins=bins, density=True, alpha=0.25, color=CLASS_COLORS[c])
            mu, sd = v.mean(), v.std(ddof=0)
            ax.plot(grid, np.exp(-(grid - mu) ** 2 / (2 * sd ** 2)) / (np.sqrt(2 * np.pi) * sd),
                    color=CLASS_COLORS[c], lw=1.8, label=c)
        ax.set(title=f, yticks=[])
        ax.title.set_fontsize(10)
        ax.grid(False)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_correlations(train, path):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(4.2 * len(CLASSES), 3.8))
    for ax, c in zip(axes, CLASSES):
        corr = train.loc[train[CLASS_COLUMN] == c, FEATURES].corr().to_numpy()
        ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.grid(False)
        for i in range(len(FEATURES)):
            for j in range(len(FEATURES)):
                ax.text(j, i, lt(corr[i, j], 2), ha="center", va="center", fontsize=8,
                        color="white" if abs(corr[i, j]) > 0.6 else "#191919")
        ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=8)
        ax.set_title(f"Klasė {c}", fontsize=10)
    fig.tight_layout()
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
    default = default_row(X, y, folds)

    comparison = pd.DataFrame([
        {"nustatymai": "numatytieji", **default.to_dict()},
        {"nustatymai": "didžiausias CV vidurkis", **best_mean.to_dict()},
        {"nustatymai": "parinkti (didžiausias vidurkis − SD)", **chosen.to_dict()},
    ])
    scalers = scaler_check(chosen, X, y, folds)
    # Parinktas var_smoothing su abiem apriorinių tikimybių variantais
    priors = table[table["var_smoothing"] == chosen["var_smoothing"]]
    curve = smoothing_curve(chosen, X, y, folds)
    correlations = class_correlations(train)
    gaussians = gaussian_fit(train)

    save(table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable"),
         "cv_visi_deriniai.csv")
    save(comparison, "cv_palyginimas.csv")
    save(scalers, "cv_normavimai.csv")
    save(priors, "cv_apriorines.csv")
    save(curve, "var_smoothing_itaka.csv")
    save(correlations, "koreliacijos_klasese.csv")
    save(gaussians, "gauso_parametrai_mokymo.csv")
    chosen[PARAMS].to_frame().T.to_csv(CHOSEN_FILE, index=False, lineterminator="\n")
    plot_smoothing(curve, chosen, FIGURES_DIR / "var_smoothing_itaka.png")
    plot_gaussians(train, FIGURES_DIR / "gauso_prielaida.png")
    plot_correlations(train, FIGURES_DIR / "koreliacijos_klasese.png")

    print("\nCV makro F1 (vidurkis ± SD):")
    print(f"  numatytieji:             {describe(default)}")
    print(f"  didžiausias CV vidurkis: {describe(best_mean)}")
    print(f"  parinkti:                {describe(chosen)}")
    columns = PARAMS + ["makro_F1_vid", "makro_F1_SD", "makro_F1_vid_minus_SD"]
    print("\n5 geriausi deriniai pagal vid. − SD:")
    top = table.sort_values("makro_F1_vid_minus_SD", ascending=False, kind="stable").head(5)
    print(top[columns].round(4).to_string(index=False, formatters={"var_smoothing": "{:.0e}".format}))
    print("\nParinktas derinys su skirtingais normavimais (normuotiems turi sutapti):")
    print(scalers[["normavimas", "makro_F1_vid", "makro_F1_SD"]].round(4).to_string(index=False))
    scaled = scalers[scalers["normavimas"] != "be normavimo"]["makro_F1_vid"]
    print(f"  skirtumas tarp normuotų variantų: {scaled.max() - scaled.min():.2e}")
    print("\nApriorinių tikimybių įtaka:")
    print(priors[columns].round(4).to_string(index=False, formatters={"var_smoothing": "{:.0e}".format}))
    print("\nvar_smoothing įtaka (mokymo ir validavimo makro F1):")
    print(curve[["var_smoothing", "mokymo_makro_F1_vid", "makro_F1_vid", "makro_F1_SD",
                 "max_sigma_padidejimas_proc"]]
          .round(4).to_string(index=False, formatters={"var_smoothing": "{:.0e}".format}))
    print("\nDidžiausios |koreliacijos| klasėse (nepriklausomumo prielaida):")
    strongest = correlations.reindex(correlations["pearson_r"].abs().sort_values(ascending=False).index)
    print(strongest.head(8).round(3).to_string(index=False))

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
    print(f"\nSu sumaišytomis požymių reikšmėmis (tikimasi apie 1/{len(CLASSES)} ar mažiau):")
    print(f"  parinktas derinys: {describe(shuffled_rows.iloc[0])}")
    print(f"  geriausias derinys: {describe(shuffled_rows.iloc[1])}")
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
