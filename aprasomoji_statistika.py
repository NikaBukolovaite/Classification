# Aprašomoji statistika ir išskirtys pagal klases ataskaitos 2 skyriui.
# Skaičiuojama visai sutvarkytai aibei prieš dalijimą: tai tik duomenų aprašas,
# modeliams ir jų parametrams šie skaičiai nenaudojami.
import numpy as np
import pandas as pd

from common import check_versions, load_data
from config import CLASS_COLUMN, CLASSES, FEATURES, RESULTS_DIR
from evaluation import TEXT, lt, plt

OUTPUT_DIR = RESULTS_DIR / "duomenys"

MILD = 1.5      # vidutinės išskirtys: už Q1 − 1,5·IQR arba Q3 + 1,5·IQR
EXTREME = 3.0   # ekstremalios išskirtys: už Q1 − 3·IQR arba Q3 + 3·IQR
ALL_CLASSES = "visos"

# Koreliacijos stiprumas pagal |r| (Evans, 1996)
STRENGTH = [(0.2, "labai silpna"), (0.4, "silpna"), (0.6, "vidutine"), (0.8, "stipri"),
            (np.inf, "labai stipri")]


def save(table, name):
    table.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def describe(data):
    """Kiekvienam požymiui: visa aibė (klase = „visos“) ir kiekviena klasė atskirai."""
    rows = []
    for feature in FEATURES:
        for c in [ALL_CLASSES] + CLASSES:
            part = data if c == ALL_CLASSES else data[data[CLASS_COLUMN] == c]
            values = part[feature].dropna()
            rows.append({"pozymis": feature, "klase": c, "n": len(values),
                         "vidurkis": values.mean(), "SD": values.std(ddof=1),
                         "min": values.min(), "Q1": values.quantile(0.25),
                         "mediana": values.median(), "Q3": values.quantile(0.75),
                         "max": values.max()})
    return pd.DataFrame(rows)


def strength(r):
    return next(label for limit, label in STRENGTH if abs(r) < limit)


def correlations(data):
    """Visos aibės požymių koreliacijos (trūkstamos reikšmės praleidžiamos poromis).
    Pearsono – tiesinis ryšys; Spearmano – monotoninis, atsparesnis išskirtims
    (RR_sant_post, QRS turi ilgas uodegas)."""
    pearson = data[FEATURES].corr(method="pearson")
    spearman = data[FEATURES].corr(method="spearman")
    rows = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            rows.append({"pozymis_1": a, "pozymis_2": b,
                         "n": int(data[[a, b]].dropna().shape[0]),
                         "pearson_r": pearson.loc[a, b], "spearman_rho": spearman.loc[a, b],
                         "stiprumas_pagal_pearson": strength(pearson.loc[a, b])})
    pairs = pd.DataFrame(rows)
    pairs = pairs.reindex(pairs["pearson_r"].abs().sort_values(ascending=False).index)
    summary = (pairs["stiprumas_pagal_pearson"].value_counts()
               .reindex([label for _, label in STRENGTH], fill_value=0)
               .rename_axis("stiprumas").rename("poru_sk").reset_index())
    return pearson, spearman, pairs.reset_index(drop=True), summary


def plot_correlations(pearson, spearman, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, matrix, title in zip(axes, (pearson, spearman), ("Pearsono r", "Spearmano ρ")):
        values = matrix.to_numpy()
        ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.grid(False)
        for i in range(len(FEATURES)):
            for j in range(len(FEATURES)):
                ax.text(j, i, lt(values[i, j], 2), ha="center", va="center", fontsize=8,
                        color="white" if abs(values[i, j]) > 0.6 else TEXT)
        ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=8)
        ax.set_title(f"{title} (visa aibė)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outlier_flags(data, k):
    """Ribos skaičiuojamos kiekvienai klasei ir požymiui atskirai, kaip LD1–LD3."""
    flags = pd.DataFrame(False, index=data.index, columns=FEATURES)
    for c in CLASSES:
        rows = data[CLASS_COLUMN] == c
        for feature in FEATURES:
            values = data.loc[rows, feature]
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            outside = (values < q1 - k * iqr) | (values > q3 + k * iqr)
            flags.loc[rows, feature] = outside.fillna(False)
    return flags


def outlier_table(data):
    mild_flags = outlier_flags(data, MILD)
    extreme_flags = outlier_flags(data, EXTREME)
    # Vidutinė išskirtis: už 1,5·IQR ribų, bet ne už 3·IQR ribų
    only_mild = mild_flags & ~extreme_flags
    rows = []
    for feature in FEATURES:
        row = {"pozymis": feature}
        for c in CLASSES:
            in_class = data[CLASS_COLUMN] == c
            row[f"{c}_vidutines"] = int(only_mild.loc[in_class, feature].sum())
            row[f"{c}_ekstremalios"] = int(extreme_flags.loc[in_class, feature].sum())
        row["viso_vidutines"] = int(only_mild[feature].sum())
        row["viso_ekstremalios"] = int(extreme_flags[feature].sum())
        rows.append(row)

    # Dūžiai, turintys bent vieną išskirtį (dūžis skaičiuojamas pagal griežčiausią tipą)
    any_extreme = extreme_flags.any(axis=1)
    any_mild = mild_flags.any(axis=1) & ~any_extreme
    row = {"pozymis": "duziu su isskirtimi"}
    for c in CLASSES:
        in_class = data[CLASS_COLUMN] == c
        row[f"{c}_vidutines"] = int(any_mild[in_class].sum())
        row[f"{c}_ekstremalios"] = int(any_extreme[in_class].sum())
    row["viso_vidutines"] = int(any_mild.sum())
    row["viso_ekstremalios"] = int(any_extreme.sum())
    rows.append(row)
    return pd.DataFrame(rows), any_extreme


def main():
    check_versions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()  # RR_vid klaidos jau pažymėtos kaip trūkstamos
    data = data[data[CLASS_COLUMN].isin(CLASSES)].reset_index(drop=True)

    stats = describe(data)
    outliers, any_extreme = outlier_table(data)
    extreme_by_record = (data[any_extreme].groupby([CLASS_COLUMN, "irasas"]).size()
                         .rename("ekstremaliu_duziu").reset_index()
                         .sort_values("ekstremaliu_duziu", ascending=False))

    pearson, spearman, pairs, strength_summary = correlations(data)

    save(stats.round(4), "aprasomoji_statistika.csv")
    pearson.round(4).rename_axis("pozymis").reset_index().pipe(save, "koreliacijos_pearson.csv")
    spearman.round(4).rename_axis("pozymis").reset_index().pipe(save, "koreliacijos_spearman.csv")
    save(pairs.round(4), "koreliacijos_poros.csv")
    save(strength_summary, "koreliacijos_santrauka.csv")
    plot_correlations(pearson, spearman, OUTPUT_DIR / "koreliacijos.png")
    save(outliers, "isskirtys.csv")
    save(extreme_by_record, "ekstremalios_pagal_irasus.csv")

    print(f"Dūžių: {len(data)}, klasės: {CLASSES}")
    print("\nAprašomoji statistika:")
    print(stats.round(3).to_string(index=False))
    print("\nKoreliacijos (visa aibė), stipriausios poros pirmos:")
    print(pairs.round(3).to_string(index=False))
    print("\nKoreliacijos stiprumo santrauka (pagal |Pearsono r|):")
    print(strength_summary.to_string(index=False))
    print("\nIšskirtys (vidutinės – tarp 1,5 ir 3 IQR, ekstremalios – už 3 IQR):")
    print(outliers.to_string(index=False))
    print("\nĮrašai, kuriuose daugiausia dūžių su ekstremaliomis išskirtimis:")
    print(extreme_by_record.head(10).to_string(index=False))
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()