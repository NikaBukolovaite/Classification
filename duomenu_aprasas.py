import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from common import check_versions, load_split, patient_of
from config import (CLASS_COLUMN, CLASSES, DROPPED_CLASSES, FEATURES, INPUT_FILE, RESULTS_DIR,
                    RR_VID_ERROR_MS)

OUTPUT_DIR = RESULTS_DIR / "duomenys"


def save(table, name):
    table.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))


def classes_and_patients(data):
    rows = []
    for c in CLASSES:
        part = data[data[CLASS_COLUMN] == c]
        top = part["irasas"].value_counts()
        rows.append({"klase": c, "duziu": len(part), "irasu": part["irasas"].nunique(),
                     "pacientu": part["pacientas"].nunique(),
                     "didziausias_irasas": top.index[0], "jo_duziu": top.iloc[0]})
    rows.append({"klase": "viso", "duziu": len(data), "irasu": data["irasas"].nunique(),
                 "pacientu": data["pacientas"].nunique(), "didziausias_irasas": "", "jo_duziu": ""})
    return pd.DataFrame(rows)


def beats_by_patient(data):
    kept = data[data["imtis"] != "atmesta"]
    sample = kept.groupby("pacientas")["imtis"].agg(lambda s: s.iloc[0])
    assert (kept.groupby("pacientas")["imtis"].nunique() == 1).all(), "Pacientas abiejose imtyse"
    fold = kept.groupby("pacientas")["cv_dalis"].agg(lambda s: s.iloc[0])
    table = (pd.crosstab(data["pacientas"], data[CLASS_COLUMN]).reindex(columns=CLASSES, fill_value=0))
    table.columns = [f"{c}_duziu" for c in CLASSES]
    table.insert(0, "irasai", data.groupby("pacientas")["irasas"]
                 .agg(lambda s: ", ".join(sorted(s.astype(str).unique()))))
    table.insert(1, "imtis", sample)
    table.insert(2, "cv_dalis", fold.astype("Int64").where(sample == "mokymo"))
    table["viso_duziu"] = table[[f"{c}_duziu" for c in CLASSES]].sum(axis=1)
    table["klasiu_sk"] = (table[[f"{c}_duziu" for c in CLASSES]] > 0).sum(axis=1)
    table["klases"] = table[[f"{c}_duziu" for c in CLASSES]].gt(0).apply(
        lambda row: "+".join(c for c in CLASSES if row[f"{c}_duziu"]), axis=1)
    table = table.rename_axis("pacientas").reset_index()
    return table.sort_values(["imtis", "viso_duziu"], ascending=[True, False]).reset_index(drop=True)


def patient_class_combinations(by_patient):
    rows = []
    for (sample, combo), part in by_patient.groupby(["imtis", "klases"]):
        rows.append({"imtis": sample, "klases": combo, "klasiu_sk": part["klasiu_sk"].iloc[0],
                     "pacientu": len(part),
                     **{f"{c}_duziu": int(part[f"{c}_duziu"].sum()) for c in CLASSES},
                     "pacientai": ", ".join(part["pacientas"])})
    for combo, part in by_patient.groupby("klases"):
        rows.append({"imtis": "visa aibe", "klases": combo, "klasiu_sk": part["klasiu_sk"].iloc[0],
                     "pacientu": len(part),
                     **{f"{c}_duziu": int(part[f"{c}_duziu"].sum()) for c in CLASSES},
                     "pacientai": ", ".join(part["pacientas"])})
    order = {"mokymo": 0, "testavimo": 1, "visa aibe": 2}
    table = pd.DataFrame(rows)
    return (table.sort_values(["imtis", "klasiu_sk", "klases"], key=lambda col: col.map(order)
                              if col.name == "imtis" else col).reset_index(drop=True))


def missing_values(data):
    table = data[FEATURES].isna().sum().rename_axis("pozymis").reset_index(name="trukstamu")
    table["procentai"] = table["trukstamu"] / len(data) * 100
    return table


def sample_composition(data):
    rows = []
    for sample in ["mokymo", "testavimo", "atmesta"]:
        part = data[data["imtis"] == sample]
        for c in CLASSES:
            in_class = part[part[CLASS_COLUMN] == c]
            rows.append({"imtis": sample, "klase": c, "duziu": len(in_class),
                         "pacientu": in_class["pacientas"].nunique(),
                         "pacientai": ", ".join(sorted(in_class["pacientas"].unique()))})
    return pd.DataFrame(rows)


def fold_composition(data):
    """Klasių dūžiai kiekvienoje CV dalyje (mokymo imtis) ir testavimo imtyje.
    Daugiausia A dūžių turintis pacientas rodo, kodėl A pasiskirsto netolygiai."""
    rows = []
    parts = [(f"CV dalis {k}", data[(data["imtis"] == "mokymo") & (data["cv_dalis"] == k)])
             for k in sorted(data.loc[data["imtis"] == "mokymo", "cv_dalis"].unique())]
    parts += [("mokymo viso", data[data["imtis"] == "mokymo"]),
              ("testavimo", data[data["imtis"] == "testavimo"])]
    for name, part in parts:
        counts = part[CLASS_COLUMN].value_counts().reindex(CLASSES, fill_value=0)
        a_top = part.loc[part[CLASS_COLUMN] == "A", "pacientas"].value_counts()
        rows.append({"dalis": name, **{f"{c}_duziu": int(counts[c]) for c in CLASSES},
                     "viso_duziu": len(part),
                     **{f"{c}_proc": counts[c] / len(part) * 100 for c in CLASSES},
                     "pacientu": part["pacientas"].nunique(),
                     "daugiausia_A_pacientas": a_top.index[0] if len(a_top) else "",
                     "jo_A_duziu": int(a_top.iloc[0]) if len(a_top) else 0,
                     "pacientai": ", ".join(sorted(part["pacientas"].unique()))})
    return pd.DataFrame(rows)


def main():
    check_versions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_split()
    raw = pd.read_csv(INPUT_FILE).loc[data["id"]].reset_index(drop=True)

    classes = classes_and_patients(data)
    missing = missing_values(data)
    any_missing = data[FEATURES].isna().any(axis=1)
    missing_by_class = (any_missing.groupby(data[CLASS_COLUMN]).sum().reindex(CLASSES)
                        .rename_axis("klase").reset_index(name="duziu_su_trukstama"))
    composition = sample_composition(data)
    folds = fold_composition(data)
    assert folds.loc[folds["dalis"].str.startswith("CV"), "viso_duziu"].sum() == \
        int((data["imtis"] == "mokymo").sum())
    by_patient = beats_by_patient(data)
    combinations = patient_class_combinations(by_patient)
    assert by_patient["viso_duziu"].sum() == len(data)

    rr_errors = raw.loc[raw["RR_vid"] > RR_VID_ERROR_MS, ["irasas", CLASS_COLUMN, "RR_vid", "RR_sant_vid"]]

    train = data["imtis"] == "mokymo"
    t_type = raw.loc[train, "T_tipas"]
    known = t_type.notna()
    v_patient = cramers_v(t_type[known], data.loc[train, "pacientas"][known])
    v_class = cramers_v(t_type[known], data.loc[train, CLASS_COLUMN][known])

    full = pd.read_csv(INPUT_FILE)
    full_patients = set(patient_of(full["irasas"]))
    removed = full[CLASS_COLUMN].isin(DROPPED_CLASSES)
    lost_patients = sorted(full_patients - set(data["pacientas"]))

    train_a = data[train & (data[CLASS_COLUMN] == "A")]
    facts = pd.DataFrame([
        ("pasalinta L ir R klasiu duziu", int(removed.sum())),
        ("pacientai, kuriu neliko (turejo tik L/R)", ", ".join(lost_patients)),
        ("atmesta testo paciento pertekliniu duziu", int((data["imtis"] == "atmesta").sum())),
        ("dublikatai (irasas + R)", int(raw.duplicated(["irasas", "R"]).sum())),
        ("duziu su bent viena trukstama reiksme", int(any_missing.sum())),
        ("QTc trukstama, nes nerasta T bangos pabaiga", int((data["QTc"].isna() & raw["T_off"].isna()).sum())),
        ("RR_vid klaidu (> 5000 ms)", len(rr_errors)),
        ("PR trukstamu reiksmiu procentai", raw["PR"].isna().mean() * 100),
        ("P_amp trukstamu reiksmiu procentai", raw["P_amp"].isna().mean() * 100),
        ("T_tipas Kramerio V su pacientu (mokymo imtis)", v_patient),
        ("T_tipas Kramerio V su klase (mokymo imtis)", v_class),
        ("mokymo imties A duziu is 232 iraso", int((train_a["irasas"] == 232).sum())),
        ("mokymo imties A duziu", len(train_a)),
    ], columns=["faktas", "reiksme"])

    save(classes, "klases_pacientai.csv")
    save(missing, "trukstamos_reiksmes.csv")
    save(missing_by_class, "trukstamos_pagal_klases.csv")
    save(composition, "imciu_sudetis.csv")
    save(folds.round(1), "cv_daliu_sudetis.csv")
    save(by_patient, "pacientai_klases.csv")
    save(combinations, "pacientu_klasiu_deriniai.csv")
    save(rr_errors.round(3), "rr_vid_klaidos.csv")
    save(facts.round(3), "faktai.csv")

    print("Klasės ir pacientai:")
    print(classes.to_string(index=False))
    print("\nTrūkstamos reikšmės:")
    print(missing.round(2).to_string(index=False))
    print("\nDūžiai su bent viena trūkstama reikšme pagal klases:")
    print(missing_by_class.to_string(index=False))
    print("\nRR_vid klaidos:")
    print(rr_errors.round(3).to_string(index=False))
    print("\nImčių sudėtis:")
    print(composition.to_string(index=False))
    print("\nKlasės CV dalyse:")
    print(folds.drop(columns="pacientai").round(1).to_string(index=False))
    print("\nPacientai ir jų dūžiai pagal klases:")
    print(by_patient.to_string(index=False))
    print("\nPacientų klasių deriniai:")
    print(combinations.drop(columns="pacientai").to_string(index=False))
    print("\nFaktai:")
    print(facts.round(3).to_string(index=False))
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
