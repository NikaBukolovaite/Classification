# Duomenų aprašas ataskaitai: klasės ir pacientai, trūkstamos reikšmės, klaidos, T_tipas, imčių sudėtis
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


def main():
    check_versions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_split()
    # Stulpeliai, kurių modelis nenaudoja, imami iš pradinio failo (id yra eilutės numeris)
    raw = pd.read_csv(INPUT_FILE).loc[data["id"]].reset_index(drop=True)

    classes = classes_and_patients(data)
    missing = missing_values(data)
    any_missing = data[FEATURES].isna().any(axis=1)
    missing_by_class = (any_missing.groupby(data[CLASS_COLUMN]).sum().reindex(CLASSES)
                        .rename_axis("klase").reset_index(name="duziu_su_trukstama"))
    composition = sample_composition(data)

    # Klaidingas vidutinis RR intervalas: dūžis paliekamas, RR_sant_vid tampa trūkstama reikšme
    rr_errors = raw.loc[raw["RR_vid"] > RR_VID_ERROR_MS, ["irasas", CLASS_COLUMN, "RR_vid", "RR_sant_vid"]]

    # T_tipas ryšys su pacientu ir su klase tik mokymo imtyje
    train = data["imtis"] == "mokymo"
    t_type = raw.loc[train, "T_tipas"]
    known = t_type.notna()
    v_patient = cramers_v(t_type[known], data.loc[train, "pacientas"][known])
    v_class = cramers_v(t_type[known], data.loc[train, CLASS_COLUMN][known])

    # Pašalintos L ir R klasės: kiek dūžių ir kurie pacientai dingo visiškai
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
    print("\nFaktai:")
    print(facts.round(3).to_string(index=False))
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
