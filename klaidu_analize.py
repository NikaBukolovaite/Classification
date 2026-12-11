"""Grupės klaidų analizė (tik analizė, jokio modelių perrinkimo ar permokymo).

Skaito rezultatai/<metodas>/test_prognozes.csv (rf, knn, nb) ir mokymo aibės požymius.
Rezultatai: rezultatai/klaidos/*.csv ir rezultatai/klaidos/grafikai/klaidos_pozymiai.png.
Paleisti iš saugyklos šaknies: python klaidu_analize.py

Taisyklių pagrindimas (kiekvienas pasirinkimas turi nurodytą priežastį):
1. Tipinės reikšmės (mediana, IQR) skaičiuojamos TIK iš mokymo aibės, kad testo
   duomenys neturėtų įtakos nei požymių pasirinkimui, nei atstumams.
2. Atstumui naudojamas atsparus z = (x - mediana) / IQR, nes požymiuose yra
   išskirčių (žr. LD1), o vidurkis ir SD jas per daug pabrėžtų.
3. Artimiausia klasė = mažiausia Euklido norma iš atsparių z per turimus požymius,
   visi požymiai vienodais svoriais. Tai tik pagalbinė žyma, ne modelis.
4. Pavyzdžių atranka: po vieną kiekvienam painiavos tipui; pirma daugiausia
   klaidingų metodų, tada didžiausia vidutinė neteisingos klasės tikimybė,
   tada mažiausias id. Taisyklė visiškai determinuota.
5. Pacientai 209 ir 203 aptariami todėl, kad turi daugiausia klaidų (skaičiai
   spausdinami paleidus skriptą).
6. Paveikslo požymiai: du didžiausio Kruskalo ir Voliso efekto dydžio
   (epsilon^2 = (H - k + 1) / (n - k), k = 3) požymiai, skaičiuojami tik mokymo
   aibėje (klasės N, A, V, trūkstamos reikšmės išmetamos kiekvienam požymiui).
"""
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

import evaluation  # nustato bendrą matplotlib stilių
from common import load_split
from config import CLASS_COLORS, CLASSES, FEATURES, INPUT_FILE, RESULTS_DIR
from evaluation import COMMA_TICKS, lt

import matplotlib.pyplot as plt

METHODS = {"RF": "rf", "kNN": "knn", "NB": "nb"}
OUT = RESULTS_DIR / "klaidos"
FIG = OUT / "grafikai"
CSV = dict(index=False, lineterminator="\n", encoding="utf-8-sig")
LABELS = {"RR_sant_vid": "RR santykis su vidurkiu, RR_sant_vid",
          "RR_pre": "RR prieš dūžį, RR_pre (ms)",
          "RR_sant_post": "RR po dūžio, santykis RR_sant_post",
          "QRS": "QRS plotis, QRS (ms)", "QTc": "QTc intervalas, QTc (ms)"}
UNITLESS = {"RR_sant_vid", "RR_sant_post"}
PAIRS = [("A", "N"), ("N", "V"), ("A", "V"), ("V", "A"), ("N", "A"), ("V", "N")]


def save(table, name):
    table.to_csv(OUT / name, **CSV)


def load_predictions():
    data = load_split()
    test = data[data["imtis"] == "testavimo"].set_index("id")
    train = data[data["imtis"] == "mokymo"]
    preds = {}
    for name, folder in METHODS.items():
        table = pd.read_csv(RESULTS_DIR / folder / "test_prognozes.csv",
                            dtype={"pacientas": str}).set_index("id")
        assert set(table.index) == set(test.index), f"{name}: testo id nesutampa"
        preds[name] = table.loc[test.index]
    return train, test, preds


def errors_by_patient(test, preds):
    rows = []
    for name, table in preds.items():
        wrong = table["klase"] != table["prognoze"]
        grouped = wrong.groupby([table["pacientas"], table["klase"]])
        for (patient, cls), errors in grouped.sum().items():
            beats = int(grouped.size()[(patient, cls)])
            rows.append({"metodas": name, "pacientas": patient, "tikra_klase": cls,
                         "duziu_sk": beats, "klaidu_sk": int(errors),
                         "klaidu_dalis": errors / beats})
    return pd.DataFrame(rows)


def agreement(test, preds):
    wrong = pd.DataFrame({m: t["klase"] != t["prognoze"] for m, t in preds.items()})
    n_wrong = wrong.sum(axis=1)
    counts = n_wrong.value_counts().reindex([0, 1, 2, 3], fill_value=0)
    rows = [{"grupe": f"klaidingi {k} metoduose", "tikra_klase": "", "prognozuota": "",
             "duziu_sk": int(v)} for k, v in counts.items()]
    all3 = n_wrong[n_wrong == 3].index
    pairs = {}
    for beat_id in all3:
        true = test.loc[beat_id, "klase"]
        votes = pd.Series([preds[m].loc[beat_id, "prognoze"] for m in preds]).value_counts()
        predicted = votes.index[0] if votes.iloc[0] >= 2 else "skirtingos"
        pairs[(true, predicted)] = pairs.get((true, predicted), 0) + 1
    for (true, predicted), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append({"grupe": "klaidingi visuose 3", "tikra_klase": true,
                     "prognozuota": predicted, "duziu_sk": n})
    return pd.DataFrame(rows), n_wrong, all3


def typical_values(train):
    rows = []
    for c in CLASSES:
        part = train[train["klase"] == c]
        for f in FEATURES:
            q1, med, q3 = part[f].quantile([0.25, 0.5, 0.75])
            rows.append({"klase": c, "pozymis": f, "mediana": med, "Q1": q1, "Q3": q3,
                         "IQR": q3 - q1, "eiluciu_sk": int(part[f].notna().sum())})
        print(f"  mokymo eilučių klasėje {c}: {len(part)}")
    return pd.DataFrame(rows)


def patient_profiles(train, test):
    groups = [
        ("209 A testas", test[(test["pacientas"] == "209") & (test["klase"] == "A")]),
        ("A mokymas", train[train["klase"] == "A"]),
        ("N mokymas", train[train["klase"] == "N"]),
        ("203 N testas", test[(test["pacientas"] == "203") & (test["klase"] == "N")]),
        ("N mokymas", train[train["klase"] == "N"]),
        ("V mokymas", train[train["klase"] == "V"]),
    ]
    rows = []
    for label, part in groups:
        row = {"grupe": label, "duziu_sk": len(part)}
        row.update({f: part[f].median() for f in FEATURES})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(0, "palyginimas", ["pacientas 209 (A)", "pacientas 209 (A)", "pacientas 209 (A)",
                                    "pacientas 203 (N)", "pacientas 203 (N)", "pacientas 203 (N)"])
    return table


def example_beats(test, preds, typical, n_wrong):
    med = typical.pivot(index="klase", columns="pozymis", values="mediana")
    iqr = typical.pivot(index="klase", columns="pozymis", values="IQR")
    cands = []
    for beat_id in n_wrong[n_wrong >= 1].index:
        true = test.loc[beat_id, "klase"]
        wrong_methods = [m for m in preds if preds[m].loc[beat_id, "prognoze"] != true]
        votes = pd.Series([preds[m].loc[beat_id, "prognoze"] for m in wrong_methods])
        top = votes.value_counts()
        tied = list(top[top == top.iloc[0]].index)
        mean_p = {c: np.mean([preds[m].loc[beat_id, f"P_{c}"] for m in preds]) for c in tied}
        predicted = max(tied, key=lambda c: (mean_p[c], -CLASSES.index(c)))
        cands.append({"id": beat_id, "tikra": true, "pred": predicted,
                      "n_wrong": int(n_wrong[beat_id]),
                      "mean_p": np.mean([preds[m].loc[beat_id, f"P_{predicted}"] for m in preds])})
    cands = pd.DataFrame(cands)
    chosen = []
    for true, pred in PAIRS:
        part = cands[(cands["tikra"] == true) & (cands["pred"] == pred)]
        if part.empty:
            continue
        best = part.sort_values(["n_wrong", "mean_p", "id"], ascending=[False, False, True]).iloc[0]
        chosen.append((int(best["id"]), f"{true}->{pred}"))
    rf = preds["RF"]
    rf_wrong = rf[rf["klase"] != "V"]
    rf_id = int(rf_wrong["P_V"].idxmax())
    chosen.append((rf_id, "didziausias RF P_V ne V klasei"))

    rows = []
    for beat_id, rule in chosen:
        true = test.loc[beat_id, "klase"]
        row = {"taisykle": rule, "id": beat_id, "irasas": test.loc[beat_id, "irasas"],
               "pacientas": test.loc[beat_id, "pacientas"], "tikra_klase": true}
        for m in preds:
            row[f"prognoze_{m}"] = preds[m].loc[beat_id, "prognoze"]
        for m in preds:
            row[f"P_tikra_{m}"] = preds[m].loc[beat_id, f"P_{true}"]
            row[f"P_prognozuota_{m}"] = preds[m].loc[beat_id, f"P_{preds[m].loc[beat_id, 'prognoze']}"]
        x = test.loc[beat_id, FEATURES].astype(float)
        for f in FEATURES:
            row[f] = x[f]
        for f in FEATURES:
            row[f"z_{f}"] = (x[f] - med.loc[true, f]) / iqr.loc[true, f]
        dist = {c: np.sqrt(np.nansum(((x - med.loc[c]) / iqr.loc[c]) ** 2)) for c in CLASSES}
        row["artimiausia_klase"] = min(dist, key=dist.get)
        rows.append(row)
    return pd.DataFrame(rows)


def add_rhythm_columns(examples):
    """Prideda ritmą ir RR_vid iš pradinių duomenų (pagal id = eilutės numerį)."""
    raw = pd.read_csv(INPUT_FILE)
    raw.insert(0, "id", range(len(raw)))
    extra = raw.set_index("id").loc[examples["id"], ["ritmas", "RR_vid"]].reset_index(drop=True)
    out = examples.copy()
    pos = out.columns.get_loc("tikra_klase") + 1
    out.insert(pos, "ritmas", extra["ritmas"].to_numpy())
    out.insert(pos + 1, "RR_vid", extra["RR_vid"].to_numpy())
    return out


def rhythm_errors(train, test, preds):
    """Testo dūžiai ir klaidos pagal klasę bei ritmą, o po jų mokymo dūžių skaičiai."""
    rows = []
    for cls in CLASSES:
        part = test[test["klase"] == cls]
        for rhythm in sorted(part["ritmas"].dropna().unique()):
            ids = part.index[part["ritmas"] == rhythm]
            row = {"imtis": "testavimo", "tikra_klase": cls, "ritmas": rhythm, "duziu_sk": len(ids),
                   "is_ju_paciento_209": int((test.loc[ids, "pacientas"] == "209").sum())}
            for m, table in preds.items():
                row[f"klaidos_{m}"] = int((table.loc[ids, "klase"] != table.loc[ids, "prognoze"]).sum())
            rows.append(row)
    for cls in CLASSES:
        part = train[train["klase"] == cls]
        for rhythm, n in part["ritmas"].value_counts().sort_index().items():
            rows.append({"imtis": "mokymo", "tikra_klase": cls, "ritmas": rhythm, "duziu_sk": int(n)})
    table = pd.DataFrame(rows)
    for col in table.columns[table.columns.str.startswith("klaidos_")].tolist() + ["is_ju_paciento_209"]:
        table[col] = table[col].astype("Int64")  # tušti langeliai mokymo bloke, be float
    return table


def pr_auc_table(test, preds):
    rows = []
    for m, table in preds.items():
        for c in CLASSES:
            positive = (table["klase"] == c).astype(int)
            precision, recall, _ = precision_recall_curve(positive, table[f"P_{c}"])
            rows.append({"metodas": m, "klase": c, "PR_AUC_trapecija": auc(recall, precision),
                         "vidutinis_preciziskumas": average_precision_score(positive, table[f"P_{c}"])})
    return pd.DataFrame(rows)


def feature_effects(train):
    """Kruskalo ir Voliso H bei epsilon^2 kiekvienam požymiui (tik mokymo aibė)."""
    k = len(CLASSES)
    rows = []
    for f in FEATURES:
        groups = [train.loc[train["klase"] == c, f].dropna() for c in CLASSES]
        h = kruskal(*groups).statistic
        n = sum(len(g) for g in groups)
        rows.append({"pozymis": f, "H": h, "n": n, "epsilon2": (h - k + 1) / (n - k)})
    table = pd.DataFrame(rows).sort_values("epsilon2", ascending=False).reset_index(drop=True)
    table["rangas"] = range(1, len(table) + 1)
    return table


def plot_features(test, typical, all3, fx, path):
    fx_x, fx_y = fx["pozymis"].iloc[0], fx["pozymis"].iloc[1]
    med = typical.pivot(index="klase", columns="pozymis", values="mediana")
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for c in CLASSES:
        part = test[test["klase"] == c]
        ax.scatter(part[fx_x], part[fx_y], s=14, alpha=0.55,
                   color=CLASS_COLORS[c], label=f"{c} (testas)", linewidths=0)
    bad = test.loc[all3]
    for c in CLASSES:
        part = bad[bad["klase"] == c]
        ax.scatter(part[fx_x], part[fx_y], s=34, marker="x", linewidths=1.1,
                   color=CLASS_COLORS[c], label=f"{c} klaidingi visuose 3" if len(part) else None)
    for c in CLASSES:
        ax.scatter(med.loc[c, fx_x], med.loc[c, fx_y], s=220, marker="o",
                   color=CLASS_COLORS[c], edgecolor=evaluation.TEXT, linewidths=1.8, zorder=5,
                   label=f"{c} mokymo mediana")
    ax.set(xlabel=LABELS[fx_x], ylabel=LABELS[fx_y])
    if fx_x in UNITLESS:
        ax.xaxis.set_major_formatter(COMMA_TICKS)
    if fx_y in UNITLESS:
        ax.yaxis.set_major_formatter(COMMA_TICKS)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    train, test, preds = load_predictions()
    print(f"Testo dūžių: {len(test)}, mokymo dūžių: {len(train)}")

    by_patient = errors_by_patient(test, preds)
    save(by_patient.round(4), "klaidos_pagal_pacientus.csv")

    table, n_wrong, all3 = agreement(test, preds)
    save(table, "klaidu_sutapimas.csv")

    print("Tipinės reikšmės (tik mokymo aibė):")
    typical = typical_values(train)
    save(typical.round(4), "klasiu_tipines_reiksmes.csv")

    save(patient_profiles(train, test).round(4), "pacientas_209.csv")

    examples = example_beats(test, preds, typical, n_wrong)
    save(add_rhythm_columns(examples).round(4), "klaidu_pavyzdziai.csv")

    rhythms = rhythm_errors(train, test, preds)
    save(rhythms, "ritmai_klaidos.csv")

    pr = pr_auc_table(test, preds)
    save(pr.round(4), "pr_auc_palyginimas.csv")

    fx = feature_effects(train)
    save(fx.round({"H": 1, "epsilon2": 4}), "pozymiu_efektas.csv")
    print("Požymių efektas (mokymas):\n" + fx.round(4).to_string(index=False))
    plot_features(test, typical, all3, fx, FIG / "klaidos_pozymiai.png")
    print("Paveikslo požymiai (x, y):", fx["pozymis"].iloc[0], fx["pozymis"].iloc[1])
    (FIG / "klaidos_rr.png").unlink(missing_ok=True)

    per_patient = by_patient.groupby(["metodas", "pacientas"])["klaidu_sk"].sum()
    print("kNN klaidos pagal pacientą:", per_patient["kNN"].sort_values(ascending=False).head(3).to_dict())
    print("Klaidų pagal pacientą (kiekvienas metodas), 209 ir 203:",
          {m: {p: int(per_patient[m][p]) for p in ("209", "203")} for m in METHODS})

    print("\nKlaidų skaičius:", {m: int((t["klase"] != t["prognoze"]).sum()) for m, t in preds.items()})
    print("Klaidingi visuose 3:", len(all3),
          "| iš jų paciento 209 klasės A:", int((test.loc[all3, "pacientas"].eq("209")
                                                  & test.loc[all3, "klase"].eq("A")).sum()))
    print("Skaidymas pagal klaidingų metodų skaičių:", n_wrong.value_counts().sort_index().to_dict(),
          "suma =", int(n_wrong.value_counts().sum()))
    print("Vidutinis preciziškumas RF V:", lt(pr.query("metodas == 'RF' and klase == 'V'")
                                              ["vidutinis_preciziskumas"].iloc[0], 4))


if __name__ == "__main__":
    main()
