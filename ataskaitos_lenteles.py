"""LaTeX lentelės ataskaitai (tik tabular aplinka, be table ir caption).

Skaičiai imami TIK iš jau esamų CSV failų, nieko neskaičiuojama iš naujo.
Paieškos ribos imamos iš knn/knn_common.py PARAM_GRID.
Rezultatai: rezultatai/lenteles/*.tex. Paleisti iš saugyklos šaknies: python ataskaitos_lenteles.py
"""
import re
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from common import scaler_name
from config import RESULTS_DIR
from knn.knn_common import BEYOND_K, PARAM_GRID

OUT = RESULTS_DIR / "lenteles"
MISSING = "--"


def read(path):
    """CSV su tekstu: skaičiai lieka tokie, kokie įrašyti (be float klaidų per tekstą)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def num(text, digits=3):
    """Skaičius iš CSV teksto: 3 skaitmenys po kablelio, dešimtainis kablelis."""
    text = str(text).strip()
    if text == "" or text.lower() == "nan":
        return MISSING
    value = Decimal(text).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return str(value).replace(".", ",").replace("-0,000", "0,000")


def whole(text):
    text = str(text).strip()
    return MISSING if text == "" else str(int(float(text)))


def tt(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def tex(text):
    return str(text).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def tabular(spec, header, rows, extra_rules=()):
    lines = [r"\begin{tabular}{" + spec + "}", r"\hline", " & ".join(header) + r" \\", r"\hline"]
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\")
        if i in extra_rules:
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(name, content, written):
    (OUT / name).write_text(content, encoding="utf-8", newline="\n")
    written.append(name)


def knn_search(written):
    cv = read(RESULTS_DIR / "knn" / "cv_palyginimas.csv")
    labels = ["numatytieji", "didžiausias CV vidurkis", "parinkti"]
    assert len(cv) == 3
    rows = []
    for label, (_, r) in zip(labels, cv.iterrows()):
        rows.append([label, r["normavimas"], whole(r["k"]), r["svoriai"], whole(r["p"]),
                     num(r["makro_F1_vid"]), num(r["makro_F1_SD"]), num(r["makro_F1_vid_minus_SD"])])
    header = ["Nustatymai", "Normavimas", "$k$", "Svoriai", "$p$",
              "Makro F1 vid.", "SD", "Vid. $-$ SD"]
    write("knn_paieska.tex", tabular("lllrrrrr", header, rows), written)

    scalers = [scaler_name(s) for s in PARAM_GRID["apdorojimas__skaitiniai__normavimas"]]
    ks = PARAM_GRID["knn__n_neighbors"]
    weights = PARAM_GRID["knn__weights"]
    ps = PARAM_GRID["knn__p"]
    total = len(scalers) * len(ks) * len(weights) * len(ps)
    rows = [
        ["Normavimas", ", ".join(scalers)],
        ["$k$", f"nuo {ks[0]} iki {ks[-1]}, tik nelyginiai ({len(ks)} reikšmės)"],
        ["Svoriai", ", ".join(tt(w) for w in weights)],
        ["$p$", ", ".join(str(p) for p in ps)],
        ["Derinių iš viso", f"{len(scalers)} $\\times$ {len(ks)} $\\times$ {len(weights)} "
                            f"$\\times$ {len(ps)} = {total}"],
        ["$k$ už tinklelio ribų", f"nuo {BEYOND_K[0]} iki {BEYOND_K[-1]}, žingsnis "
                                   f"{BEYOND_K[1] - BEYOND_K[0]}"],
    ]
    write("knn_ribos.tex", tabular("ll", ["Parametras", "Reikšmės"], rows, extra_rules=(3,)), written)
    return total


def knn_test(written):
    per_class = read(RESULTS_DIR / "knn" / "test_klases.csv")
    overall = read(RESULTS_DIR / "knn" / "test_rodikliai.csv").iloc[0]
    rows = [[r["klase"], num(r["preciziskumas"]), num(r["jautrumas"]), num(r["F1"]),
             whole(r["objektu_sk"])] for _, r in per_class.iterrows()]
    n_rows = len(rows)
    summary = [("Tikslumas", overall["bendras_tikslumas"]), ("Makro F1", overall["makro_F1"]),
               ("Subalansuotas tikslumas", overall["subalansuotas_tikslumas"])]
    for label, value in summary:
        rows.append([f"\\multicolumn{{4}}{{l}}{{{label}}}", num(value)])
    header = ["Klasė", "Preciziškumas", "Jautrumas", "F1", "Dūžių sk."]
    content = tabular("lrrrr", header, rows, extra_rules=(n_rows - 1,))
    # suvestinių eilutės: 4 stulpeliai sujungti, todėl reikšmė yra penktame stulpelyje
    write("knn_testas.tex", content, written)


def knn_confusion(written):
    cm = read(RESULTS_DIR / "knn" / "klaidu_matrica.csv")
    header = [r"Tikra $\backslash$ prognozė"] + list(cm.columns[1:])
    rows = [[r["tikra"]] + [whole(r[c]) for c in cm.columns[1:]] for _, r in cm.iterrows()]
    write("knn_klaidu_matrica.tex", tabular("l" + "r" * (len(cm.columns) - 1), header, rows), written)


def examples(written):
    ex = read(RESULTS_DIR / "klaidos" / "klaidu_pavyzdziai.csv")
    feats = ["RR_sant_vid", "RR_pre", "RR_sant_post", "QRS", "QTc"]
    header = ["ID", "Pacientas", "Ritmas", "Tikra", "RF", "kNN", "NB"] + [tt(f) for f in feats]
    rows = [[whole(r["id"]), r["pacientas"], r["ritmas"], r["tikra_klase"], r["prognoze_RF"],
             r["prognoze_kNN"], r["prognoze_NB"]] + [num(r[f]) for f in feats]
            for _, r in ex.iterrows()]
    write("klaidu_pavyzdziai.tex", tabular("rllllllrrrrr", header, rows), written)


def patient_209(written):
    t = read(RESULTS_DIR / "klaidos" / "pacientas_209.csv")
    feats = ["RR_sant_vid", "RR_pre", "RR_sant_post", "QRS", "QTc"]
    header = ["Palyginimas", "Grupė", "Dūžių sk."] + [tt(f) for f in feats]
    rows = [[r["palyginimas"], r["grupe"], whole(r["duziu_sk"])] + [num(r[f]) for f in feats]
            for _, r in t.iterrows()]
    write("pacientas_209.tex", tabular("llrrrrrr", header, rows, extra_rules=(2,)), written)


def rhythms(written):
    t = read(RESULTS_DIR / "klaidos" / "ritmai_klaidos.csv")
    t = t[t["imtis"] == "testavimo"]
    header = ["Klasė", "Ritmas", "Dūžių sk.", "Iš jų paciento 209", "RF klaidos", "kNN klaidos", "NB klaidos"]
    rows = [[r["tikra_klase"], r["ritmas"], whole(r["duziu_sk"]), whole(r["is_ju_paciento_209"]),
             whole(r["klaidos_RF"]), whole(r["klaidos_kNN"]), whole(r["klaidos_NB"])]
            for _, r in t.iterrows()]
    write("ritmai_klaidos.tex", tabular("llrrrrr", header, rows), written)


def feature_effect(written):
    t = read(RESULTS_DIR / "klaidos" / "pozymiu_efektas.csv")
    header = ["Požymis", "$H$", "$n$", r"$\varepsilon^2$", "Rangas"]
    rows = [[tt(r["pozymis"]), num(r["H"], 1), whole(r["n"]), num(r["epsilon2"]), whole(r["rangas"])]
            for _, r in t.iterrows()]
    write("pozymiu_efektas.tex", tabular("lrrrr", header, rows), written)


def check(names):
    ok = True
    for name in names:
        text = (OUT / name).read_text(encoding="utf-8")
        plain = re.sub(r"\\[{}]", "", text)
        problems = []
        if plain.count("{") != plain.count("}"):
            problems.append(f"skliaustai: {plain.count('{')} prieš {plain.count('}')}")
        if re.search(r"nan", text, re.IGNORECASE):
            problems.append("yra 'nan'")
        if ";" in text:
            problems.append("yra kabliataškis")
        if re.search(r"\d\.\d", text):
            problems.append("dešimtainis taškas")
        if text.count(r"\begin{tabular}") != 1 or text.count(r"\end{tabular}") != 1:
            problems.append("ne viena tabular aplinka")
        print(f"  {name}: {'tvarka' if not problems else 'KLAIDA ' + ', '.join(problems)}")
        ok &= not problems
    return ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    total = knn_search(written)
    knn_test(written)
    knn_confusion(written)
    examples(written)
    patient_209(written)
    rhythms(written)
    feature_effect(written)
    print(f"Paieškos derinių iš viso: {total}")
    print("Sukurti failai:")
    for name in written:
        print(f"  {OUT / name}")
    print("Patikra (skliaustai, nan, kabliataškiai, dešimtainis taškas):")
    if not check(written):
        raise SystemExit("Lentelių patikra nepavyko")


if __name__ == "__main__":
    main()
