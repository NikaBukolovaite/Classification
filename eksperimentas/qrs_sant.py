"""Eksperimentas: santykinis QRS plotis.

QRS_sant = QRS / mediana(QRS paskutinių 20 to paties įrašo dūžių, įskaitant šį dūžį).

* Naudojamas visas įrašo dūžių failas duziai.csv iš 1 laboratorinio darbo
  (https://github.com/AnastasijaFed/duomenu-aibes-apdorojimas, duomenys/duziai.csv),
  nes tiriamojoje aibėje yra tik atrinkti dūžiai, o ne jų kaimynai.
* Mediana skaičiuojama kiekviename įraše atskirai, tik iš ankstesnių dūžių ir paties dūžio
  (be būsimų dūžių), klasių žymės nenaudojamos. Pacientas visas yra vienoje imtyje,
  todėl informacija tarp mokymo ir testavimo imčių nepereina.
* Jei bent vienas iš 20 dūžių neturi QRS (arba dūžis yra tarp pirmųjų 19 įrašo dūžių),
  reikšmė trūkstama; ją CV metu užpildo mokymo dalimi pritaikyta mediana.

Paleidimas:  python eksperimentas/qrs_sant.py <kelias iki duziai.csv>
Rezultatas:  data/qrs_sant.csv (id, irasas, R, QRS_sant)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from common import load_data
from config import DATA_DIR

WINDOW = 20
OUTPUT_FILE = DATA_DIR / "qrs_sant.csv"


def qrs_ratio(beats):
    beats = beats.sort_values(["irasas", "R"]).copy()
    median = (beats.groupby("irasas")["QRS"]
              .transform(lambda s: s.rolling(WINDOW, min_periods=WINDOW).median()))
    beats["QRS_sant"] = beats["QRS"] / median
    return beats


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    beats = pd.read_csv(sys.argv[1], usecols=["irasas", "R", "klase", "QRS"])
    assert not beats.duplicated(["irasas", "R"]).any(), "Pasikartojantys dūžiai"
    beats = qrs_ratio(beats)

    data = load_data()
    merged = data[["id", "irasas", "R", "klase", "QRS"]].merge(
        beats, on=["irasas", "R"], how="left", suffixes=("", "_visi"), validate="one_to_one")
    assert merged["klase_visi"].notna().all(), "Ne visi dūžiai rasti duziai.csv"
    assert (merged["klase"] == merged["klase_visi"]).all(), "Nesutampa klasės"
    assert np.allclose(merged["QRS"], merged["QRS_visi"], equal_nan=True), "Nesutampa QRS"

    merged[["id", "irasas", "R", "QRS_sant"]].to_csv(OUTPUT_FILE, index=False, lineterminator="\n")
    missing = merged["QRS_sant"].isna()
    print(f"Dūžių: {len(merged)}, QRS_sant trūksta: {missing.sum()} "
          f"({', '.join(f'{c} {n}' for c, n in merged[missing]['klase'].value_counts().items())})")
    print(merged.groupby("klase")["QRS_sant"].describe().round(3).to_string())
    print(f"Išsaugota: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
