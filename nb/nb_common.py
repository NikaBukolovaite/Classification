import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from common import make_preprocessor
from config import CLASSES, RESULTS_DIR

OUTPUT_DIR = RESULTS_DIR / "nb"
FIGURES_DIR = OUTPUT_DIR / "grafikai"
CHOSEN_FILE = OUTPUT_DIR / "pasirinkti_parametrai.csv"


# Apriorinės klasių tikimybės (skaidrė 49):
#   "empirines" – P(Ci) = |Ci,D| / |D| iš mokymo imties (GaussianNB numatytasis, priors=None)
#   "vienodos"  – P(C1) = … = P(Cm), kai apriorinės tikimybės laikomos nežinomomis
EQUAL_PRIORS = [1 / len(CLASSES)] * len(CLASSES)
PRIORS = {"empirines": None, "vienodos": EQUAL_PRIORS}

# var_smoothing: prie kiekvienos klasės ir požymio dispersijos pridedama
# var_smoothing × didžiausia požymio dispersija (skaitiniam stabilumui).
# Paieška ribojama mažomis reikšmėmis (≤ 1e-2), kad σ liktų klasės standartinis nuokrypis,
# kaip skaidrėje 51: P(xk|Ci) = g(xk, μ_Ci, σ_Ci). Esant var_smoothing ≥ 1 visų klasių ir
# požymių σ tampa beveik vienodi, ir klasifikatorius virsta „artimiausio klasės vidurkio“ metodu.
VAR_SMOOTHING = [float(v) for v in np.logspace(-12, -2, 21)]   # 1e-12 … 1e-2, kas pusę eilės

# Plačioji kreivė ataskaitai (eksperimentas už paieškos ribų): 1e-12 … 1e3
CURVE_SMOOTHING = [float(v) for v in np.logspace(-12, 3, 31)]

# Standartinis normavimas (vidurkis ir SD iš mokymo dalies). Pats Gauso NB nuo tiesinio normavimo
# nepriklauso (μ ir σ keičiasi kartu su duomenimis) – nb_params.py tai patikrina su visais
# normavimais. Tačiau var_smoothing skaičiuojamas nuo DIDŽIAUSIOS požymio dispersijos: be normavimo
# tai QTc (ms²), ir jau 1e-6 išpučia mažų RR santykių σ. Po standartizavimo visų požymių dispersija
# 1, todėl var_smoothing reikšmė visiems požymiams vienoda ir paieškos ribos turi aiškią prasmę.
SCALER = "standartinis"

# Paieškos ribos: 2 apriorinės tikimybės × 21 var_smoothing = 42 deriniai
PARAM_GRID = {
    "nb__priors": list(PRIORS.values()),
    "nb__var_smoothing": VAR_SMOOTHING,
}

# Numatytieji GaussianNB nustatymai (be normavimo, kaip sklearn GaussianNB)
DEFAULT = {"normavimas": "be normavimo", "priors": "empirines", "var_smoothing": 1e-9}


def make_pipeline(scaler=SCALER, priors="empirines", var_smoothing=1e-9):
    """Nauja, neišmokyta grandinė: apdorojimas (užpildymas, normavimas) ir Gauso NB."""
    return Pipeline([
        ("apdorojimas", make_preprocessor(scaler)),
        ("nb", GaussianNB(priors=PRIORS[priors], var_smoothing=var_smoothing)),
    ])


def priors_label(value):
    return "empirines" if value is None else "vienodos"


def load_chosen():
    row = pd.read_csv(CHOSEN_FILE).iloc[0]
    return {"scaler": row["normavimas"], "priors": row["priors"],
            "var_smoothing": float(row["var_smoothing"])}
