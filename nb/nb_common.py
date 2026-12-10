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


EQUAL_PRIORS = [1 / len(CLASSES)] * len(CLASSES)
PRIORS = {"empirines": None, "vienodos": EQUAL_PRIORS}
VAR_SMOOTHING = [float(v) for v in np.logspace(-12, -2, 21)]   # 1e-12 … 1e-2, kas pusę eilės
CURVE_SMOOTHING = [float(v) for v in np.logspace(-12, 3, 31)]
SCALER = "standartinis"

PARAM_GRID = {
    "nb__priors": list(PRIORS.values()),
    "nb__var_smoothing": VAR_SMOOTHING,
}
DEFAULT = {"normavimas": "be normavimo", "priors": "empirines", "var_smoothing": 1e-9}


def make_pipeline(scaler=SCALER, priors="empirines", var_smoothing=1e-9):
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
