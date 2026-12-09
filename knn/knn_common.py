import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import make_preprocessor, scaler_options
from config import RESULTS_DIR

OUTPUT_DIR = RESULTS_DIR / "knn"
FIGURES_DIR = OUTPUT_DIR / "grafikai"
CHOSEN_FILE = OUTPUT_DIR / "pasirinkti_parametrai.csv"

SCALER_PARAM = "apdorojimas__skaitiniai__normavimas"

# Paieškos ribos: 4 normavimai × 76 k reikšmės × 2 svoriai × 2 atstumai = 1216 derinių
PARAM_GRID = {
    SCALER_PARAM: scaler_options(),
    "knn__n_neighbors": list(range(1, 152, 2)),
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],
}

# Patikra už tinklelio ribų: ar didesni k neduoda didesnio CV vidurkio
BEYOND_K = list(range(201, 802, 100))

# Numatytieji KNeighborsClassifier nustatymai su LD1–LD3 normavimu (mediana ir IQR)
DEFAULT = {"normavimas": "atsparusis", "k": 5, "svoriai": "uniform", "p": 2}


def make_pipeline(scaler="atsparusis", k=5, weights="uniform", p=2):
    """Nauja, neišmokyta grandinė: apdorojimas ir kNN."""
    return Pipeline([
        ("apdorojimas", make_preprocessor(scaler)),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, p=p)),
    ])


def load_chosen():
    row = pd.read_csv(CHOSEN_FILE).iloc[0]
    return {"scaler": row["normavimas"], "k": int(row["k"]),
            "weights": row["svoriai"], "p": int(row["p"])}
