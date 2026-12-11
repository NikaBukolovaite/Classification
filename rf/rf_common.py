import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from common import make_preprocessor
from config import RANDOM_STATE, RESULTS_DIR

OUTPUT_DIR = RESULTS_DIR / "rf"
FIGURES_DIR = OUTPUT_DIR / "grafikai"
CHOSEN_FILE = OUTPUT_DIR / "pasirinkti_parametrai.csv"

# Medžiai skaido pagal slenksčius, todėl monotoninis normavimas jų nekeičia.
# Paieškoje nenormuojama, o rf_params.py tai patikrina su visais normavimais.
SCALER = "be normavimo"
SCALER_PARAM = "apdorojimas__skaitiniai__normavimas"

# Medžių skaičius paieškoje fiksuotas: daugiau medžių mažina dispersiją, bet nepersimoko.
# Jo įtaka tikrinama atskirai (MORE_TREES).
N_TREES = 300

# Paieškos ribos: 12 gylių × 7 lapo dydžiai × 5 požymių skaičiai × 2 klasių svoriai = 840 derinių
PARAM_GRID = {
    "rf__max_depth": [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, None],
    "rf__min_samples_leaf": [1, 2, 5, 10, 20, 50, 100],
    "rf__max_features": [1, 2, 3, 4, 5],   # 5 = visi požymiai (tik bagging)
    "rf__class_weight": [None, "balanced"],
}

# Patikra už tinklelio ribų: medžių skaičiaus įtaka parinktam deriniui
MORE_TREES = [25, 50, 100, 200, 300, 500, 1000]

# Numatytieji RandomForestClassifier nustatymai (max_features="sqrt" = 2 iš 5 požymių)
DEFAULT = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1,
           "max_features": "sqrt", "class_weight": None}

UNLIMITED = "neribotas"
NO_WEIGHTS = "nera"


def make_pipeline(scaler=SCALER, n_estimators=N_TREES, max_depth=None, min_samples_leaf=1,
                  max_features="sqrt", class_weight=None):
    """Nauja, neišmokyta grandinė: apdorojimas ir atsitiktinis miškas."""
    return Pipeline([
        ("apdorojimas", make_preprocessor(scaler)),
        ("rf", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features=max_features, class_weight=class_weight,
            random_state=RANDOM_STATE, n_jobs=1)),
    ])


def depth_label(value):
    return UNLIMITED if value is None else int(value)


def weights_label(value):
    return NO_WEIGHTS if value is None else value


def to_params(row):
    """Lentelės eilutė (CSV formatu) -> make_pipeline argumentai."""
    depth = row["max_depth"]
    weights = row["class_weight"]
    return {"n_estimators": int(row["n_estimators"]),
            "max_depth": None if str(depth) == UNLIMITED else int(depth),
            "min_samples_leaf": int(row["min_samples_leaf"]),
            "max_features": int(row["max_features"]),
            "class_weight": None if weights == NO_WEIGHTS else weights}


def load_chosen():
    row = pd.read_csv(CHOSEN_FILE, dtype=str).iloc[0]
    return {"scaler": row["normavimas"], **to_params(row)}
