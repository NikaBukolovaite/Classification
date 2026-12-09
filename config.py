from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
# Duomenys iš LD1
INPUT_FILE = DATA_DIR / "tiriamoji_sutvarkyta.csv"
# Bendras padalijimo failas
SPLIT_FILE = DATA_DIR / "padalijimas.csv"
RESULTS_DIR = ROOT / "rezultatai"

CLASS_COLUMN = "klase"
CLASSES = ["N", "L", "R", "V", "A"]
META_COLUMNS = ["id", "irasas", "R", CLASS_COLUMN, "ritmas"]

# Modeliui naudojami požymiai
FEATURES = ["RR_sant_vid", "RR_pre", "RR_sant_post", "QRS", "QTc"]

EXPECTED_OBJECTS = 5000

# Klaidingas RR santykis užpildomas grandinėje
RR_VID_ERROR_MS = 5000
EXPECTED_RR_ERRORS = 2

# 201 ir 202 įrašai – tas pats pacientas
SAME_PATIENT = {"201": "201+202", "202": "201+202"}

TEST_SHARE = 0.2
N_FOLDS = 3          # L klasei neužtektų pacientų penkioms dalims
RANDOM_STATE = 42
PRIMARY_METRIC = "f1_macro"

# Tikėtini testo klasių skaičiai
EXPECTED_TEST_COUNTS = {"N": 220, "L": 174, "R": 212, "V": 217, "A": 174}

CLASS_COLORS = {"N": "#257de0", "L": "#f47230", "R": "#00b894",
                "V": "#f2a600", "A": "#ee7fac"}
