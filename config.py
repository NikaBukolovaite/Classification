from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INPUT_FILE = DATA_DIR / "tiriamoji_sutvarkyta.csv"
SPLIT_FILE = DATA_DIR / "padalijimas.csv"
RESULTS_DIR = ROOT / "rezultatai"
CLASS_COLUMN = "klase"
CLASSES = ["N", "A", "V"]
DROPPED_CLASSES = ["L", "R"]
META_COLUMNS = ["id", "irasas", "R", CLASS_COLUMN, "ritmas"]
FEATURES = ["RR_sant_vid", "RR_pre", "RR_sant_post", "QRS", "QTc"]
EXPECTED_OBJECTS = 3000          # po 1000 N, A, V
RR_VID_ERROR_MS = 5000
EXPECTED_RR_ERRORS = 1           # 207 įrašo V dūžis (kita klaida buvo L dūžis)
SAME_PATIENT = {"201": "201+202", "202": "201+202"}
TEST_SHARE = 0.2
N_FOLDS = 5
RANDOM_STATE = 42
PRIMARY_METRIC = "f1_macro"
EXPECTED_TEST_COUNTS = {"N": 200, "A": 200, "V": 200}
CLASS_COLORS = {"N": "#257de0", "A": "#ee7fac", "V": "#f2a600"}
