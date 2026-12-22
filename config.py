from pathlib import Path
import random


# ---------------------------------------
# Project directories
# ---------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MITDB_DIR = DATA_DIR / "mitdb"

STYLE_FILE = PROJECT_ROOT / "report.mplstyle"

OUTPUT_ROOT = PROJECT_ROOT / "output"
DATASETS_DIR = OUTPUT_ROOT / "datasets"
AUDIT_DIR = OUTPUT_ROOT / "audit"
PARTITIONS_DIR = PROJECT_ROOT / "partitions"
FEATURES_DIR = OUTPUT_ROOT / "features"
RESULTS_ROOT = OUTPUT_ROOT / "experiments"
FIGURES_DIR = OUTPUT_ROOT / "figures"



# ---------------------------------------
# MIT-BIH Arrhythmia Database
# ---------------------------------------

FS = 360
WINDOW_DURATION = 10
WINDOW_SIZE = FS * WINDOW_DURATION

ANNOTATION_EXTENSION = "atr"

EXCLUDED_RECORDS = ["102", "104", "107", "217"]

# Records belonging to the same patient
SAME_PATIENT_RECORDS = [
    ("201", "202"),
]

# ---------------------------------------
# Beat annotation symbols
# ---------------------------------------

BEAT_SYMBOLS = frozenset({
    "N",  # Normal beat
    "L",  # Left bundle branch block beat
    "R",  # Right bundle branch block beat
    "B",  # Bundle branch block beat
    "A",  # Atrial premature beat
    "a",  # Aberrated atrial premature beat
    "J",  # Junctional premature beat
    "S",  # Supraventricular premature beat
    "V",  # Premature ventricular contraction
    "r",  # R-on-T premature ventricular contraction
    "F",  # Fusion of ventricular and normal beat
    "e",  # Atrial escape beat
    "j",  # Junctional escape beat
    "n",  # Supraventricular escape beat
    "E",  # Ventricular escape beat
    "/",  # Paced beat
    "f",  # Fusion of paced and normal beat
    "Q",  # Unclassifiable beat
    "?"   # Beat not classified during learning
})

NORMAL_SYMBOL = "N"
VENTRICULAR_SYMBOL = "V"

# ---------------------------------------
# Experiment seeds
# ---------------------------------------

MASTER_SEED = 42
N_REPETITIONS = 100

rng = random.Random(MASTER_SEED)

SEEDS = [
    rng.randint(0, 2**32 - 1)
    for _ in range(N_REPETITIONS)
]


# ---------------------------------------
# Inter-patient partition
# ---------------------------------------

# Adapted from de Chazal et al. (2004).
# Record 202 is reassigned from DS2 to DS1
# to keep recordings 201 and 202, belonging
# to the same patient, in the same partition.

DS1 = [
    "101", "106", "108", "109", "112", "114",
    "115", "116", "118", "119", "122", "124",
    "201", "202", "203", "205", "207", "208",
    "209", "215", "220", "223", "230",
]

DS2 = [
    "100", "103", "105", "111", "113", "117",
    "121", "123", "200", "210", "212", "213",
    "214", "219", "221", "222", "228", "231",
    "232", "233", "234",
]

