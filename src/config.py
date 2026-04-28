from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "Data"
TRAIN_PATH = DATA_DIR / "Train.csv"
TEST_PATH = DATA_DIR / "Test.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# from pathlib import Path

# BASE_DIR = Path(__file__).resolve().parents[1]

# DATA_DIR = BASE_DIR / "data"
# TRAIN_PATH = DATA_DIR / "Train.csv"
# TEST_PATH = DATA_DIR / "Test.csv"

# MODEL_DIR = BASE_DIR / "models"
# MODEL_DIR.mkdir(exist_ok=True)