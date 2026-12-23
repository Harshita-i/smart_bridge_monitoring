import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = Path(os.environ.get("BRIDGE_RAW_DIR", PROJECT_DIR / "data" / "raw"))

TEST_RECORDINGS = [
    "2023_02_22T22_32_32.csv",
    "2023_02_25T16_36_07.csv",
    "2023_03_03T19_33_51.csv",
    "2023_03_08T06_25_19.csv",
]
