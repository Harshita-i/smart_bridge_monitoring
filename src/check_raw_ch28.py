from config import PROJECT_DIR, RAW_DIR
import pandas as pd
from pathlib import Path

BASE_DIR = Path(PROJECT_DIR)

RAW_DIR = BASE_DIR / "data" / "processed"
SCALED_FILE = (
    BASE_DIR / "data" / "scaled" /
    "2023_03_09T23_45_25.csv"
)

FILENAME = "2023_03_09T23_45_25.csv"

raw_file = RAW_DIR / FILENAME

raw = pd.read_csv(raw_file)
scaled = pd.read_csv(SCALED_FILE)

raw["ts"] = pd.to_datetime(raw["ts"])
scaled["ts"] = pd.to_datetime(scaled["ts"])

print("RAW DATA")
print("=" * 60)

print(
    raw.loc[
        26000:26010,
        ["ts", "ch_28"]
    ].to_string(index=True)
)

print("\nSCALED DATA")
print("=" * 60)

print(
    scaled.loc[
        26000:26010,
        ["ts", "ch_28_scaled"]
    ].to_string(index=True)
)