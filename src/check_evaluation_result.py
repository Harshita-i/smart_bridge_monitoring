from config import PROJECT_DIR
import pandas as pd
from pathlib import Path

BASE_DIR = Path(PROJECT_DIR)

RESULTS_FILE = (
    BASE_DIR / "models" / "test_anomaly_results.csv"
)

df = pd.read_csv(RESULTS_FILE)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10).to_string(index=False))

print("\nUnique split values:")
print(df["split"].unique())

print("\nUnique filenames:")
print(df["filename"].unique())

print("\nRows per split:")
print(df["split"].value_counts())