from config import PROJECT_DIR

import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(PROJECT_DIR)

SEQUENCE_DIR = BASE_DIR / "data" / "sequences"

FILE = SEQUENCE_DIR / "2023_03_09T23_45_25_sequences.npz"

data = np.load(FILE)

print("Available arrays in NPZ:")
print(data.files)

for key in data.files:
    arr = data[key]
    print(f"\n{key}")
    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)

print("\nSequence summary columns:")

summary = pd.read_csv(
    SEQUENCE_DIR / "sequence_summary.csv"
)

print(summary.columns.tolist())

print("\nFracture recording summary:")

print(
    summary[
        summary["output_file"] ==
        "2023_03_09T23_45_25_sequences.npz"
    ].to_string(index=False)
)
