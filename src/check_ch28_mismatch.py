import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(r"C:\bridge_monitor")

SCALED_FILE = BASE_DIR / "data" / "scaled" / "2023_03_09T23_45_25.csv"
SEQUENCE_FILE = BASE_DIR / "data" / "sequences" / "2023_03_09T23_45_25_sequences.npz"

FEATURES = [
    "ch_1", "ch_2", "ch_3", "ch_4",
    "ch_5", "ch_6", "ch_7", "ch_8",
    "ch_9", "ch_10", "ch_11",
    "ch_13", "ch_14", "ch_15", "ch_16",
    "ch_18", "ch_19", "ch_20", "ch_21",
    "ch_22", "ch_25", "ch_28", "ch_29", "ch_30"
]

SCALED_FEATURES = [f"{col}_scaled" for col in FEATURES]

df = pd.read_csv(SCALED_FILE)
df["ts"] = pd.to_datetime(df["ts"])
df = df.sort_values("ts").reset_index(drop=True)

saved_X = np.load(SEQUENCE_FILE)["X"]

values = df[SCALED_FEATURES].to_numpy(dtype=np.float32)

sequence_index = 129
target = saved_X[sequence_index]

# Find every row matching the first row
differences = np.max(
    np.abs(values - target[0]),
    axis=1
)

candidates = np.where(differences <= 1e-6)[0]

print("Sequence:", sequence_index)
print("Candidate rows:", candidates)

for start in candidates:

    if start + 200 > len(df):
        continue

    current = values[start:start + 200]

    difference = np.abs(current - target)

    print("\nCandidate row:", start)
    print("Timestamp:", df.loc[start, "ts"])
    print("Maximum difference:", np.max(difference))
    print("Mean difference:", np.mean(difference))

    max_position = np.unravel_index(
        np.argmax(difference),
        difference.shape
    )

    print("Largest mismatch feature:", FEATURES[max_position[1]])
    print("Time position:", max_position[0])

    print("Segment ID:", df.loc[start, "segment_id"])