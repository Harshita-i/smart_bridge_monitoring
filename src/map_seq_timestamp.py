import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"C:\bridge_monitor")

SCALED_FILE = (
    BASE_DIR / "data" / "scaled" /
    "2023_03_09T23_45_25.csv"
)

SEQUENCE_FILE = (
    BASE_DIR / "data" / "sequences" /
    "2023_03_09T23_45_25_sequences.npz"
)

OUTPUT_FILE = (
    BASE_DIR / "models" /
    "fracture_sequence_timestamps.csv"
)

# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE = 200

FEATURES = [
    "ch_1", "ch_2", "ch_3", "ch_4",
    "ch_5", "ch_6", "ch_7", "ch_8",
    "ch_9", "ch_10", "ch_11",
    "ch_13", "ch_14", "ch_15", "ch_16",
    "ch_18", "ch_19", "ch_20", "ch_21",
    "ch_22", "ch_25", "ch_28", "ch_29", "ch_30"
]

SCALED_FEATURES = [f"{col}_scaled" for col in FEATURES]

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(SCALED_FILE)

df["ts"] = pd.to_datetime(df["ts"])

df = df.sort_values("ts", kind="stable").reset_index(drop=True)

saved_X = np.load(SEQUENCE_FILE)["X"]

values = df[SCALED_FEATURES].to_numpy(dtype=np.float32)

print("Recording rows:", len(df))
print("Saved sequences:", len(saved_X))

# ============================================================
# MAP SEQUENCES
# ============================================================

mapping = []

for sequence_index, saved_sequence in enumerate(saved_X):

    target_first_row = saved_sequence[0]

    # Find rows matching the first row of the saved sequence
    differences = np.max(
        np.abs(values - target_first_row),
        axis=1
    )

    candidates = np.where(differences <= 1e-6)[0]

    matched = False

    for start in candidates:

        end = start + WINDOW_SIZE

        if end > len(df):
            continue

        current_window = values[start:end]

        # Verify the complete sequence
        if np.allclose(
            current_window,
            saved_sequence,
            rtol=1e-5,
            atol=1e-6
        ):

            mapping.append({
                "sequence_index": sequence_index,
                "start_row": start,
                "end_row": end - 1,
                "segment_id": df.loc[start, "segment_id"],
                "start_time": df.loc[start, "ts"],
                "end_time": df.loc[end - 1, "ts"]
            })

            matched = True
            break

    if not matched:
        raise ValueError(
            f"Could not match sequence {sequence_index}"
        )

    if (sequence_index + 1) % 100 == 0:
        print(f"Matched {sequence_index + 1} sequences")

# ============================================================
# VERIFY AND SAVE
# ============================================================

mapping_df = pd.DataFrame(mapping)

if len(mapping_df) != len(saved_X):
    raise ValueError("Sequence count mismatch!")

mapping_df.to_csv(OUTPUT_FILE, index=False)

print("\nAll sequences matched successfully!")
print("Total mapped sequences:", len(mapping_df))

print("\nFirst 10 mappings:")
print(mapping_df.head(10).to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)