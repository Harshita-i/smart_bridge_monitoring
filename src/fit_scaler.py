from config import PROJECT_DIR
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler


PROCESSED_DIR = Path(PROJECT_DIR / "data" / "processed")
SPLIT_FILE = Path(PROJECT_DIR / "data" / "splits" / "recording_split.csv")

MODEL_DIR = Path(PROJECT_DIR / "models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_COLS = (
    [f"ch_{i}" for i in range(1, 12)] +
    [f"ch_{i}" for i in range(13, 17)] +
    [f"ch_{i}" for i in range(18, 23)] +
    ["ch_25", "ch_28", "ch_29", "ch_30"]
)

print(f"Number of model features: {len(FEATURE_COLS)}")
print(FEATURE_COLS)


splits = pd.read_csv(SPLIT_FILE)

train_files = splits[
    splits["split"] == "train"
]["filename"].tolist()

print(f"\nTraining recordings: {len(train_files)}")


training_parts = []

for filename in train_files:

    path = PROCESSED_DIR / filename

    df = pd.read_csv(path)

    df["ts"] = pd.to_datetime(
        df["ts"],
        format="mixed"
    )

    if "ch_11" in df.columns:

        df["ch_11"] = (
            df["ch_11"]
            .interpolate(
                method="linear",
                limit=2,
                limit_direction="both"
            )
        )

    part = df[FEATURE_COLS].copy()

    training_parts.append(part)


train_data = pd.concat(
    training_parts,
    ignore_index=True
)

print(f"\nTraining rows: {len(train_data):,}")


print("\nRemaining NaNs:")

nan_counts = train_data.isna().sum()

print(
    nan_counts[
        nan_counts > 0
    ]
)


rows_before = len(train_data)

train_data = train_data.dropna()

rows_after = len(train_data)

print(
    f"\nRows removed because of NaN: "
    f"{rows_before - rows_after:,}"
)

print(
    f"Rows used for scaler fitting: "
    f"{rows_after:,}"
)


scaler = MinMaxScaler()

scaler.fit(train_data)


scaler_path = MODEL_DIR / "normal_behavior_scaler.pkl"

joblib.dump(
    scaler,
    scaler_path
)

print("\n" + "=" * 70)
print("SCALER FIT COMPLETE")
print("=" * 70)

print(f"Features: {len(FEATURE_COLS)}")
print(f"Training rows used: {rows_after:,}")

print(f"\nScaler saved to:")
print(scaler_path)

print("\nIMPORTANT:")
print("Scaler was fitted ONLY on the 45 healthy training recordings.")

print("=" * 70)