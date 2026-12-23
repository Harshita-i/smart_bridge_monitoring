from config import PROJECT_DIR, RAW_DIR
import pandas as pd
import numpy as np
from pathlib import Path


RAW_DIR = Path(RAW_DIR)

OUTPUT_DIR = Path(PROJECT_DIR / "data" / "processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


STRAIN_COLS = [f"ch_{i}" for i in range(1, 17)]

ACCEL_COLS = [f"ch_{i}" for i in range(18, 23)]

OTHER_COLS = [
    "ch_25",
    "ch_28",
    "ch_29",
    "ch_30",
]

SENSOR_COLS = STRAIN_COLS + ACCEL_COLS + OTHER_COLS


EXCLUDED_FILES = {
    "dataset_summary.csv",
    "recording_analysis.csv",
    "recording_labels.csv",
    "all_sensor_analysis.csv",
    "fileid_analysis.csv",
}


csv_files = sorted(
    p for p in RAW_DIR.glob("*.csv")
    if p.name not in EXCLUDED_FILES
)

print(f"Found {len(csv_files)} raw recordings.")


for file_path in csv_files:

    print(f"\nProcessing: {file_path.name}")

    df = pd.read_csv(file_path)

    df["ts"] = pd.to_datetime(
        df["ts"],
        format="mixed"
    )

    df = df.sort_values("ts").reset_index(drop=True)


    metadata_cols = [
        "ts",
        "id",
        "fileid",
        "event"
    ]

    keep_cols = [
        col
        for col in metadata_cols + SENSOR_COLS
        if col in df.columns
    ]

    df = df[keep_cols].copy()


    for col in SENSOR_COLS:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )


    if "ch_12" in df.columns:

        invalid_ch12 = (
            df["ch_12"] == -1_000_000
        )

        df.loc[invalid_ch12, "ch_12"] = np.nan


    for col in ["ch_11", "ch_12", "ch_22"]:

        if col in df.columns:

            invalid_large = (
                df[col].abs() >= 1e14
            )

            df.loc[
                invalid_large,
                col
            ] = np.nan


    for col in ["ch_11", "ch_12", "ch_22"]:

        if col in df.columns:

            pass


    df["time_diff_seconds"] = (
        df["ts"]
        .diff()
        .dt.total_seconds()
    )

    df["timestamp_gap"] = (
        df["time_diff_seconds"] > 0.01
    )


    df["segment_id"] = (
        df["timestamp_gap"]
        .fillna(False)
        .astype(int)
        .cumsum()
    )


    output_file = OUTPUT_DIR / file_path.name

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Saved: {output_file}"
    )

    print(
        f"Rows: {len(df):,} | "
        f"Segments: {df['segment_id'].nunique()}"
    )


print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)

print(f"Processed files saved to:")
print(OUTPUT_DIR)