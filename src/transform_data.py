from config import PROJECT_DIR
import pandas as pd
import joblib

from pathlib import Path


PROCESSED_DIR = Path(PROJECT_DIR / "data" / "processed")
SPLIT_FILE = Path(PROJECT_DIR / "data" / "splits" / "recording_split.csv")

SCALER_FILE = Path(
    PROJECT_DIR / "models" / "normal_behavior_scaler.pkl"
)

OUTPUT_DIR = Path(
    PROJECT_DIR / "data" / "scaled"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FEATURE_COLS = (
    [f"ch_{i}" for i in range(1, 12)] +
    [f"ch_{i}" for i in range(13, 17)] +
    [f"ch_{i}" for i in range(18, 23)] +
    ["ch_25", "ch_28", "ch_29", "ch_30"]
)

print(f"Number of features: {len(FEATURE_COLS)}")


scaler = joblib.load(SCALER_FILE)

print("Scaler loaded successfully.")


splits = pd.read_csv(SPLIT_FILE)

print(
    f"Total recordings: {len(splits)}"
)


for _, row in splits.iterrows():

    filename = row["filename"]
    split = row["split"]

    input_file = PROCESSED_DIR / filename
    output_file = OUTPUT_DIR / filename

    print(
        f"\nProcessing: {filename}"
    )

    df = pd.read_csv(input_file)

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

    missing_features = [
        col
        for col in FEATURE_COLS
        if col not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"{filename} is missing: "
            f"{missing_features}"
        )

    feature_data = df[FEATURE_COLS].copy()

    nan_counts = feature_data.isna().sum()

    if nan_counts.sum() > 0:

        print(
            "\nWARNING: NaN values remain:"
        )

        print(
            nan_counts[
                nan_counts > 0
            ]
        )

    valid_mask = (
        ~feature_data.isna().any(axis=1)
    )

    scaled_columns = [
        f"{col}_scaled"
        for col in FEATURE_COLS
    ]

    df[scaled_columns] = pd.NA

    if valid_mask.any():

        scaled_values = scaler.transform(
            feature_data.loc[
                valid_mask,
                FEATURE_COLS
            ]
        )

        df.loc[
            valid_mask,
            scaled_columns
        ] = scaled_values

    df["valid_for_model"] = valid_mask

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Saved: {output_file}"
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Valid rows: {valid_mask.sum():,}"
    )

    print(
        f"Invalid rows: {(~valid_mask).sum():,}"
    )


print("\n" + "=" * 70)
print("SCALING COMPLETE")
print("=" * 70)

print(
    f"Scaled recordings saved to:\n{OUTPUT_DIR}"
)

print("=" * 70)