import numpy as np
import pandas as pd
import tensorflow as tf

from config import PROJECT_DIR
from attack_simulator import load_recording, window_starts
from features import (
    FEATURES, LEVEL_LAG_WINDOWS, MAX_REFERENCE_GAP_S, extract_features,
    load_baseline, reconstruct,
)


SEQUENCE_DIR = PROJECT_DIR / "data" / "sequences"
ATTACK_DIR = PROJECT_DIR / "data" / "attacks"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "data" / "features"
OUTPUT_FILE = OUTPUT_DIR / "window_features.csv"

ATTACK_NAMES = {0: "none", 1: "spike", 2: "bias", 3: "drift", 4: "replay",
                5: "noise_injection", 6: "freeze", 7: "delay"}


SAMPLE_RATE = 200


def reference_windows(X, starts):
    lag = LEVEL_LAG_WINDOWS * SAMPLE_RATE
    j = np.searchsorted(starts, starts - lag, side="right") - 1
    ok = (j >= 0) & (starts - starts[np.maximum(j, 0)] <= MAX_REFERENCE_GAP_S * SAMPLE_RATE)
    X_ref = np.full_like(X, np.nan)
    X_ref[ok] = X[j[ok]]
    return X_ref


def sequence_starts(filename):
    df, _, valid = load_recording(filename)
    return window_starts(df["segment_id"].to_numpy(), valid)


def window_table(X, starts, model, baseline, threshold, meta):
    R = reconstruct(model, X)
    feats, top, _ = extract_features(X, R, baseline, reference_windows(X, starts))
    ae_error = np.mean(np.square(X - R), axis=(1, 2))
    table = pd.DataFrame(meta)
    table["ae_error"] = ae_error
    table["flagged"] = ae_error > threshold
    table["top_channel"] = [FEATURES[i] for i in top]
    return pd.concat([table, feats], axis=1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(MODEL_DIR / "lstm_autoencoder_best.keras")
    threshold = float((MODEL_DIR / "anomaly_threshold.txt").read_text().strip())
    baseline = load_baseline(model)
    print(f"Threshold: {threshold:.8f}")

    summary = pd.read_csv(SEQUENCE_DIR / "sequence_summary.csv")
    tables = []

    for _, row in summary[summary["split"] == "validation"].iterrows():
        stem = row["filename"].replace(".csv", "")
        a = np.load(ATTACK_DIR / f"{stem}_attacked.npz")
        n = len(a["X"])
        print(f"{row['filename']}: {n} windows (attacked)")

        is_attack = a["label"] == 2
        visible = a["max_abs_change"] > 1e-6
        tables.append(window_table(a["X"], a["window_start_row"], model, baseline, threshold, {
            "recording": row["filename"],
            "source": "healthy_attacked",
            "window_index": np.arange(n),
            "window_start_ts": pd.to_datetime(a["window_start_ts"]),
            "condition": np.where(is_attack, "attack", "normal"),
            "attack_type": [ATTACK_NAMES[t] for t in a["attack_type_id"]],
            "attack_visible": ~is_attack | visible,
            "attacked_fraction": a["attacked_fraction"],
        }))

    for split, condition in [("test_fracture", "fracture"),
                             ("test_post_fracture", "post_fracture")]:
        for _, row in summary[summary["split"] == split].iterrows():
            X = np.load(SEQUENCE_DIR / row["output_file"])["X"]
            starts = sequence_starts(row["filename"])
            assert len(starts) == len(X), row["filename"]
            n = len(X)
            print(f"{row['filename']}: {n} windows ({condition})")
            tables.append(window_table(X, starts, model, baseline, threshold, {
                "recording": row["filename"],
                "source": condition,
                "window_index": np.arange(n),
                "window_start_ts": pd.NaT,
                "condition": condition,
                "attack_type": "none",
                "attack_visible": True,
                "attacked_fraction": 0.0,
            }))

    df = pd.concat(tables, ignore_index=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nWindows by condition (flagged by autoencoder):")
    print(df.groupby("condition")["flagged"].agg(["count", "sum", "mean"]).to_string())
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
