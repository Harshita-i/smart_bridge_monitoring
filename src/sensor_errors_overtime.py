import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"C:\bridge_monitor")

SEQUENCE_FILE = (
    BASE_DIR / "data" / "sequences" /
    "2023_03_09T23_45_25_sequences.npz"
)

MAPPING_FILE = (
    BASE_DIR / "models" /
    "fracture_sequence_timestamps.csv"
)

MODEL_FILE = (
    BASE_DIR / "models" /
    "lstm_autoencoder_best.keras"
)

THRESHOLD_FILE = (
    BASE_DIR / "models" /
    "anomaly_threshold.txt"
)

OUTPUT_FILE = (
    BASE_DIR / "models" /
    "fracture_sensor_errors_over_time.csv"
)

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "ch_1", "ch_2", "ch_3", "ch_4",
    "ch_5", "ch_6", "ch_7", "ch_8",
    "ch_9", "ch_10", "ch_11",
    "ch_13", "ch_14", "ch_15", "ch_16",
    "ch_18", "ch_19", "ch_20", "ch_21",
    "ch_22", "ch_25", "ch_28", "ch_29", "ch_30"
]

# ============================================================
# LOAD DATA
# ============================================================

X = np.load(SEQUENCE_FILE)["X"]

mapping = pd.read_csv(MAPPING_FILE)
mapping["start_time"] = pd.to_datetime(mapping["start_time"])
mapping["end_time"] = pd.to_datetime(mapping["end_time"])

model = tf.keras.models.load_model(MODEL_FILE)

threshold = float(
    Path(THRESHOLD_FILE).read_text().strip()
)

print("Sequences:", X.shape)
print("Threshold:", threshold)

# ============================================================
# RECONSTRUCTION
# ============================================================

reconstructed = model.predict(
    X,
    batch_size=32,
    verbose=1
)

# Sensor-wise mean squared reconstruction error
sensor_errors = np.mean(
    np.square(X - reconstructed),
    axis=1
)

# Overall sequence reconstruction error
overall_errors = np.mean(
    np.square(X - reconstructed),
    axis=(1, 2)
)

# ============================================================
# CREATE RESULTS
# ============================================================

results = mapping.copy()

results["reconstruction_error"] = overall_errors

results["anomaly"] = (
    overall_errors > threshold
)

for i, feature in enumerate(FEATURES):
    results[f"{feature}_error"] = sensor_errors[:, i]

# ============================================================
# DISPLAY IMPORTANT RESULTS
# ============================================================

print("\nTOP ANOMALOUS WINDOWS")
print("=" * 60)

anomalies = results[
    results["anomaly"]
].copy()

anomalies = anomalies.sort_values(
    "reconstruction_error",
    ascending=False
)

print(
    anomalies[
        [
            "start_time",
            "reconstruction_error",
            "ch_22_error",
            "ch_28_error"
        ]
    ].head(20).to_string(index=False)
)

# ============================================================
# SAVE
# ============================================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSensor-wise errors saved to:")
print(OUTPUT_FILE)