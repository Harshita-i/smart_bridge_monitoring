
import pandas as pd
import numpy as np
from pathlib import Path
import tensorflow as tf

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(r"C:\bridge_monitor")

SEQUENCE_DIR = BASE_DIR / "data" / "sequences"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "lstm_autoencoder_best.keras"
THRESHOLD_FILE = MODEL_DIR / "anomaly_threshold.txt"

FRACTURE_FILE = (
    SEQUENCE_DIR / "2023_03_09T23_45_25_sequences.npz"
)

OUTPUT_FILE = (
    MODEL_DIR / "sensor_contributions_fracture.csv"
)

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

BATCH_SIZE = 32

FEATURE_NAMES = [
    "ch_1", "ch_2", "ch_3", "ch_4",
    "ch_5", "ch_6", "ch_7", "ch_8",
    "ch_9", "ch_10", "ch_11",
    "ch_13", "ch_14", "ch_15", "ch_16",
    "ch_18", "ch_19", "ch_20", "ch_21",
    "ch_22", "ch_25", "ch_28", "ch_29", "ch_30"
]

# --------------------------------------------------
# LOAD MODEL AND THRESHOLD
# --------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(THRESHOLD_FILE, "r") as f:
    threshold = float(f.read().strip())

print("Model loaded.")
print("Threshold:", threshold)

# --------------------------------------------------
# LOAD FRACTURE SEQUENCES
# --------------------------------------------------

print("\nLoading fracture sequences...")

data = np.load(FRACTURE_FILE)

X = data["X"].astype(np.float32)

print("Sequence shape:", X.shape)

# --------------------------------------------------
# RECONSTRUCT SEQUENCES
# --------------------------------------------------

print("\nReconstructing sequences...")

reconstructed = model.predict(
    X,
    batch_size=BATCH_SIZE,
    verbose=1
)

# --------------------------------------------------
# CALCULATE ERROR FOR EACH SEQUENCE
# --------------------------------------------------

sequence_errors = np.mean(
    np.square(X - reconstructed),
    axis=(1, 2)
)

anomaly_indices = np.where(
    sequence_errors > threshold
)[0]

print("\nTotal sequences:", len(X))
print("Anomalous sequences:", len(anomaly_indices))

# --------------------------------------------------
# SENSOR-WISE RECONSTRUCTION ERROR
# --------------------------------------------------

sensor_errors = np.mean(
    np.square(X - reconstructed),
    axis=1
)

# Select only anomalous sequences
anomalous_sensor_errors = sensor_errors[
    anomaly_indices
]

# Average contribution of each sensor
mean_sensor_errors = np.mean(
    anomalous_sensor_errors,
    axis=0
)

# --------------------------------------------------
# CREATE RESULTS TABLE
# --------------------------------------------------

results = pd.DataFrame({
    "sensor": FEATURE_NAMES,
    "mean_reconstruction_error": mean_sensor_errors
})

results = results.sort_values(
    by="mean_reconstruction_error",
    ascending=False
)

results["percentage_contribution"] = (
    results["mean_reconstruction_error"]
    / results["mean_reconstruction_error"].sum()
) * 100

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nSENSOR CONTRIBUTIONS")
print("=" * 60)

print(results.to_string(index=False))

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nResults saved to:")
print(OUTPUT_FILE)
