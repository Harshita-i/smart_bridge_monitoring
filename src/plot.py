
import os
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# 1. File paths and threshold
# -----------------------------------

RESULTS_FILE = "models/test_anomaly_results.csv"
TIMESTAMP_FILE = "models/fracture_sequence_timestamps.csv"
THRESHOLD_FILE = "models/anomaly_threshold.txt"

OUTPUT_DIR = "outputs/report_figures"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "figure_4_7_fracture_anomaly_timeline.png"
)

FRACTURE_FILENAME = "2023_03_09T23_45_25_sequences.npz"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------
# 2. Load actual model results
# -----------------------------------

results = pd.read_csv(RESULTS_FILE)
timestamps = pd.read_csv(TIMESTAMP_FILE)

with open(THRESHOLD_FILE, "r") as f:
    threshold = float(f.read().strip())

print("Results columns:", results.columns.tolist())
print("Timestamp columns:", timestamps.columns.tolist())

# -----------------------------------
# 3. Select fracture recording
# -----------------------------------

fracture = results[
    (results["split"] == "test_fracture") &
    (results["filename"] == FRACTURE_FILENAME)
].copy()

fracture = fracture.reset_index(drop=True)

if len(fracture) != len(timestamps):
    raise ValueError(
        f"Sequence count mismatch: "
        f"{len(fracture)} results vs "
        f"{len(timestamps)} timestamps."
    )

# Match sequence order with timestamp mapping
fracture["sequence_index"] = range(len(fracture))

# -----------------------------------
# 4. Merge timestamps and errors
# -----------------------------------

df = pd.merge(
    fracture,
    timestamps,
    on="sequence_index",
    how="inner",
    validate="one_to_one"
)

df["start_time"] = pd.to_datetime(df["start_time"])
df = df.sort_values("sequence_index")

print("\nTotal fracture sequences:", len(df))
print("Threshold:", threshold)
print("Maximum reconstruction error:",
      df["reconstruction_error"].max())

# -----------------------------------
# 5. Plot reconstruction error
# -----------------------------------

plt.figure(figsize=(13, 6))

plt.plot(
    df["start_time"],
    df["reconstruction_error"],
    linewidth=0.9,
    label="Reconstruction error"
)

plt.axhline(
    y=threshold,
    color="red",
    linestyle="--",
    linewidth=1.8,
    label=f"Anomaly threshold = {threshold:.6f}"
)

# Log scale makes both small errors and large spikes visible
plt.yscale("log")

plt.xlabel("Time")
plt.ylabel("Reconstruction Error (log scale)")
plt.title(
    "LSTM Autoencoder Reconstruction Error "
    "– Fracture Recording"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

# -----------------------------------
# 6. Save high-resolution figure
# -----------------------------------

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFigure saved successfully:")
print(OUTPUT_FILE)
