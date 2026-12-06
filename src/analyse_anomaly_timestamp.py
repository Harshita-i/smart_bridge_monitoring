import pandas as pd
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"C:\bridge_monitor")

RESULTS_FILE = BASE_DIR / "models" / "test_anomaly_results.csv"

MAPPING_FILE = BASE_DIR / "models" / "fracture_sequence_timestamps.csv"

OUTPUT_FILE = BASE_DIR / "models" / "fracture_anomaly_timestamps.csv"

FILENAME = "2023_03_09T23_45_25_sequences.npz"

# ============================================================
# LOAD DATA
# ============================================================

results = pd.read_csv(RESULTS_FILE)
mapping = pd.read_csv(MAPPING_FILE)

print("Evaluation results:", results.shape)
print("Timestamp mapping:", mapping.shape)

# ============================================================
# FILTER FRACTURE RECORDING
# ============================================================

fracture = results[
    (results["split"] == "test_fracture") &
    (results["filename"] == FILENAME)
].copy()

fracture = fracture.reset_index(drop=True)

if len(fracture) != len(mapping):
    raise ValueError(
        f"Sequence count mismatch: "
        f"{len(fracture)} results vs {len(mapping)} timestamps"
    )

fracture["sequence_index"] = range(len(fracture))

# ============================================================
# MERGE TIMESTAMPS
# ============================================================

combined = fracture.merge(
    mapping,
    on="sequence_index",
    how="inner",
    validate="one_to_one"
)

combined["start_time"] = pd.to_datetime(combined["start_time"])
combined["end_time"] = pd.to_datetime(combined["end_time"])

# ============================================================
# EXTRACT ANOMALOUS WINDOWS
# ============================================================

anomalies = combined[
    combined["anomaly"] == True
].copy()

anomalies = anomalies.sort_values(
    "reconstruction_error",
    ascending=False
)

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nFRACTURE ANOMALY TIMESTAMP ANALYSIS")
print("=" * 70)

print("Total sequences:", len(combined))
print("Anomalous sequences:", len(anomalies))

print(
    "Anomaly percentage:",
    round(len(anomalies) / len(combined) * 100, 2),
    "%"
)

print("\nTop 20 anomalous windows:")

print(
    anomalies[
        [
            "sequence_index",
            "start_time",
            "end_time",
            "reconstruction_error",
            "threshold"
        ]
    ].head(20).to_string(index=False)
)

# ============================================================
# SAVE
# ============================================================

anomalies.to_csv(OUTPUT_FILE, index=False)

print("\nAnomaly timestamps saved to:")
print(OUTPUT_FILE)