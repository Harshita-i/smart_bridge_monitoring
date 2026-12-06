import pandas as pd
from pathlib import Path

BASE_DIR = Path(r"C:\bridge_monitor")
FILENAME = "2023_03_09T23_45_25.csv"

# Find the original recording
matches = list(BASE_DIR.rglob(FILENAME))

if not matches:
    print("Original CSV file not found!")
    exit()

FILE_PATH = matches[0]
print("Reading:", FILE_PATH)

df = pd.read_csv(FILE_PATH)

print("\nColumns:")
print(df.columns.tolist())

# Identify timestamp column
time_col = "ts" if "ts" in df.columns else "timestamp"

df[time_col] = pd.to_datetime(df[time_col])

# Select readings around the anomaly
start_time = pd.Timestamp("2023-03-09 23:47:10")
end_time = pd.Timestamp("2023-03-09 23:47:25")

event_data = df[
    (df[time_col] >= start_time) &
    (df[time_col] <= end_time)
].copy()

print("\nNumber of rows:", len(event_data))

print("\nCH_22 readings around the anomaly:")
print(
    event_data[[time_col, "ch_22"]]
    .to_string(index=False)
)

print("\nCH_22 statistics:")
print(event_data["ch_22"].describe())

print("\nExtreme readings:")
print(
    event_data[
        (event_data["ch_22"].abs() > 1000)
    ][[time_col, "ch_22"]].to_string(index=False)
)

# Display 15 readings with the largest absolute values
print("\nTOP 15 CH_22 READINGS BY ABSOLUTE VALUE:")

top_readings = event_data.copy()
top_readings["abs_value"] = top_readings["ch_22"].abs()

print(
    top_readings.nlargest(15, "abs_value")[
        [time_col, "ch_22"]
    ].to_string(index=False)
)

# Plot raw sensor readings
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 5))

plt.plot(
    event_data[time_col],
    event_data["ch_22"]
)

plt.xlabel("Timestamp")
plt.ylabel("Raw ch_22 reading")
plt.title("Raw ch_22 Sensor Readings (23:47:10–23:47:25)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig(BASE_DIR / "models" / "ch22_raw_event.png")
plt.show()
# Compare all sensor readings during the unusual event
sensor_columns = [
    col for col in event_data.columns
    if col.startswith("ch_")
]

event_start = pd.Timestamp("2023-03-09 23:47:11.500")
event_end = pd.Timestamp("2023-03-09 23:47:11.700")

short_event = event_data[
    (event_data[time_col] >= event_start) &
    (event_data[time_col] <= event_end)
]

print("\nALL SENSOR READINGS DURING THE EVENT:")
print(
    short_event[[time_col] + sensor_columns]
    .to_string(index=False)
)

# Compare sensor variation during the event
print("\nSENSOR-WISE STANDARD DEVIATION:")
print(
    short_event[sensor_columns]
    .std()
    .sort_values(ascending=False)
)

# Compare event period with the preceding 1-second period

baseline_start = pd.Timestamp("2023-03-09 23:47:10.500")
baseline_end = pd.Timestamp("2023-03-09 23:47:11.500")

event_start = pd.Timestamp("2023-03-09 23:47:11.500")
event_end = pd.Timestamp("2023-03-09 23:47:12.500")

baseline = df[
    (df[time_col] >= baseline_start) &
    (df[time_col] < baseline_end)
]

event = df[
    (df[time_col] >= event_start) &
    (df[time_col] < event_end)
]

# Use only the 24 features supplied to the LSTM
features = [
    "ch_1", "ch_2", "ch_3", "ch_4",
    "ch_5", "ch_6", "ch_7", "ch_8",
    "ch_9", "ch_10", "ch_11",
    "ch_13", "ch_14", "ch_15", "ch_16",
    "ch_18", "ch_19", "ch_20", "ch_21",
    "ch_22", "ch_25", "ch_28", "ch_29", "ch_30"
]

comparison = pd.DataFrame({
    "baseline_std": baseline[features].std(),
    "event_std": event[features].std()
})

comparison["std_change_ratio"] = (
    comparison["event_std"] /
    comparison["baseline_std"].replace(0, float("nan"))
)

comparison = comparison.sort_values(
    "std_change_ratio",
    ascending=False
)

print("\nBASELINE VS EVENT SENSOR VARIABILITY:")
print(comparison.to_string())

# Compare original and preprocessed ch_22 readings

PROCESSED_DIR = BASE_DIR / "data" / "processed"

processed_files = list(PROCESSED_DIR.rglob(FILENAME))

if not processed_files:
    print("\nProcessed recording not found:", PROCESSED_DIR)
else:
    processed_file = processed_files[0]
    print("\nProcessed file:", processed_file)

    processed = pd.read_csv(processed_file)

    processed[time_col] = pd.to_datetime(processed[time_col])

    comparison_start = pd.Timestamp("2023-03-09 23:47:11.500")
    comparison_end = pd.Timestamp("2023-03-09 23:47:20.000")

    raw_event = df[
        (df[time_col] >= comparison_start) &
        (df[time_col] <= comparison_end)
    ][[time_col, "ch_22"]].copy()

    processed_event = processed[
        (processed[time_col] >= comparison_start) &
        (processed[time_col] <= comparison_end)
    ][[time_col, "ch_22"]].copy()

    print("\nRAW DATA:")
    print("Rows:", len(raw_event))
    print(raw_event.head(10).to_string(index=False))

    print("\nPROCESSED DATA:")
    print("Rows:", len(processed_event))
    print(processed_event.head(10).to_string(index=False))

    print("\nPROCESSED DATA COLUMNS:")
    print(processed.columns.tolist())

    print("\nProcessed ch_22 statistics:")
    print(processed_event["ch_22"].describe())

    # Inspect invalid readings and sequence segmentation

print("\nROWS WITH MISSING ch_22:")

missing = processed[
    (processed[time_col] >= comparison_start) &
    (processed[time_col] <= comparison_end) &
    (processed["ch_22"].isna())
]

print(
    missing[
        [time_col, "ch_22", "time_diff_seconds",
         "timestamp_gap", "segment_id"]
    ].to_string(index=False)
)

print("\nSEGMENT INFORMATION AROUND THE EVENT:")

segment_data = processed[
    (processed[time_col] >= pd.Timestamp("2023-03-09 23:47:11.490")) &
    (processed[time_col] <= pd.Timestamp("2023-03-09 23:47:12.100"))
]

print(
    segment_data[
        [time_col, "ch_22", "time_diff_seconds",
         "timestamp_gap", "segment_id"]
    ].to_string(index=False)
)

print("\nSEGMENT COUNTS:")
print(segment_data["segment_id"].value_counts().sort_index())