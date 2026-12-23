from config import PROJECT_DIR
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(PROJECT_DIR)

INPUT_FILE = BASE_DIR / "models" / "fracture_sensor_errors_over_time.csv"

df = pd.read_csv(INPUT_FILE)
df["start_time"] = pd.to_datetime(df["start_time"])

threshold = df["reconstruction_error"].iloc[0] * 0

threshold = 0.0010956288

plt.figure(figsize=(14, 5))

plt.plot(
    df["start_time"],
    df["reconstruction_error"],
    label="Overall reconstruction error"
)

plt.axhline(
    y=threshold,
    linestyle="--",
    label="Anomaly threshold"
)

plt.xlabel("Timestamp")
plt.ylabel("Reconstruction error")
plt.title("Overall Reconstruction Error Over Time")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(BASE_DIR / "models" / "overall_error_over_time.png")
plt.show()


plt.figure(figsize=(14, 5))

plt.plot(
    df["start_time"],
    df["ch_22_error"],
    label="ch_22 reconstruction error"
)

plt.xlabel("Timestamp")
plt.ylabel("Sensor reconstruction error")
plt.title("ch_22 Reconstruction Error Over Time")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(BASE_DIR / "models" / "ch22_error_over_time.png")
plt.show()

print("Graphs saved successfully.")