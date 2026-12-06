
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(r"C:\bridge_monitor")
MODEL_DIR = BASE_DIR / "models"

INPUT_FILE = MODEL_DIR / "sensor_contributions_fracture.csv"

OUTPUT_FILE = MODEL_DIR / "sensor_contributions_plot.png"

# --------------------------------------------------
# LOAD SENSOR CONTRIBUTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

# Sort sensors by contribution
df = df.sort_values(
    "percentage_contribution",
    ascending=True
)

# --------------------------------------------------
# CREATE BAR CHART
# --------------------------------------------------

plt.figure(figsize=(12, 8))

plt.barh(
    df["sensor"],
    df["percentage_contribution"]
)

plt.xlabel("Percentage Contribution (%)")
plt.ylabel("Sensor")
plt.title("Sensor-wise Reconstruction Error Contribution - Fracture Recording")

plt.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()

# --------------------------------------------------
# SAVE AND DISPLAY
# --------------------------------------------------

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPlot saved to:")
print(OUTPUT_FILE)
