from config import PROJECT_DIR

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(PROJECT_DIR)
MODEL_DIR = BASE_DIR / "models"

INPUT_FILE = MODEL_DIR / "sensor_contributions_fracture.csv"

OUTPUT_FILE = MODEL_DIR / "sensor_contributions_plot.png"

df = pd.read_csv(INPUT_FILE)

df = df.sort_values(
    "percentage_contribution",
    ascending=True
)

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

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPlot saved to:")
print(OUTPUT_FILE)
