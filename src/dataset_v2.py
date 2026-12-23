import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from attack_simulator import ATTACK_TYPES
from build_features import window_table
from config import PROJECT_DIR
from features import load_baseline

V2_DIR = PROJECT_DIR / "data" / "v2"
MODEL_DIR = PROJECT_DIR / "models"
TYPE_NAME = {v: k for k, v in ATTACK_TYPES.items()} | {0: "none"}


def attack_rounds(split):
    return sorted(V2_DIR.glob(f"attacks_{split}_s*"))


def build(split):
    model = tf.keras.models.load_model(MODEL_DIR / "lstm_autoencoder_best.keras")
    threshold = float((MODEL_DIR / "anomaly_threshold.txt").read_text().strip())
    baseline = load_baseline(model)

    tables = []
    for rnd in attack_rounds(split):
        for f in sorted(rnd.glob("*_attacked.npz")):
            a = np.load(f)
            rec = f.name.replace("_attacked.npz", ".csv")
            is_attack = a["label"] == 2
            tables.append(window_table(a["X"], a["window_start_row"], model, baseline, threshold, {
                "recording": rec,
                "source": rnd.name,
                "window_index": np.arange(len(a["X"])),
                "condition": np.where(is_attack, "attack", "normal"),
                "attack_type": [TYPE_NAME[t] for t in a["attack_type_id"]],
                "attack_id": a["attack_id"],
                "attack_visible": ~is_attack | (a["max_abs_change"] > 1e-6),
            }))
        print(f"{rnd.name}: done")

    dmg = pd.read_csv(V2_DIR / f"damage_{split}" / "damage_features.csv")
    dmg = dmg[dmg["condition"] == "sim_damage"].assign(
        source=f"damage_{split}", attack_type="none", attack_id=-1, attack_visible=True,
        condition="damage")
    df = pd.concat(tables + [dmg], ignore_index=True)
    out = V2_DIR / f"features_{split}.csv"
    df.to_csv(out, index=False)
    print(df.groupby("condition")["flagged"].agg(["count", "sum"]).to_string())
    print(f"Saved: {out}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "dev")
