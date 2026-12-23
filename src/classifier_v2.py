import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

from config import PROJECT_DIR
from features import FEATURE_COLUMNS

V2_DIR = PROJECT_DIR / "data" / "v2"
MODEL_DIR = PROJECT_DIR / "models"
CLASSES = ["physical", "attack", "damage"]
N_FOLDS = 4
FRACTURE_FILE = "2023_03_09T23_45_25.csv"


def make_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def training_table(split="dev"):
    df = pd.read_csv(V2_DIR / f"features_{split}.csv")
    df = df[df["flagged"] & df["attack_visible"] & (df["attack_type"] != "fake_damage")]
    normal = df[df["condition"] == "normal"].drop_duplicates(["recording", "window_index"])
    df = pd.concat([normal, df[df["condition"] != "normal"]], ignore_index=True)

    old = pd.read_csv(PROJECT_DIR / "data" / "features" / "window_features.csv")
    post = old[(old["condition"] == "post_fracture") & old["flagged"]].assign(attack_type="none")
    df = pd.concat([df, post], ignore_index=True)
    df["y"] = df["condition"].map({"normal": 0, "post_fracture": 0, "attack": 1, "damage": 2})
    return df


def main():
    df = training_table("dev")
    X, y, g = df[FEATURE_COLUMNS].to_numpy(), df["y"].to_numpy(), df["recording"].to_numpy()

    print("=" * 70)
    print("CLASSIFIER v2: physical / attack / damage  (DEV recordings only)")
    print("=" * 70)
    print(df["y"].map(dict(enumerate(CLASSES))).value_counts().to_string())

    pred = np.zeros_like(y)
    proba = np.zeros((len(y), 3))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        m = make_model().fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])
        pred[te] = proba[te].argmax(axis=1)

    print("\nCross-validation by recording:")
    print(classification_report(y, pred, target_names=CLASSES, digits=3))
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())

    df["pred"] = [CLASSES[k] for k in pred]
    att = df[df["y"] == 1]
    print("\nAttack windows by type (share predicted as each class):")
    print(pd.crosstab(att["attack_type"], att["pred"], normalize="index").round(2).to_string())
    dmg = df[df["y"] == 2]
    print("\nDamage windows by kind:")
    print(pd.crosstab(dmg["damage_kind"], dmg["pred"], normalize="index").round(2).to_string())

    final = make_model().fit(X, y)
    joblib.dump({"model": final, "features": FEATURE_COLUMNS, "classes": CLASSES},
                MODEL_DIR / "classifier_v2.pkl")
    report = {"cv": classification_report(y, pred, target_names=CLASSES, output_dict=True),
              "confusion": cm.tolist()}
    (MODEL_DIR / "classifier_v2_dev_report.json").write_text(json.dumps(report, indent=2))
    print("\nSaved: models/classifier_v2.pkl")


if __name__ == "__main__":
    main()
