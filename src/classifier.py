import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, confusion_matrix,
)
from sklearn.model_selection import GroupKFold, cross_val_predict

from config import PROJECT_DIR
from features import FEATURE_COLUMNS


FEATURE_FILE = PROJECT_DIR / "data" / "features" / "window_features.csv"
MODEL_DIR = PROJECT_DIR / "models"
FIGURE_DIR = PROJECT_DIR / "outputs" / "report_figures"

MODEL_FILE = MODEL_DIR / "damage_attack_classifier.pkl"
METRICS_FILE = MODEL_DIR / "classifier_metrics.json"
PREDICTIONS_FILE = MODEL_DIR / "classifier_cv_predictions.csv"

CLASS_NAMES = ["physical", "attack"]
N_FOLDS = 5
RANDOM_STATE = 42

FRACTURE_FILE = "2023_03_09T23_45_25.csv"
FRACTURE_BURST = range(106, 114)


def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main():
    print("=" * 70)
    print("ATTACK vs PHYSICAL EVENT CLASSIFIER (Objective 3)")
    print("=" * 70)

    df = pd.read_csv(FEATURE_FILE)

    df = df[df["attack_visible"]].copy()

    flagged = df[df["flagged"]].copy()
    y = (flagged["condition"] == "attack").astype(int).to_numpy()
    X = flagged[FEATURE_COLUMNS].to_numpy()
    groups = flagged["recording"].to_numpy()

    print(f"\nFlagged windows : {len(flagged):,}")
    print(flagged["condition"].value_counts().to_string())
    print(f"Recordings      : {flagged['recording'].nunique()}")

    cv = GroupKFold(n_splits=N_FOLDS)
    proba = cross_val_predict(
        make_model(), X, y, groups=groups, cv=cv, method="predict_proba"
    )[:, 1]
    pred = (proba >= 0.5).astype(int)
    flagged["p_attack"] = proba
    flagged["pred"] = pred

    report = classification_report(
        y, pred, target_names=CLASS_NAMES, digits=3, output_dict=True
    )
    cm = confusion_matrix(y, pred)

    print("\n" + "-" * 70)
    print("Stage 2 - flagged windows, grouped by recording")
    print("-" * 70)
    print(classification_report(y, pred, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    attacks_all = df[df["condition"] == "attack"]
    per_type = []
    for t, g in attacks_all.groupby("attack_type"):
        f = flagged[(flagged["condition"] == "attack") & (flagged["attack_type"] == t)]
        per_type.append({
            "attack_type": t,
            "windows": len(g),
            "flagged_by_autoencoder": g["flagged"].mean(),
            "classified_attack_if_flagged": f["pred"].mean() if len(f) else np.nan,
            "end_to_end_detected": f["pred"].sum() / len(g),
        })
    per_type = pd.DataFrame(per_type)
    print("\nPer attack type:")
    print(per_type.round(3).to_string(index=False))

    phys = flagged[flagged["condition"] != "attack"]
    false_attack = phys.groupby("condition")["pred"].mean()
    print("\nGenuine windows wrongly called 'attack':")
    print(false_attack.round(3).to_string())

    burst = flagged[
        (flagged["recording"] == FRACTURE_FILE)
        & flagged["window_index"].isin(FRACTURE_BURST)
    ]
    print("\nReal fracture burst (23:47:12-19):")
    print(burst[["window_index", "ae_error", "top_channel", "p_attack"]]
          .round(4).to_string(index=False))
    burst_attack = int(burst["pred"].sum())
    print(f"-> {burst_attack}/{len(burst)} fracture windows called 'attack'")

    model = make_model().fit(X, y)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS,
                 "classes": CLASS_NAMES}, MODEL_FILE)

    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    print("\nFeature importance:")
    print(importance.sort_values(ascending=False).round(3).to_string())

    flagged[["recording", "condition", "attack_type", "window_index",
             "ae_error", "top_channel", "p_attack", "pred"]].to_csv(
        PREDICTIONS_FILE, index=False)

    metrics = {
        "evaluation": f"GroupKFold({N_FOLDS}) by recording, flagged windows only",
        "n_flagged_windows": int(len(flagged)),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "per_attack_type": per_type.to_dict(orient="records"),
        "false_attack_rate_by_condition": false_attack.to_dict(),
        "fracture_burst_called_attack": f"{burst_attack}/{len(burst)}",
        "feature_importance": importance.to_dict(),
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2, default=float))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Physical vs attack (flagged windows,\nrecording-level CV)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "classifier_confusion_matrix.png", dpi=150)

    print("\nSaved:")
    print(MODEL_FILE)
    print(METRICS_FILE)
    print(PREDICTIONS_FILE)
    print(FIGURE_DIR / "classifier_confusion_matrix.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
