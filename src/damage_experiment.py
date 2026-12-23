import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

from classifier import FRACTURE_BURST, FRACTURE_FILE, N_FOLDS, make_model
from config import PROJECT_DIR
from features import FEATURE_COLUMNS

FEATURES_DIR = PROJECT_DIR / "data" / "features"
CLASSES = ["physical", "attack", "damage"]


def load():
    w = pd.read_csv(FEATURES_DIR / "window_features.csv")
    w = w[w["flagged"] & w["attack_visible"]].copy()
    w["y"] = np.where(w["condition"] == "attack", 1, 0)
    d = pd.read_csv(FEATURES_DIR / "damage_features.csv")
    d = d[d["flagged"] & (d["condition"] == "sim_damage")].copy()
    d["y"] = 2
    return w, d


def main():
    w, d = load()
    fracture = w[w["recording"] == FRACTURE_FILE]
    train_pool = pd.concat([w[w["recording"] != FRACTURE_FILE], d], ignore_index=True)

    print("=" * 70)
    print("SIMULATED DAMAGE EXPERIMENT (Objective 3, Step 3)")
    print("=" * 70)
    print("Flagged windows used:")
    print(train_pool["y"].map(dict(enumerate(CLASSES))).value_counts().to_string())

    X = train_pool[FEATURE_COLUMNS].to_numpy()
    y = train_pool["y"].to_numpy()
    groups = train_pool["recording"].to_numpy()
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        pred[te] = make_model().fit(X[tr], y[tr]).predict(X[te])

    print("\nA. Cross-validation (by recording)")
    print(classification_report(y, pred, target_names=CLASSES, digits=3))
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())
    post = train_pool["condition"] == "post_fracture"
    print(f"Post-fracture (real bridge) windows called 'damage': {(pred[post] == 2).mean():.1%}")

    Xf = fracture[FEATURE_COLUMNS].to_numpy()
    three = make_model().fit(X, y)
    two_pool = train_pool[train_pool["y"] < 2]
    two = make_model().fit(two_pool[FEATURE_COLUMNS].to_numpy(), two_pool["y"].to_numpy())

    p3 = three.predict_proba(Xf)
    p2 = two.predict_proba(Xf)
    out = fracture[["window_index", "top_channel"]].copy()
    out["2class"] = np.where(p2[:, 1] >= 0.5, "attack", "physical")
    out["2class_p_attack"] = p2[:, 1].round(3)
    out["3class"] = [CLASSES[k] for k in p3.argmax(axis=1)]
    for k, c in enumerate(CLASSES):
        out[f"p_{c}"] = p3[:, k].round(3)

    burst = out[out["window_index"].isin(FRACTURE_BURST)]
    rest = out[~out["window_index"].isin(FRACTURE_BURST)]
    print("\nB. REAL CRACK (never seen; damage was only simulated on the leaf)")
    print(burst.to_string(index=False))
    print(f"\nCrack windows called damage   : {(burst['3class'] == 'damage').sum()}/{len(burst)}")
    print(f"Crack windows called attack   : 2-class {(burst['2class'] == 'attack').sum()}/{len(burst)}"
          f"  ->  3-class {(burst['3class'] == 'attack').sum()}/{len(burst)}")
    print(f"Other flagged windows in the fracture recording ({len(rest)}): "
          f"damage {(rest['3class'] == 'damage').mean():.1%}, "
          f"attack {(rest['3class'] == 'attack').mean():.1%}")

    imp = pd.Series(three.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nTop features (3-class):")
    print(imp.head(6).round(3).to_string())

    result = {
        "cv_report": classification_report(y, pred, target_names=CLASSES, output_dict=True),
        "cv_confusion": cm.tolist(),
        "post_fracture_called_damage": float((pred[post] == 2).mean()),
        "crack": burst.to_dict(orient="records"),
        "crack_called_damage": int((burst["3class"] == "damage").sum()),
        "crack_called_attack_2class": int((burst["2class"] == "attack").sum()),
        "crack_called_attack_3class": int((burst["3class"] == "attack").sum()),
    }
    (PROJECT_DIR / "models" / "damage_experiment.json").write_text(json.dumps(result, indent=2, default=str))
    print("\nSaved: models/damage_experiment.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
