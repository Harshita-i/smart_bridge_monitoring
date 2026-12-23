import numpy as np
import pandas as pd

from config import PROJECT_DIR
from features import (
    CHANNEL_GROUP, FEATURES, GROUPS, SENSOR_NAMES, SEQUENCE_DIR, SPLIT_SUMMARY,
    load_baseline,
)

NOISY_DIR = PROJECT_DIR / "data" / "attacks_noisy_replay"
THRESHOLD = -0.7
NEIGHBOURS_BUSY = 0.3
PERSIST = (3, 5)


def busyness(X, baseline):
    return np.log10(X.std(axis=1) / baseline["std_median"] + 1e-6)


def fit_relation(baseline, summary):
    files = summary[summary["split"] == "train"]["output_file"]
    A = np.concatenate([busyness(np.load(SEQUENCE_DIR / f)["X"], baseline) for f in files])
    env = list(GROUPS).index("environment")
    fit = {}
    for c in np.flatnonzero(CHANNEL_GROUP != env):
        nb = [int(x) for x in list(baseline["neighbours"][c]) + list(baseline["cross_neighbours"][c]) if x >= 0]
        slope, intercept = np.polyfit(np.median(A[:, nb], axis=1), A[:, c], 1)
        fit[c] = (nb, slope, intercept)
    return fit


def missing_event(X, baseline, fit):
    A = busyness(X, baseline)
    hit = np.zeros(A.shape, dtype=bool)
    resid = np.zeros(A.shape)
    for c, (nb, slope, intercept) in fit.items():
        m = np.median(A[:, nb], axis=1)
        resid[:, c] = A[:, c] - (slope * m + intercept)
        hit[:, c] = (resid[:, c] < THRESHOLD) & (m > NEIGHBOURS_BUSY)
    n, w = PERSIST
    persistent = np.zeros_like(hit)
    for c in range(hit.shape[1]):
        count = np.convolve(hit[:, c].astype(int), np.ones(w, int))[:len(hit)]
        persistent[:, c] = hit[:, c] & (count >= n)
    return hit, persistent, A


def main():
    baseline = load_baseline()
    summary = pd.read_csv(SPLIT_SUMMARY)
    fit = fit_relation(baseline, summary)
    log = pd.read_csv(NOISY_DIR / "attack_log.csv")
    names = [SENSOR_NAMES[c] for c in FEATURES]
    group = np.array([list(GROUPS)[g] for g in CHANNEL_GROUP])

    print("=" * 70)
    print("NOISY REPLAY: what can and cannot be detected")
    print("=" * 70)

    import evaluate_quarantine as E
    from quarantine import MonitoringSystem, QUARANTINE
    E.FOLD_MODELS = E.fold_classifiers()
    system = MonitoringSystem("damage_attack_classifier.pkl")
    rows, buckets, false_alarm, hours = [], [], {"strain": 0, "acceleration": 0}, 0.0
    exact_hits = 0
    for _, r in summary[summary["split"] == "validation"].iterrows():
        a = np.load(NOISY_DIR / f"{r['filename'].replace('.csv', '')}_attacked.npz")
        X, cm, ids = a["X"], a["channel_mask"], a["attack_id"]
        records, alerts, _ = E.replay(system, X, a["window_start_row"] / 200, r["filename"])
        q = alerts[alerts["type"] == QUARANTINE] if len(alerts) else alerts
        exact_hits += int(len(q) and q["message"].str.contains("repeated old data").sum())

        hit, persistent, A = missing_event(X, baseline, fit)
        A_clean = busyness(a["X_clean"], baseline)
        hours += len(X) / 3600
        for g in false_alarm:
            false_alarm[g] += int((persistent & ~cm)[:, group == g].sum())

        for _, atk in log[log["filename"] == r["filename"]].iterrows():
            chans = [FEATURES.index(c) for c in atk["channels"].split(";")]
            w = ids == atk["attack_id"]
            if not w.any():
                continue
            t0, t1 = atk["start_row"] / 200 - 1, atk["end_row"] / 200 + 5
            qa = q[(q["time_s"] >= t0) & (q["time_s"] <= t1)] if len(q) else q
            rows.append({
                "quarantined_by_system": bool(len(qa) and qa["sensors"].map(
                    lambda s: FEATURES.index(s.split("(")[1].rstrip(")")) in chans).any()),
                "missing_event_check": bool(persistent[w][:, chans].any()),
            })
            for c in chans:
                diff = A_clean[w, c] - A[w, c]
                buckets.append(pd.DataFrame({"diff": diff, "caught": hit[w, c]}))

    atk = pd.DataFrame(rows)
    print(f"\n1. Full system on {len(atk)} noisy replays")
    print(f"   quarantined (correct sensor): {atk['quarantined_by_system'].mean():.1%}")
    print(f"   exact-repeat check fired    : {exact_hits} times (noise defeats it, as intended)")

    print("\n2. Missing-shared-event check (not used in the system)")
    print(f"   replays caught              : {atk['missing_event_check'].mean():.1%}")
    for g, n in false_alarm.items():
        print(f"   false alarms, {g:12s}: {n / hours:.1f} per hour")

    b = pd.concat(buckets)
    b["replayed period vs present"] = pd.cut(
        b["diff"], [-9, -0.5, -0.2, 0.2, 0.5, 9],
        labels=["much busier", "busier", "about the same", "quieter", "much quieter"])
    print("\n3. Is a replay detectable at all? (per attacked window)")
    print(b.groupby("replayed period vs present", observed=True)
          .agg(windows=("caught", "size"), caught=("caught", "mean")).round(3).to_string())
    print("\n   Only replays clearly QUIETER than the present can be caught by this")
    print("   check (busier ones look like any lone-sensor anomaly). Copies of a")
    print("   quiet period into a quiet period cannot be told apart from reality.")
    print("=" * 70)


if __name__ == "__main__":
    main()
