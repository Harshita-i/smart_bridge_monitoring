import json
import re
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold

from build_features import sequence_starts
from classifier import N_FOLDS, make_model
from config import PROJECT_DIR
from features import FEATURE_COLUMNS, FEATURES
from quarantine import MonitoringSystem, QUARANTINE, SUSPECTED_ATTACK

SEQUENCE_DIR = PROJECT_DIR / "data" / "sequences"
ATTACK_DIR = PROJECT_DIR / "data" / "attacks"
MODEL_DIR = PROJECT_DIR / "models"

SAMPLE_RATE = 200
WINDOW_S = 1.0
MATCH_AFTER_S = 5

FRACTURE_FILE = "2023_03_09T23_45_25.csv"
CRACK_S = (21309 / SAMPLE_RATE)

ENGINEER_TYPES = {"EXTREME_EVENT", "ENGINEER_REVIEW", "POSSIBLE_DAMAGE", "UNCONFIRMED_ATTACK"}


def fold_classifiers():
    df = pd.read_csv(PROJECT_DIR / "data" / "features" / "window_features.csv")
    df = df[df["attack_visible"] & df["flagged"]]
    y = (df["condition"] == "attack").astype(int).to_numpy()
    X = df[FEATURE_COLUMNS].to_numpy()
    groups = df["recording"].to_numpy()
    models = {}
    for train, test in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        model = make_model().fit(X[train], y[train])
        model.set_params(n_jobs=1)
        for rec in set(groups[test]):
            models[rec] = model
    return models


def replay(system, X, start_s, recording, pre_quarantine=()):
    system.set_classifier(FOLD_MODELS[recording])
    system.reset()
    for ch in pre_quarantine:
        system.quarantine(ch, 0.0, "pre-quarantined for continuity test")
    t0 = time.perf_counter()
    records = list(system.run(X, start_s))
    elapsed = time.perf_counter() - t0
    for r in records:
        r["recording"] = recording
    alerts = [{**a, "recording": recording} for a in system.alerts]
    return pd.DataFrame(records), pd.DataFrame(alerts), elapsed


def channel_index(sensor_label):
    return FEATURES.index(sensor_label.split("(")[1].rstrip(")"))


def main():
    global FOLD_MODELS
    FOLD_MODELS = fold_classifiers()
    system = MonitoringSystem("damage_attack_classifier.pkl")
    summary = pd.read_csv(SEQUENCE_DIR / "sequence_summary.csv")
    attack_log = pd.read_csv(ATTACK_DIR / "attack_log.csv")

    all_records, all_alerts = [], []
    total_windows, total_time = 0, 0.0

    print("=" * 70)
    print("QUARANTINE EVALUATION (Objective 4)")
    print("=" * 70)
    attack_rows = []

    for _, row in summary[summary["split"] == "validation"].iterrows():
        rec = row["filename"]
        a = np.load(ATTACK_DIR / f"{rec.replace('.csv', '')}_attacked.npz")
        start_s = a["window_start_row"] / SAMPLE_RATE
        records, alerts, elapsed = replay(system, a["X"], start_s, rec)
        all_records.append(records)
        all_alerts.append(alerts)
        total_windows += len(records)
        total_time += elapsed

        q = alerts[alerts["type"] == QUARANTINE] if len(alerts) else alerts
        eng = alerts[alerts["type"].isin(ENGINEER_TYPES)] if len(alerts) else alerts

        visible_ids = set(a["attack_id"][(a["label"] == 2) & (a["max_abs_change"] > 1e-6)])
        for _, atk in attack_log[attack_log["filename"] == rec].iterrows():
            if atk["attack_id"] not in visible_ids:
                continue
            chans = [FEATURES.index(c) for c in atk["channels"].split(";")]
            s, e = atk["start_row"] / SAMPLE_RATE, atk["end_row"] / SAMPLE_RATE
            in_time = lambda df: df[(df["time_s"] >= s - WINDOW_S) & (df["time_s"] <= e + MATCH_AFTER_S)]

            hit = in_time(q)
            hit = hit[hit["sensors"].map(lambda lab: channel_index(lab) in chans)] if len(hit) else hit
            eng_hit = in_time(eng)
            eng_hit = eng_hit[eng_hit["sensors"].map(
                lambda lab: any(FEATURES.index(c) in chans
                                for c in re.findall(r"ch_\d+", lab)))] if len(eng_hit) else eng_hit

            dec = records[(records["time_s"] >= s - WINDOW_S) & (records["time_s"] <= e + MATCH_AFTER_S)]
            dec = dec[dec["status"].isin([SUSPECTED_ATTACK, QUARANTINE])
                      & dec["top_sensor"].map(lambda lab: channel_index(lab) in chans)]
            attack_rows.append({
                "recording": rec,
                "attack_id": atk["attack_id"],
                "attack_type": atk["attack_type"],
                "channels": atk["channels"],
                "duration_s": atk["duration_s"],
                "suspected": len(dec) > 0,
                "quarantined": len(hit) > 0,
                "by_health_check": bool(len(hit) and hit["message"].str.contains("sensor health").any()),
                "seconds_to_quarantine": (hit["time_s"].min() + WINDOW_S - s) if len(hit) else np.nan,
                "engineer_alerted": len(eng_hit) > 0,
                "other_sensors_quarantined": (hit["message"].str.extract(r"with (\d+) sensors")[0]
                                              .astype(float).min() < len(FEATURES) - 1) if len(hit) else False,
            })

        print(f"{rec}: {len(records)} windows, {len(q)} quarantines, "
              f"{len(eng)} engineer alerts")

    attacks = pd.DataFrame(attack_rows)

    alerts_val = pd.concat(all_alerts, ignore_index=True)
    q_val = alerts_val[alerts_val["type"] == QUARANTINE]
    wrong, wrong_during_other_attack = 0, 0
    for _, qa in q_val.iterrows():
        ch = FEATURES[channel_index(qa["sensors"])]
        log = attack_log[attack_log["filename"] == qa["recording"]]
        active = log[(log["start_row"] / SAMPLE_RATE - WINDOW_S <= qa["time_s"])
                     & (log["end_row"] / SAMPLE_RATE + MATCH_AFTER_S >= qa["time_s"])]
        ok = active[active["channels"].str.split(";").map(lambda cs: ch in cs)]
        if len(ok) == 0:
            wrong += 1
            wrong_during_other_attack += len(active) > 0
    val_hours = sum(len(r) for r in all_records) * WINDOW_S / 3600

    real = {}
    for split in ["test_fracture", "test_post_fracture"]:
        for _, row in summary[summary["split"] == split].iterrows():
            rec = row["filename"]
            X = np.load(SEQUENCE_DIR / row["output_file"])["X"]
            start_s = sequence_starts(rec) / SAMPLE_RATE
            records, alerts, elapsed = replay(system, X, start_s, rec)
            all_records.append(records)
            all_alerts.append(alerts)
            total_windows += len(records)
            total_time += elapsed
            real[rec] = (X, start_s, records, alerts)
            nq = int((alerts["type"] == QUARANTINE).sum()) if len(alerts) else 0
            print(f"{rec}: {len(records)} windows, {nq} quarantines (all wrong: no attacks)")

    real_alerts = pd.concat([v[3] for v in real.values()], ignore_index=True)
    real_wrong_q = int((real_alerts["type"] == QUARANTINE).sum())
    real_hours = sum(len(v[2]) for v in real.values()) * WINDOW_S / 3600

    X_f, s_f, rec_f, al_f = real[FRACTURE_FILE]
    near = lambda df: df[(df["time_s"] >= CRACK_S - 2) & (df["time_s"] <= CRACK_S + 15)]
    crack_records = near(rec_f)
    crack_alerts = near(al_f)
    a5 = "A5 (ch_22)"
    a5_quarantined = bool(len(al_f) and ((al_f["type"] == QUARANTINE) & al_f["sensors"].str.contains(a5, regex=False)).any())

    continuity = []
    tests = {
        "none quarantined": [],
        "SG7 + A1 quarantined (far from crack)": ["ch_7", "ch_18"],
        "SG9 quarantined (on the cracked member)": ["ch_9"],
        "SG9 + SG10 quarantined (both gauges on the cracked member)": ["ch_9", "ch_10"],
    }
    for label, chans in tests.items():
        pre = [FEATURES.index(c) for c in chans]
        records, alerts, _ = replay(system, X_f, s_f, FRACTURE_FILE, pre)
        rest = records[(records["time_s"] < CRACK_S - 30) | (records["time_s"] > CRACK_S + 30)]
        ca = near(alerts) if len(alerts) else alerts
        continuity.append({
            "test": label,
            "crack_alerts": ", ".join(sorted(set(ca["type"]))) if len(ca) else "none",
            "first_alert_s_after_crack": round(ca["time_s"].min() + WINDOW_S - CRACK_S, 1) if len(ca) else None,
            "A5_quarantined": bool(len(alerts) and ((alerts["type"] == QUARANTINE)
                                                    & alerts["sensors"].str.contains(a5, regex=False)).any()),
            "flag_rate_away_from_crack": round(float((rest["status"] != "NORMAL").mean()), 3),
        })
    continuity = pd.DataFrame(continuity)

    pd.set_option("display.width", 200)
    print("\n" + "-" * 70)
    print("1. ATTACKS (healthy recordings, simulated attacks)")
    print("-" * 70)
    by_type = attacks.groupby("attack_type").agg(
        attacks=("attack_id", "count"),
        suspected=("suspected", "mean"),
        quarantined=("quarantined", "mean"),
        by_health_check=("by_health_check", "mean"),
        engineer_alerted=("engineer_alerted", "mean"),
        median_s_to_quarantine=("seconds_to_quarantine", "median"),
    )
    print(by_type.round(2).to_string())
    print(f"\nAll attacks          : {len(attacks)}")
    print(f"Called 'attack' at least once (right sensor): {attacks['suspected'].mean():.1%}")
    print(f"Quarantined          : {attacks['quarantined'].mean():.1%}")
    print(f"Quarantined or engineer alerted: "
          f"{(attacks['quarantined'] | attacks['engineer_alerted']).mean():.1%}")
    print(f"Median time to quarantine: {attacks['seconds_to_quarantine'].median():.1f} s")
    print(f"Attacks quarantined while another sensor was already quarantined: "
          f"{int(attacks['other_sensors_quarantined'].sum())}")

    print("\n" + "-" * 70)
    print("2. WRONG QUARANTINES")
    print("-" * 70)
    print(f"Healthy recordings  : {wrong} of {len(q_val)} quarantines were wrong "
          f"({wrong / val_hours:.1f} per hour over {val_hours:.2f} h)")
    print(f"   - blamed the wrong sensor during an attack on another one: {wrong_during_other_attack}")
    print(f"   - no attack going on at all (false alarm)                : {wrong - wrong_during_other_attack}")
    for label, al, hours in [("Healthy recordings (with attacks)", alerts_val, val_hours),
                             ("Fracture/post-fracture", real_alerts, real_hours)]:
        counts = al["type"].value_counts() if len(al) else pd.Series(dtype=int)
        print(f"Engineer alerts, {label}: " + ", ".join(
            f"{k} {counts.get(k, 0) / hours:.1f}/h" for k in sorted(ENGINEER_TYPES)))
    print(f"Fracture/post-fracture (no attacks): {real_wrong_q} quarantines "
          f"({real_wrong_q / real_hours:.1f} per hour over {real_hours:.2f} h)")
    if real_wrong_q:
        print(real_alerts[real_alerts["type"] == QUARANTINE][["recording", "time_s", "sensors"]].to_string(index=False))

    print("\n" + "-" * 70)
    print("3. REAL CRACK (23:47:11.5)")
    print("-" * 70)
    print(crack_records[crack_records["status"] != "NORMAL"][
        ["time_s", "status", "top_sensor", "p_attack"]].round(3).to_string(index=False))
    print("\nAlerts:")
    print(crack_alerts[["time_s", "type", "sensors"]].drop_duplicates(["type", "sensors"]).to_string(index=False))
    print(f"\nA5 quarantined at any time in the fracture recording: {a5_quarantined}")

    print("\n" + "-" * 70)
    print("4. CONTINUITY (crack recording with sensors already quarantined)")
    print("-" * 70)
    print(continuity.to_string(index=False))

    print(f"\nProcessing speed: {total_time / total_windows * 1000:.1f} ms per 1 s window "
          f"(batched replay, this computer)")

    pd.concat(all_alerts, ignore_index=True).to_csv(MODEL_DIR / "quarantine_alerts.csv", index=False)
    pd.concat(all_records, ignore_index=True).to_csv(MODEL_DIR / "quarantine_decisions.csv", index=False)
    metrics = {
        "attacks": len(attacks),
        "quarantined_rate": attacks["quarantined"].mean(),
        "quarantined_or_engineer_rate": (attacks["quarantined"] | attacks["engineer_alerted"]).mean(),
        "median_seconds_to_quarantine": attacks["seconds_to_quarantine"].median(),
        "by_attack_type": by_type.reset_index().to_dict(orient="records"),
        "suspected_rate": attacks["suspected"].mean(),
        "wrong_quarantines_healthy": wrong,
        "wrong_quarantines_during_other_attack": wrong_during_other_attack,
        "wrong_quarantines_per_hour_healthy": wrong / val_hours,
        "quarantines_fracture_post": real_wrong_q,
        "crack_alert_types": sorted(set(crack_alerts["type"])) if len(crack_alerts) else [],
        "a5_quarantined": a5_quarantined,
        "continuity": continuity.to_dict(orient="records"),
        "ms_per_window": total_time / total_windows * 1000,
    }
    (MODEL_DIR / "quarantine_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print("\nSaved: models/quarantine_alerts.csv, quarantine_decisions.csv, quarantine_metrics.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
