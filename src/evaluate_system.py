import argparse
import json
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import quarantine as Q
from build_features import sequence_starts
from classifier_v2 import N_FOLDS, make_model, training_table
from config import PROJECT_DIR
from features import FEATURE_COLUMNS, FEATURES

V2_DIR = PROJECT_DIR / "data" / "v2"
SEQ_DIR = PROJECT_DIR / "data" / "sequences"
MODEL_DIR = PROJECT_DIR / "models"
SR = 200
FRACTURE_FILE = "2023_03_09T23_45_25.csv"
CRACK_S = 21309 / SR
ENGINEER = {Q.POSSIBLE_DAMAGE, Q.EXTREME_EVENT, Q.ENGINEER_REVIEW, Q.UNCONFIRMED, Q.CYBER_INCIDENT,
            Q.SUDDEN_JUMP}
DAMAGE_ALERT = {Q.POSSIBLE_DAMAGE, Q.EXTREME_EVENT}
BEFORE_S, AFTER_S = 1, 5
DAMAGE_REPLAY_S = (60, 120)
PRE_ATTACK_S, POST_ATTACK_S = 60, 10


def chans_in(label):
    return [FEATURES.index(c) for c in re.findall(r"ch_\d+", label)]


def classifiers(split):
    final = joblib.load(MODEL_DIR / "classifier_v2.pkl")["model"]
    if split == "test":
        return {}, final
    df = training_table("dev")
    X, y, g = df[FEATURE_COLUMNS].to_numpy(), df["y"].to_numpy(), df["recording"].to_numpy()
    out = {}
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        m = make_model().fit(X[tr], y[tr])
        for r in set(g[te]):
            out[r] = m
    return out, final


def replay(system, models, default, X, start_s, rec, history=None):
    system.set_classifier(models.get(rec, default))
    system.reset()
    if history is not None:
        for w in history:
            system.health.check(w)
    t0 = time.perf_counter()
    records = pd.DataFrame(list(system.run(X, start_s)))
    dt = time.perf_counter() - t0
    alerts = pd.DataFrame(system.alerts, columns=["time_s", "type", "sensors", "message"])
    return records, alerts, len(system.notifications), dt


def replay_end(log, attack):
    end = attack["end_row"] / SR + POST_ATTACK_S
    later = log.loc[log["start_row"] > attack["start_row"], "start_row"]
    return min(end, later.min() / SR - 1) if len(later) else end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    for kv in args.set:
        k, v = kv.split("=")
        setattr(Q, k, type(getattr(Q, k))(float(v)))
        print(f"setting {k} = {getattr(Q, k)}")

    models, default = classifiers(args.split)
    system = Q.MonitoringSystem("classifier_v2.pkl")
    windows = seconds = 0.0
    all_alerts = []

    rows, wrong, notif, att_hours = [], 0, 0, 0.0
    for rnd in sorted(V2_DIR.glob(f"attacks_{args.split}_s*")):
        log = pd.read_csv(rnd / "attack_log.csv")
        for f in sorted(rnd.glob("*_attacked.npz")):
            rec = f.name.replace("_attacked.npz", ".csv")
            a = np.load(f)
            st = a["window_start_row"]
            lg = log[log["filename"] == rec].sort_values("start_row")
            visible = set(a["attack_id"][(a["label"] == 2) & (a["max_abs_change"] > 1e-6)])
            prev_end = 0
            for _, atk in lg.iterrows():
                s, e = atk["start_row"] / SR, atk["end_row"] / SR
                lo = max(s - PRE_ATTACK_S, prev_end / SR + AFTER_S)
                prev_end = atk["end_row"]
                if atk["attack_id"] not in visible:
                    continue
                keep = (st / SR >= lo) & (st / SR <= replay_end(lg, atk))
                _, al, nn, dt = replay(system, models, default, a["X"][keep], st[keep] / SR, rec,
                                       history=a["X"][st / SR < lo])
                windows += keep.sum(); seconds += dt
                att_hours += keep.sum() / 3600; notif += nn
                all_alerts.append(al.assign(recording=rec, source=rnd.name, attack_id=atk["attack_id"]))
                ch = [FEATURES.index(c) for c in atk["channels"].split(";")]
                q = al[al["type"] == Q.QUARANTINE]
                wrong += int(sum(chans_in(l)[0] not in ch for l in q["sensors"]))
                hit = q[[chans_in(l)[0] in ch for l in q["sensors"]]]
                eng = al[al["type"].isin(ENGINEER)
                         & (al["time_s"] >= s - BEFORE_S)
                         & [bool(set(chans_in(l)) & set(ch)) for l in al["sensors"]]]
                cl = al[(al["type"] == Q.SPIKE_CLEANED)
                        & [chans_in(l)[0] in ch for l in al["sensors"]]]
                rows.append({"type": atk["attack_type"], "quarantined": len(hit) > 0,
                             "engineer": len(eng) > 0, "cleaned": len(cl) > 0,
                             "s_to_quarantine": hit["time_s"].min() + 1 - s if len(hit) else np.nan})
    attacks = pd.DataFrame(rows)
    attacks["handled"] = attacks["quarantined"] | attacks["engineer"] | attacks["cleaned"]

    mrows = []
    for rnd in sorted(V2_DIR.glob(f"attacks_{args.split}_mass_s*")):
        log = pd.read_csv(rnd / "attack_log.csv")
        for f in sorted(rnd.glob("*_attacked.npz")):
            rec = f.name.replace("_attacked.npz", ".csv")
            a = np.load(f)
            st = a["window_start_row"]
            prev_end = 0
            lg = log[log["filename"] == rec].sort_values("start_row")
            for _, atk in lg.iterrows():
                s, e = atk["start_row"] / SR, atk["end_row"] / SR
                lo = max(s - PRE_ATTACK_S, prev_end / SR + AFTER_S)
                prev_end = atk["end_row"]
                keep = (st / SR >= lo) & (st / SR <= replay_end(lg, atk))
                if not keep.any():
                    continue
                _, al, nn, dt = replay(system, models, default, a["X"][keep], st[keep] / SR, rec,
                                       history=a["X"][st / SR < lo])
                windows += keep.sum(); seconds += dt
                all_alerts.append(al.assign(recording=rec, source=rnd.name, attack_id=atk["attack_id"]))
                cyber = al[al["type"] == Q.CYBER_INCIDENT]
                cov = al[al["type"] == Q.COVERAGE]["message"]
                n_q = int((al["type"] == Q.QUARANTINE).sum())
                mrows.append({"method": json.loads(atk["params"])["method"] if "params" in atk else "",
                              "sensors": len(atk["channels"].split(";")),
                              "cyber_incident": len(cyber) > 0,
                              "s_to_cyber": cyber["time_s"].min() + 1 - s if len(cyber) else np.nan,
                              "quarantined": n_q,
                              "worst_coverage": "BLIND" if cov.str.contains(r"\[BLIND\]").any() else
                              "DEGRADED" if cov.str.contains(r"\[DEGRADED\]").any() else "OK",
                              "notifications": nn})
    mass = pd.DataFrame(mrows)

    dlog = pd.read_csv(V2_DIR / f"damage_{args.split}" / "damage_log.csv")
    drows = []
    for _, ev in dlog.iterrows():
        d = np.load(V2_DIR / f"damage_{args.split}" / f"{ev['variant']}.npz")
        st = d["window_start_row"]
        keep = (st >= ev["start_row"] - DAMAGE_REPLAY_S[0] * SR) & (st <= ev["start_row"] + DAMAGE_REPLAY_S[1] * SR)
        _, al, nn, dt = replay(system, models, default, d["X"][keep], st[keep] / SR, ev["recording"])
        windows += keep.sum(); seconds += dt
        all_alerts.append(al.assign(recording=ev["variant"], source="damage"))
        s, e = ev["start_row"] / SR, ev["end_row"] / SR
        near = al[(al["time_s"] >= s - BEFORE_S) & (al["time_s"] <= e + AFTER_S)]
        after = al[al["time_s"] >= s - BEFORE_S]
        info = json.loads(ev["info"])
        kind = info["kind"] if info["kind"] == "crack" else \
            ("textbook_sudden" if info["sudden"] else "textbook_gradual")
        drows.append({"kind": kind + (f"_{info['where']}" if kind == "crack" else ""),
                      "damage_alert": near["type"].isin(DAMAGE_ALERT).any(),
                      "engineer_alert": near["type"].isin(ENGINEER).any(),
                      "quarantine_after_damage": (after["type"] == Q.QUARANTINE).any(),
                      "s_to_first_alert": near[near["type"].isin(ENGINEER)]["time_s"].min() + 1 - s
                      if near["type"].isin(ENGINEER).any() else np.nan})
    damage = pd.DataFrame(drows)

    summary = pd.read_csv(SEQ_DIR / "sequence_summary.csv")
    clean_q = clean_n = 0; clean_h = 0.0
    for _, r in summary[summary["split"] == "test_post_fracture"].iterrows():
        X = np.load(SEQ_DIR / r["output_file"])["X"]
        _, al, nn, dt = replay(system, models, default, X, sequence_starts(r["filename"]) / SR, r["filename"])
        windows += len(X); seconds += dt
        clean_q += int((al["type"] == Q.QUARANTINE).sum()); clean_n += nn; clean_h += len(X) / 3600
        all_alerts.append(al.assign(recording=r["filename"], source="post_fracture"))
    X = np.load(SEQ_DIR / "2023_03_09T23_45_25_sequences.npz")["X"]
    rec_c, al_c, _, dt = replay(system, models, default, X, sequence_starts(FRACTURE_FILE) / SR, FRACTURE_FILE)
    windows += len(X); seconds += dt
    crack = rec_c[(rec_c["time_s"] >= CRACK_S - 2) & (rec_c["time_s"] <= CRACK_S + 12)]
    crack_q = bool(((al_c["type"] == Q.QUARANTINE) & al_c["sensors"].str.contains("ch_22")).any())

    pd.set_option("display.width", 200)
    print("=" * 72)
    print(f"SYSTEM EVALUATION ({args.split.upper()})")
    print("=" * 72)
    by = attacks.groupby("type").agg(n=("type", "size"), quarantined=("quarantined", "mean"),
                                     engineer=("engineer", "mean"), cleaned=("cleaned", "mean"),
                                     handled=("handled", "mean"),
                                     s_to_q=("s_to_quarantine", "median"))
    print("ATTACKS"); print(by.round(2).to_string())
    real = attacks[attacks["type"] != "fake_damage"]
    print(f"All (except fake_damage): {len(real)}  quarantined {real['quarantined'].mean():.1%}  "
          f"quarantined or engineer {real['handled'].mean():.1%}  median {real['s_to_quarantine'].median():.1f} s")
    print(f"Wrong quarantines (other sensors, during attack replays): {wrong} ({wrong / att_hours:.1f}/h)   "
          f"engineer notifications: {notif / att_hours:.1f}/h (attacked recordings)")

    if len(mass):
        print("\nMASS ATTACKS (6-20 sensors at once, attacker in the logger)")
        print(mass.groupby("method").agg(n=("method", "size"), sensors=("sensors", "mean"),
                                         cyber_incident=("cyber_incident", "mean"),
                                         s_to_cyber=("s_to_cyber", "median"),
                                         quarantined=("quarantined", "mean"),
                                         notifications=("notifications", "mean")).round(2).to_string())
        print("worst coverage reported:", mass["worst_coverage"].value_counts().to_dict())
        print(f"All: CYBER_INCIDENT {mass['cyber_incident'].mean():.1%}, "
              f"median {mass['s_to_cyber'].median():.1f} s")
    al_all = pd.concat(all_alerts, ignore_index=True)
    not_mass = ~al_all["source"].astype(str).str.contains("mass")
    print(f"False CYBER_INCIDENTs (normal attacks, damage, clean bridge): "
          f"{int(((al_all['type'] == Q.CYBER_INCIDENT) & not_mass).sum())}   "
          f"coverage alerts outside mass attacks: "
          f"{int(((al_all['type'] == Q.COVERAGE) & not_mass).sum())}")
    src = al_all["source"].astype(str)
    print(f"Spike cleanings where there was NO spike attack: damage replays "
          f"{int(((al_all['type'] == Q.SPIKE_CLEANED) & (src == 'damage')).sum())}, "
          f"clean bridge {int(((al_all['type'] == Q.SPIKE_CLEANED) & (src == 'post_fracture')).sum())}")

    print("\nDAMAGE (simulated)")
    print(damage.groupby("kind").agg(n=("kind", "size"), damage_alert=("damage_alert", "mean"),
                                     engineer_alert=("engineer_alert", "mean"),
                                     hidden_by_quarantine=("quarantine_after_damage", "mean"),
                                     s_to_alert=("s_to_first_alert", "median")).round(2).to_string())
    print(f"All: damage/engineer alert {damage['engineer_alert'].mean():.1%}, "
          f"a sensor quarantined after the damage {damage['quarantine_after_damage'].mean():.1%}")

    print(f"\nCLEAN real bridge (post-fracture, {clean_h:.2f} h): quarantines {clean_q} "
          f"({clean_q / clean_h:.1f}/h), notifications {clean_n / clean_h:.1f}/h")
    print("\nREAL CRACK (not independent: crack-based damage was copied from it)")
    print(crack[crack["status"] != Q.NORMAL][["time_s", "status", "top_sensor", "p_attack", "p_damage"]]
          .round(2).to_string(index=False))
    print(f"A5 quarantined: {crack_q}")
    print(f"\nSpeed: {1000 * seconds / windows:.1f} ms per 1 s window")

    out = {
        "split": args.split, "settings": args.set,
        "attacks_by_type": by.reset_index().to_dict(orient="records"),
        "attacks_quarantined": real["quarantined"].mean(), "attacks_handled": real["handled"].mean(),
        "median_s_to_quarantine": real["s_to_quarantine"].median(),
        "wrong_quarantines": wrong, "wrong_quarantines_per_h": wrong / att_hours,
        "notifications_per_h_attacked": notif / att_hours,
        "damage_by_kind": damage.groupby("kind").mean(numeric_only=True).reset_index().to_dict(orient="records"),
        "damage_alerted": damage["engineer_alert"].mean(),
        "damage_hidden": damage["quarantine_after_damage"].mean(),
        "clean_quarantines_per_h": clean_q / clean_h, "clean_notifications_per_h": clean_n / clean_h,
        "crack_statuses": crack[["time_s", "status"]].to_dict(orient="records"),
        "crack_a5_quarantined": crack_q,
        "ms_per_window": 1000 * seconds / windows,
    }
    (MODEL_DIR / f"system_eval_{args.split}.json").write_text(json.dumps(out, indent=2, default=float))
    pd.concat(all_alerts, ignore_index=True).to_csv(MODEL_DIR / f"system_alerts_{args.split}.csv", index=False)
    print(f"Saved: models/system_eval_{args.split}.json")


if __name__ == "__main__":
    main()
