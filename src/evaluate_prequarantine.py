import numpy as np
import pandas as pd

import quarantine as Q
from evaluate_system import (AFTER_S, BEFORE_S, ENGINEER, MODEL_DIR, replay_end,
                             PRE_ATTACK_S, SR, V2_DIR, chans_in, classifiers)
from features import FEATURES

TYPES = ["bias", "drift", "long_bias", "noise_injection", "replay", "freeze", "delay",
         "noisy_replay"]
STRUCTURAL = list(range(20))
FALSE_TYPES = {Q.QUARANTINE, Q.UNCONFIRMED, Q.POSSIBLE_DAMAGE, Q.EXTREME_EVENT}


def near_sensors(system, c):
    out = [int(n) for n in system.neighbours[c] if n >= 0]
    out += [int(n) for n in system.cross[c] if n >= 0 and int(n) not in out]
    return out


def far_sensors(system, c, rng):
    zone = set(system._zone(c))
    return [int(x) for x in rng.permutation([s for s in STRUCTURAL if s not in zone])]


def run_one(system, model, X, st, hist, pre, clean):
    Q.CLEAN_ESTIMATE = clean
    system.set_classifier(model)
    system.reset()
    for w in hist:
        system.health.check(w)
    t0 = st[0]
    for c in pre:
        system.quarantine(c, t0, "pre-existing (experiment)", by="pre")
    system.alerts.clear(); system.proof_events.clear()
    system.notifications.clear(); system.incidents.clear()
    list(system.run(X, st))
    return pd.DataFrame(system.alerts, columns=["time_s", "type", "sensors", "message"])


def main():
    models, default = classifiers("dev")
    system = Q.MonitoringSystem("classifier_v2.pkl")
    rng = np.random.default_rng(7)
    rows = []
    for rnd in sorted(V2_DIR.glob("attacks_dev_s*")):
        log = pd.read_csv(rnd / "attack_log.csv")
        for f in sorted(rnd.glob("*_attacked.npz")):
            rec = f.name.replace("_attacked.npz", ".csv")
            a = np.load(f)
            st = a["window_start_row"] / SR
            visible = set(a["attack_id"][(a["label"] == 2) & (a["max_abs_change"] > 1e-6)])
            prev_end = 0
            lg = log[log["filename"] == rec].sort_values("start_row")
            for _, atk in lg.iterrows():
                s, e = atk["start_row"] / SR, atk["end_row"] / SR
                lo = max(s - PRE_ATTACK_S, prev_end / SR + AFTER_S)
                prev_end = atk["end_row"]
                chs = [FEATURES.index(c) for c in atk["channels"].split(";")]
                if (atk["attack_type"] not in TYPES or atk["attack_id"] not in visible
                        or len(chs) != 1 or chs[0] not in STRUCTURAL):
                    continue
                c = chs[0]
                keep = (st >= lo) & (st <= replay_end(lg, atk))
                X, sts, hist = a["X"][keep], st[keep], a["X"][st < lo]
                near, far = near_sensors(system, c), far_sensors(system, c, rng)
                configs = [("none", 0, True), ("near", 1, True), ("near", 1, False),
                           ("near", 3, True), ("near", 3, False), ("far", 1, True), ("far", 3, True)]
                for where, k, clean in configs:
                    pre = (near if where == "near" else far)[:k]
                    al = run_one(system, models.get(rec, default), X, sts, hist, pre, clean)
                    mine = [c in chans_in(l) for l in al["sensors"]]
                    att = al[mine & (al["time_s"] >= s - BEFORE_S)]
                    before = al[(al["time_s"] < s - BEFORE_S) & al["type"].isin(FALSE_TYPES)]
                    rows.append({
                        "type": atk["attack_type"], "where": where, "k": k,
                        "estimate": "clean" if clean else "old",
                        "handled": bool(att["type"].isin(ENGINEER | {Q.QUARANTINE}).any()),
                        "quarantined": bool((att["type"] == Q.QUARANTINE).any()),
                        "false_alerts": len(before), "pre_seconds": max(0.0, s - BEFORE_S - sts[0]),
                    })
                print(f"{rnd.name} {rec} attack {atk['attack_id']} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(MODEL_DIR / "prequarantine_dev.csv", index=False)
    g = df.groupby(["where", "k", "estimate"])
    out = pd.DataFrame({"attacks": g.size(), "handled": g["handled"].mean(),
                        "quarantined": g["quarantined"].mean(),
                        "false_per_h": g["false_alerts"].sum() / (g["pre_seconds"].sum() / 3600)})
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
