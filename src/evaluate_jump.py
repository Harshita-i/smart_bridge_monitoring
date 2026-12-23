import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

WORKERS = max(1, min(5, (os.cpu_count() or 2) - 2))


def init(models, default):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    global S, M, D, Q, E
    import evaluate_system as E
    import quarantine as Q
    M, D = models, default
    S = Q.MonitoringSystem("classifier_v2.pkl")


def job(j):
    rows = []
    a = np.load(j["file"])
    X = a["X"]
    st = a["window_start_row"] / 200 if "window_start_row" in a.files else j["starts"]
    keep = (st >= j["lo"]) & (st <= j["hi"])
    hist = X[st < j["lo"]] if j["kind"] in ("attack", "mass") else None
    for on in j["settings"]:
        Q.JUMP_CHECK = on
        rec, al, nn, _ = E.replay(S, M, D, X[keep], st[keep], j["rec"], hist)
        s, ch = j["s"], set(j["ch"])
        sens = [set(E.chans_in(l)) for l in al["sensors"]]
        q = (al["type"] == Q.QUARANTINE).to_numpy(bool)
        first = np.array([E.chans_in(l)[0] in ch for l in al["sensors"]], bool)
        eng = al["type"].isin(E.ENGINEER).to_numpy(bool) & (al["time_s"] >= s - 1).to_numpy(bool)
        mine = np.array([bool(x & ch) for x in sens], bool)
        after = (al["time_s"] >= s - 1).to_numpy(bool)
        near = after & (al["time_s"] <= j["e"] + 5).to_numpy(bool)
        rows.append({
            "kind": j["kind"], "type": j["type"], "rec": j["rec"], "id": j["id"], "jump_check": on,
            "quarantined": bool((q & first).any()), "engineer": bool((eng & mine).any()),
            "cleaned": bool(((al["type"] == Q.SPIKE_CLEANED).to_numpy(bool) & first).any()),
            "wrong_q": int((q & ~first).sum()), "any_q": int(q.sum()), "q_after": bool((q & after).any()),
            "damage_alert": bool((al["type"].isin(E.DAMAGE_ALERT).to_numpy(bool) & near).any()),
            "engineer_near": bool((al["type"].isin(E.ENGINEER).to_numpy(bool) & near).any()),
            "cyber": bool((al["type"] == Q.CYBER_INCIDENT).any()),
            "jump_alerts": int((al["type"] == Q.SUDDEN_JUMP).sum()),
            "notifications": nn, "hours": keep.sum() / 3600,
            "q_sensors": "; ".join(al.loc[q, "sensors"])})
    return rows


def jobs():
    from build_features import sequence_starts
    from evaluate_system import (AFTER_S, CRACK_S, FRACTURE_FILE, PRE_ATTACK_S,
                                 SEQ_DIR, V2_DIR, replay_end)
    from features import FEATURES
    out = []
    for rnd in sorted(V2_DIR.glob("attacks_dev_*")):
        mass = "mass" in rnd.name
        log = pd.read_csv(rnd / "attack_log.csv")
        for f in sorted(rnd.glob("*_attacked.npz")):
            rec = f.name.replace("_attacked.npz", ".csv")
            a = np.load(f)
            vis = set(a["attack_id"][(a["label"] == 2) & (a["max_abs_change"] > 1e-6)])
            prev = 0
            lg = log[log["filename"] == rec].sort_values("start_row")
            for _, t in lg.iterrows():
                s, e = t["start_row"] / 200, t["end_row"] / 200
                lo = max(s - PRE_ATTACK_S, prev / 200 + AFTER_S)
                prev = t["end_row"]
                if t["attack_id"] not in vis:
                    continue
                out.append(dict(kind="mass" if mass else "attack", type=t["attack_type"], rec=rec,
                                id=f"{rnd.name}/{t['attack_id']}", file=str(f), lo=lo, hi=replay_end(lg, t),
                                s=s, e=e, ch=[FEATURES.index(c) for c in t["channels"].split(";")]))
    for _, ev in pd.read_csv(V2_DIR / "damage_dev" / "damage_log.csv").iterrows():
        i = json.loads(ev["info"])
        kind = "crack" if i["kind"] == "crack" else "textbook_sudden" if i["sudden"] else "textbook_gradual"
        s = ev["start_row"] / 200
        out.append(dict(kind="damage", type=kind, rec=ev["recording"], id=ev["variant"],
                        file=str(V2_DIR / "damage_dev" / f"{ev['variant']}.npz"), lo=s - 60, hi=s + 120,
                        s=s, e=ev["end_row"] / 200, ch=[]))
    summ = pd.read_csv(SEQ_DIR / "sequence_summary.csv")
    for _, r in summ[summ["split"] == "test_post_fracture"].iterrows():
        out.append(dict(kind="clean", type="post_fracture", rec=r["filename"], id=r["filename"],
                        file=str(SEQ_DIR / r["output_file"]), starts=sequence_starts(r["filename"]) / 200,
                        lo=0, hi=np.inf, s=0, e=np.inf, ch=[]))
    out.append(dict(kind="real_crack", type="crack", rec=FRACTURE_FILE, id=FRACTURE_FILE,
                    file=str(SEQ_DIR / "2023_03_09T23_45_25_sequences.npz"),
                    starts=sequence_starts(FRACTURE_FILE) / 200, lo=0, hi=np.inf,
                    s=CRACK_S, e=CRACK_S + 10, ch=[]))
    return out


def main():
    from evaluate_system import MODEL_DIR, classifiers
    models, default = classifiers("dev")
    on_only = "--on-only" in sys.argv
    old = pd.read_csv(MODEL_DIR / "jump_check_dev.csv") if on_only else None
    settings = (True,) if on_only else (False, True)
    todo = sorted((dict(j, settings=settings) for j in jobs()), key=lambda j: -min(j["hi"] - j["lo"], 1e6))
    print(f"{len(todo)} replays x {len(settings)} settings, {WORKERS} workers", flush=True)
    with mp.get_context("spawn").Pool(WORKERS, init, (models, default)) as pool:
        rows = [r for rs in pool.imap_unordered(job, todo) for r in rs]
    df = pd.DataFrame(rows)
    if on_only:
        df = pd.concat([old[~old["jump_check"]].drop(columns="handled"), df], ignore_index=True)
    df["handled"] = df["quarantined"] | df["engineer"] | df["cleaned"]
    df.to_csv(MODEL_DIR / "jump_check_dev.csv", index=False)
    pd.set_option("display.width", 220)
    at = df[df["kind"] == "attack"]
    print(at.pivot_table(index="type", columns="jump_check", values=["quarantined", "handled"]).round(2).to_string())
    for on, d in df.groupby("jump_check"):
        a = d[(d["kind"] == "attack")]; r = a[a["type"] != "fake_damage"]
        dm, cl, ms = d[d["kind"] == "damage"], d[d["kind"] == "clean"], d[d["kind"] == "mass"]
        print(f"\nJUMP CHECK {'ON' if on else 'OFF'}: attacks {len(r)} quarantined {r.quarantined.mean():.1%} "
              f"handled {r.handled.mean():.1%} | wrong quarantines {a.wrong_q.sum()} | "
              f"notifications {a.notifications.sum() / a.hours.sum():.1f}/h | fake_damage quarantined "
              f"{a[a.type == 'fake_damage'].quarantined.mean():.0%}")
        print(f"  damage {len(dm)}: engineer {dm.engineer_near.mean():.1%} damage alert {dm.damage_alert.mean():.1%} "
              f"quarantine after {dm.q_after.sum()} {dict(dm[dm.q_after].type.value_counts())}")
        print(f"  clean {cl.hours.sum():.2f} h: quarantines {cl.any_q.sum()} notifications {cl.notifications.sum()} "
              f"jump alerts {cl.jump_alerts.sum()} | mass cyber {ms.cyber.mean():.1%} | false cyber {d[d.kind != 'mass'].cyber.sum()}")
        c = d[d["kind"] == "real_crack"].iloc[0]
        print(f"  real crack: damage alert {c.damage_alert}, quarantines '{c.q_sensors}'")


if __name__ == "__main__":
    main()
