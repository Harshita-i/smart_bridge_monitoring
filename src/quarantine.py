from collections import deque

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from config import PROJECT_DIR
from sensor_health import SensorHealth
from features import (
    CHANNEL_GROUP, FEATURES, GROUPS, LEVEL_LAG_WINDOWS, MAX_REFERENCE_GAP_S,
    SENSOR_NAMES, extract_features, flat_fraction, load_baseline,
)


MODEL_DIR = PROJECT_DIR / "models"

ATTACK_PROBABILITY = 0.5
DAMAGE_PROBABILITY = 0.5
ACCUSE_WINDOW_S = 5
ACCUSE_COUNT = 3
ACCUSE_SLOW_WINDOW_S = 60
ACCUSE_SLOW_COUNT = 4
SPREAD_S = 600
INCIDENT_GAP_S = 60
PHYSICS_SHIFT = np.log10(3)
EXTREME_RANGES = 5
HOLD_S = np.inf
HOLD_REMINDER_S = 1800
QUARANTINE_REMINDER_S = 86400
CLEAN_ESTIMATE = False
SPIKE_K = 400
SPIKE_SAMPLE_K = 50
SPIKE_MAX_SAMPLES = 120
SPIKE_SHIFT_K = 3
SPIKE_REPEAT_COUNT = 3
SPIKE_REPEAT_S = 60
JUMP_CHECK = True
JUMP_ALERT = True
JUMP_HOLD = False
JUMP_LIMIT = 0.08
JUMP_CONFIRM_S = 2
SHIFT_K = 3
SHIFT_REMINDER_S = 1800
BACK_NORMAL_S = 60
REFINE_PASSES = 2
FROZEN_FRACTION = 0.5
QUIET_NEIGHBOURS = 0.5
UNCONFIRMED_REPEAT_S = 30
MASS_COUNT = 4
MASS_WINDOW_S = 30
WEAK_AREA = 0.5
BLIND_FRACTION = 0.5
BLIND_WEAK_AREAS = 3

AREAS = {
    "strain SG1-SG4": [0, 1, 2, 3],
    "strain SG5-SG8": [4, 5, 6, 7],
    "strain SG9-SG16": [8, 9, 10, 11, 12, 13, 14],
    "accelerometers A1-A3": [15, 16, 17],
    "accelerometers A4-A5": [18, 19],
}

NORMAL = "NORMAL"
WATCH = "ANOMALY_WATCH"
SUSPECTED_ATTACK = "SUSPECTED_ATTACK"
QUARANTINE = "QUARANTINE"
ENGINEER_REVIEW = "ENGINEER_REVIEW"
UNCONFIRMED = "UNCONFIRMED_ATTACK"
POSSIBLE_DAMAGE = "POSSIBLE_DAMAGE"
EXTREME_EVENT = "EXTREME_EVENT"
CYBER_INCIDENT = "CYBER_INCIDENT"
COVERAGE = "COVERAGE"
SUDDEN_JUMP = "SUDDEN_JUMP"
REMINDER = "REMINDER"
SPIKE_CLEANED = "SPIKE_CLEANED"
OK, DEGRADED, BLIND = "OK", "DEGRADED", "BLIND"


SEVERITY = {"RELEASED": 0, ENGINEER_REVIEW: 1, UNCONFIRMED: 1,
            POSSIBLE_DAMAGE: 2, EXTREME_EVENT: 2, QUARANTINE: 3,
            COVERAGE: 3, CYBER_INCIDENT: 4, REMINDER: 2,
            SUDDEN_JUMP: 2}
SG = list(range(15))
ACC = list(range(15, 20))


def name(ch):
    c = FEATURES[ch]
    return f"{SENSOR_NAMES[c]} ({c})"


class MonitoringSystem:

    def __init__(self, classifier_file="classifier_v2.pkl"):
        self.model = tf.keras.models.load_model(MODEL_DIR / "lstm_autoencoder_best.keras")
        self.threshold = float((MODEL_DIR / "anomaly_threshold.txt").read_text().strip())
        self.baseline = load_baseline(self.model)
        bundle = joblib.load(MODEL_DIR / classifier_file)
        self.feature_columns = bundle["features"]
        self.classes = list(bundle["classes"])
        self.set_classifier(bundle["model"])
        self.cross = self.baseline["cross_neighbours"]
        self.neighbours = self.baseline["neighbours"]
        self.can_freeze = (CHANNEL_GROUP != list(GROUPS).index("environment")) \
            & (self.baseline["flat_max"] < FROZEN_FRACTION / 2)
        self.structural = CHANNEL_GROUP != list(GROUPS).index("environment")
        self.health = SensorHealth(self.baseline)
        limits = MODEL_DIR / "clean_estimate_limits.npy"
        self.mismatch_limit = np.load(limits) if limits.exists() else None
        self.reset()

    def set_classifier(self, model):
        self.classifier = model
        self.classifier.set_params(n_jobs=1)
        cls = list(model.classes_)
        self.attack_col = cls.index(self.classes.index("attack"))
        self.damage_col = cls.index(self.classes.index("damage")) if "damage" in self.classes else None

    def reset(self):
        self.quarantined = np.zeros(len(FEATURES), dtype=bool)
        self.quarantine_info = {}
        self.hold_until = np.full(len(FEATURES), -np.inf)
        self.accusations = deque()
        self.last_unconfirmed = {}
        self.last_review = {}
        self.alerts = []
        self.incidents = []
        self.notifications = []
        self.proof_events = deque()
        self.cyber_until = -np.inf
        self.coverage = OK
        self.hold_reminder_at = np.inf
        self.hold_since = None
        self.q_reminder_at = np.inf
        self.spike_times = {}
        self.mean_hist = deque(maxlen=300)
        self.current_means = None
        self.recent = deque(maxlen=3)
        self.jump_pending = {}
        self.jumped = {}
        self.jump_ignore = {}
        self.health.reset()

    def coverage_state(self):
        healthy = ~self.quarantined
        weak = [a for a, chans in AREAS.items() if healthy[chans].mean() < WEAK_AREA]
        structural = np.flatnonzero(self.structural)
        lost = self.quarantined[structural].mean()
        if lost >= BLIND_FRACTION or len(weak) >= BLIND_WEAK_AREAS:
            level = BLIND
        elif weak:
            level = DEGRADED
        else:
            level = OK
        return level, weak, int(healthy[structural].sum()), len(structural)

    def _update_coverage(self, t):
        level, weak, n_ok, n_all = self.coverage_state()
        if level == self.coverage:
            return
        self.coverage = level
        q = list(np.flatnonzero(self.quarantined))
        if level == BLIND:
            msg = (f"BRIDGE NOT MONITORED: only {n_ok} of {n_all} structural sensors are "
                   f"healthy (weak areas: {', '.join(weak) or 'none'}). Estimates for the "
                   "missing sensors are guesses. No data = unknown, never safe: follow the "
                   "safety plan (manual inspection / restrict traffic).")
        elif level == DEGRADED:
            msg = (f"Monitoring DEGRADED in: {', '.join(weak)} (less than half of the sensors "
                   "there are healthy). Damage in this area may be missed: inspect it in person.")
        else:
            msg = f"Coverage restored: {n_ok} of {n_all} structural sensors healthy."
        self._alert(t, COVERAGE, q, f"[{level}] {msg}")

    def _proof_event(self, t, channel):
        self.proof_events.append((t, channel))
        while self.proof_events and self.proof_events[0][0] < t - MASS_WINDOW_S:
            self.proof_events.popleft()
        sensors = sorted({c for _, c in self.proof_events})
        if len(sensors) >= MASS_COUNT and t >= self.cyber_until:
            self.cyber_until = np.inf
            self._alert(t, CYBER_INCIDENT, sensors,
                        f"{len(sensors)} different sensors show proof of attack within "
                        f"{MASS_WINDOW_S} s. A single attacker upstream (data logger, network, "
                        "server) is more likely than many hacked sensors. DO NOT TRUST LIVE "
                        "DATA: check the logger and network. Automatic sensor-by-sensor "
                        "quarantine paused (provably bad data is still removed).")
            return True
        return False

    def clear_cyber(self, time_s=None):
        self.cyber_until = -np.inf
        self.proof_events.clear()

    def _zone(self, channel):
        zone = {channel}
        for _ in range(2):
            for c in list(zone):
                zone |= {int(n) for n in self.neighbours[c]}
                zone |= {int(n) for n in self.cross[c] if n >= 0}
        return sorted(zone)

    def clear_hold(self, channels, time_s=None):
        self.hold_until[list(channels)] = -np.inf

    def _hold(self, zone, t):
        self.hold_until[zone] = t + HOLD_S
        if not np.isfinite(self.hold_reminder_at):
            self.hold_reminder_at = t + HOLD_REMINDER_S
            self.hold_since = t

    def _reminders(self, t):
        held = np.flatnonzero(self.hold_until > t)
        if len(held) == 0:
            self.hold_reminder_at = np.inf
        elif t >= self.hold_reminder_at:
            self._alert(t, REMINDER, list(held),
                        f"REMINDER: damage area open since t={self.hold_since:.0f} s and not yet "
                        "checked by an engineer. Sensors there stay protected from automatic "
                        "quarantine until the engineer clears the hold.")
            self.hold_reminder_at = t + HOLD_REMINDER_S
        q = np.flatnonzero(self.quarantined)
        if len(q) == 0:
            self.q_reminder_at = np.inf
        elif not np.isfinite(self.q_reminder_at):
            self.q_reminder_at = t + QUARANTINE_REMINDER_S
        elif t >= self.q_reminder_at:
            self._alert(t, REMINDER, list(q),
                        f"REMINDER: {len(q)} sensor(s) still quarantined. Inspect and release "
                        "them; the bridge is watched with fewer sensors meanwhile.")
            self.q_reminder_at = t + QUARANTINE_REMINDER_S

    def clear_jump(self, channel, time_s=None):
        self.jumped.pop(channel, None)

    def _check_jumps(self, t, means, activity):
        self.recent.append((t, means))
        old = next((m for tt, m in self.recent if tt == t - 2), None)
        for c in [c for c in self.jumped if self.quarantined[c]]:
            del self.jumped[c]
        if old is not None:
            step = means - old
            for c in SG:
                if c in self.jumped:
                    size = self.jumped[c]["size"]
                    if step[c] * size < 0 and abs(step[c]) > 0.5 * abs(size):
                        since = self.jumped.pop(c)["since"]
                        self.jump_ignore[c] = t + 2
                        if JUMP_ALERT:
                            self._alert(t, REMINDER, [c],
                                    f"NOTE: {name(c)}, which jumped at t={since:.0f} s, has jumped "
                                    "back. That fits an attack or fault that stopped: still check "
                                    "the sensor and data link.")
                elif c not in self.jump_pending and not self.quarantined[c] \
                        and t > self.jump_ignore.get(c, -np.inf) and abs(step[c]) > JUMP_LIMIT:
                    self.jump_pending[c] = {"pre": old[c], "since": t, "size": step[c], "jolt": 0.0}
        for c, p in self.jump_pending.items():
            near = [int(n) for n in self.cross[c] if n >= 0 and not self.quarantined[n]]
            if near:
                p["jolt"] = max(p["jolt"], float(activity[near].max()))
        ready = [c for c, p in self.jump_pending.items() if t - p["since"] >= JUMP_CONFIRM_S]
        confirmed = []
        for c in ready:
            p = self.jump_pending.pop(c)
            offset = means[c] - p["pre"]
            if self.quarantined[c] or offset * p["size"] <= 0 or abs(offset) < 0.5 * abs(p["size"]):
                self.jump_ignore[c] = t + 2
                continue
            self.jumped[c] = {"size": offset, "since": p["since"], "jolt": p["jolt"],
                              "next_reminder": t + HOLD_REMINDER_S}
            confirmed.append(c)
        for c in confirmed:
            j = self.jumped[c]
            if not JUMP_ALERT:
                continue
            others = [o for o, k in self.jumped.items() if o != c and abs(k["since"] - j["since"]) <= 2]
            if j["jolt"] > 1 or others:
                why = "the accelerometers next to it shook" if j["jolt"] > 1 else \
                      f"{', '.join(name(o) for o in others)} jumped at the same time"
                if JUMP_HOLD:
                    self._hold(self._zone(c), t)
                self._alert(t, POSSIBLE_DAMAGE, [c] + others,
                            f"{name(c)} jumped by {j['size']:+.2f} and stayed there, and {why}. "
                            "Possible structural damage (or a coordinated attack): engineer, "
                            "inspect." + (" Sensors kept in service." if JUMP_HOLD else ""))
            else:
                self._alert(t, SUDDEN_JUMP, [c],
                            f"URGENT: {name(c)} jumped by {j['size']:+.2f} within 2 s and stayed "
                            "there, while the accelerometers and other gauges stayed smooth. "
                            "Attack, faulty sensor or very local damage: check this sensor AND "
                            "the structure at it. Kept in service; its neighbours are protected "
                            "from being blamed for it.")
        for c, j in self.jumped.items():
            if JUMP_ALERT and t >= j["next_reminder"]:
                self._alert(t, REMINDER, [c], f"REMINDER: {name(c)} jumped at t={j['since']:.0f} s "
                            "and has not been checked yet.")
                j["next_reminder"] = t + HOLD_REMINDER_S

    def _raw_shift(self, c, means):
        info = self.quarantine_info.get(c, {})
        ref = info.get("ref")
        if ref is None:
            return np.nan
        unit = self.baseline["level_change_p95"]
        own = (means[c] - ref[c]) / unit[c]
        nbs = [int(n) for n in self.neighbours[c] if n >= 0 and not self.quarantined[n]]
        common = np.median((means[nbs] - ref[nbs]) / unit[nbs]) if nbs else 0.0
        return float(own - common)

    def _moved_more(self, t, top):
        ref = self._reference_means(t)
        if ref is None or self.current_means is None:
            return -1
        own = np.abs(self.current_means - ref) / self.baseline["level_change_p95"]
        nbs = [int(n) for n in self.neighbours[top] if n >= 0 and not self.quarantined[n]]
        if not nbs:
            return -1
        n = max(nbs, key=lambda c: own[c])
        return n if own[n] > 1 and own[n] > 2 * own[top] else -1

    def _raw_text(self, c):
        sh = self.quarantine_info.get(c, {}).get("shift", np.nan)
        if np.isnan(sh):
            return f"{name(c)} (quarantined): real reading not available."
        return (f"{name(c)} (quarantined) REAL reading: {sh:+.1f}x its biggest normal change "
                "compared with before the quarantine"
                + (" (DISPUTED: still shifted)." if abs(sh) > SHIFT_K else " (back near normal)."))

    def _watch_raw(self, t, means):
        self.mean_hist.append((t, means))
        self.current_means = means
        for c in np.flatnonzero(self.quarantined):
            info = self.quarantine_info[c]
            sh = self._raw_shift(c, means)
            info["shift"] = sh
            if np.isnan(sh):
                continue
            if abs(sh) > SHIFT_K:
                info["normal_since"] = None
                if info["shifted_since"] is None:
                    info["shifted_since"] = t
                    info["next_reminder"] = t + SHIFT_REMINDER_S
                elif t >= info["next_reminder"]:
                    self._alert(t, REMINDER, [c],
                                f"REMINDER: {self._raw_text(c)} Unchanged for "
                                f"{(t - info['shifted_since']) / 60:.0f} min. Real damage stays "
                                "shifted like this: inspect the STRUCTURE at this sensor, not "
                                "only the sensor.")
                    info["next_reminder"] = t + SHIFT_REMINDER_S
            elif abs(sh) < SHIFT_K / 2 and info["shifted_since"] is not None:
                if info["normal_since"] is None:
                    info["normal_since"] = t
                elif t - info["normal_since"] >= BACK_NORMAL_S:
                    self._alert(t, REMINDER, [c],
                                f"NOTE: {name(c)} (quarantined) real reading is back to normal. "
                                "That fits an attack or fault that stopped: check the sensor and "
                                "data link, release it after inspection.")
                    info["shifted_since"] = None

    def release(self, channel, time_s=None, by="engineer"):
        if self.quarantined[channel]:
            self.quarantined[channel] = False
            self.quarantine_info.pop(channel, None)
            self._alert(time_s, "RELEASED", [channel], f"released by {by}")
            self._update_coverage(time_s)

    def _reference_means(self, t):
        old = [m for tt, m in self.mean_hist if t - 300 <= tt <= t - 120]
        if not old and self.mean_hist:
            old = [self.mean_hist[0][1]]
        return np.median(old, axis=0) if old else None

    def quarantine(self, channel, time_s, reason, by="health"):
        self.quarantined[channel] = True
        self.quarantine_info[channel] = {"since_s": time_s, "reason": reason, "by": by,
                                         "ref": self._reference_means(time_s),
                                         "shifted_since": None, "normal_since": None,
                                         "next_reminder": None}
        if by == "classifier":
            what = (f"{reason}. This is an ATTACK OR LOCAL DAMAGE at this sensor (from the data "
                    "alone both can look like this)")
            todo = "inspect the sensor, its cable AND the structure at the sensor"
        else:
            what, todo = reason, "inspect the sensor, its cable and the structure around it"
        self._alert(
            time_s, QUARANTINE, [channel],
            f"{what}. Monitoring continues with "
            f"{int((~self.quarantined).sum())} sensors. Its real readings are still recorded "
            f"and watched. MAINTENANCE: {todo}.")
        self._update_coverage(time_s)
        self._proof_event(time_s, channel)

    def _alert(self, time_s, kind, channels, message, notify=True):
        self.alerts.append({
            "time_s": time_s,
            "type": kind,
            "sensors": ", ".join(name(c) for c in channels),
            "message": message,
        })
        if notify:
            self._incident(time_s, kind, channels)

    def _incident(self, t, kind, channels):
        t = 0.0 if t is None else t
        near = set(channels)
        for c in channels:
            near |= set(int(n) for n in self.neighbours[c]) | set(int(n) for n in self.cross[c] if n >= 0)
        sev = SEVERITY.get(kind, 0)
        for inc in reversed(self.incidents):
            if t - inc["end_s"] <= INCIDENT_GAP_S and inc["channels"] & near:
                inc["end_s"] = t
                inc["channels"] |= set(channels)
                inc["types"].add(kind)
                inc["alerts"] += 1
                if sev > inc["severity"]:
                    inc["severity"] = sev
                    self.notifications.append({"time_s": t, "incident": inc["id"], "type": kind,
                                               "why": "escalated"})
                return
        inc = {"id": len(self.incidents), "start_s": t, "end_s": t, "channels": set(channels),
               "types": {kind}, "alerts": 1, "severity": sev}
        self.incidents.append(inc)
        self.notifications.append({"time_s": t, "incident": inc["id"], "type": kind, "why": "new"})

    def incident_table(self):
        return pd.DataFrame([{
            "incident": i["id"], "start_s": i["start_s"], "end_s": i["end_s"],
            "sensors": ", ".join(name(c) for c in sorted(i["channels"])),
            "types": ", ".join(sorted(i["types"])), "alerts": i["alerts"],
        } for i in self.incidents])

    def _fill(self, X, mask):
        X = X.copy()
        m = np.broadcast_to(mask, (len(X), X.shape[2]))
        rows = m.any(axis=1)
        if not rows.any():
            return X
        Xs, ms = X[rows], m[rows][:, None, :]
        Xs = np.where(ms, self.baseline["level_median"], Xs)
        for _ in range(REFINE_PASSES):
            R = self.model.predict(Xs, batch_size=256, verbose=0)
            Xs = np.where(ms, R, Xs)
        X[rows] = Xs
        return X

    def _fill_quarantined(self, X):
        q = self.quarantined
        if not q.any():
            return X.copy()
        if not CLEAN_ESTIMATE:
            return self._fill(X, q)
        mask = q.copy()
        for c in np.flatnonzero(q):
            mask[[int(n) for n in self.neighbours[c] if n >= 0]] = True
            mask[[int(n) for n in self.cross[c] if n >= 0]] = True
        F = self._fill(X, mask)
        out = X.copy()
        out[:, :, q] = F[:, :, q]
        return out

    def _analyse(self, X, X_ref):
        q = self.quarantined
        X_in = self._fill_quarantined(X)
        X_ref_in = self._fill_quarantined(np.nan_to_num(X_ref)) if X_ref is not None else None
        if X_ref_in is not None:
            X_ref_in[np.isnan(X_ref).all(axis=(1, 2))] = np.nan
        R = self.model.predict(X_in, batch_size=256, verbose=0)

        sq = np.square(X_in - R)
        ae_error = sq[:, :, ~q].mean(axis=(1, 2))
        flagged = ae_error > self.threshold

        feats, top, En = extract_features(X_in, R, self.baseline, X_ref_in, exclude=q)
        p_attack = np.zeros(len(X))
        p_damage = np.zeros(len(X))
        if flagged.any():
            proba = self.classifier.predict_proba(
                feats.loc[flagged, self.feature_columns].to_numpy())
            p_attack[flagged] = proba[:, self.attack_col]
            if self.damage_col is not None:
                p_damage[flagged] = proba[:, self.damage_col]

        rows = np.arange(len(X))

        frozen = (flat_fraction(X)[rows, top] >= FROZEN_FRACTION) & self.can_freeze[top]

        b = self.baseline
        activity = X_in.std(axis=1) / b["std_median"] / b["activity_p99"]
        if X_ref_in is not None:
            level = np.abs(X_in.mean(axis=1) - X_ref_in.mean(axis=1)) / b["level_change_p95"]
            level = np.nan_to_num(level, nan=0.0)
        else:
            level = np.zeros_like(activity)
        react = np.maximum(activity, level)
        nbs = np.concatenate([self.neighbours, self.cross], axis=1)[top]
        use = (nbs >= 0) & ~q[np.maximum(nbs, 0)]
        nb_react = np.where(use, react[rows[:, None], np.maximum(nbs, 0)], 0.0).max(axis=1)
        lone = use.any(axis=1) & (nb_react < QUIET_NEIGHBOURS) & self.structural[top]

        acc = activity[:, ACC]
        accel_jolt = acc.max(axis=1)
        accel_which = np.array(ACC)[acc.argmax(axis=1)]
        shifted = ((level[:, SG] > 1) & (np.arange(len(SG)) != top[:, None])).sum(axis=1)
        mismatch = np.full(len(X), np.nan)
        if flagged.any():
            fr = np.flatnonzero(flagged)
            m = np.zeros((len(fr), len(FEATURES)), dtype=bool)
            m[:, q] = True
            m[np.arange(len(fr)), top[fr]] = True
            est = self._fill(X_in[fr], m)[np.arange(len(fr)), :, top[fr]]
            mm = np.sqrt(np.mean((X_in[fr, :, top[fr]] - est) ** 2, axis=1)) / b["std_median"][top[fr]]
            if self.mismatch_limit is not None:
                mm = mm / self.mismatch_limit[top[fr]]
            mismatch[fr] = mm

        x_top = X_in[rows, :, top]
        beyond = np.maximum.reduce([x_top.max(axis=1) - 1.0, -x_top.min(axis=1),
                                    np.zeros(len(X))])
        return {
            "ae_error": ae_error, "flagged": flagged, "top": top,
            "p_attack": p_attack, "beyond": beyond,
            "cross_shift": feats["cross_level_shift"].to_numpy(),
            "frozen": frozen, "lone": lone, "p_damage": p_damage,
            "accel_jolt": accel_jolt, "accel_which": accel_which,
            "shifted": shifted, "mismatch": mismatch,
        }

    def _triage(self, a, i):
        top = int(a["top"][i])
        jolt = a["accel_jolt"][i]
        acc = name(int(a["accel_which"][i]))
        mm = a["mismatch"][i]
        if np.isnan(mm):
            mm_txt = "not computed"
        elif self.mismatch_limit is not None:
            mm_txt = (f"{mm:.1f}x the healthy limit ("
                      + ("far from" if mm > 1 else "close to") + " what the other sensors predict)")
        else:
            mm_txt = f"{mm:.1f}x normal variation"
        return (f"TRIAGE [{name(top)}]: accelerometer jolt: "
                + (f"YES ({acc}, {jolt:.1f}x healthy)" if jolt > 1 else f"no (max {jolt:.1f}x healthy)")
                + f"; other strain gauges shifted: "
                + (f"YES ({int(a['shifted'][i])})" if a["shifted"][i] > 0 else "no")
                + f"; clean-estimate mismatch: {mm_txt}"
                + "; same data logger: unknown (no logger map in this dataset).")

    def _spikes(self, t, record, chans):
        for c in chans:
            times = self.spike_times.setdefault(c, deque())
            if not times or t - times[-1] > 1.0:
                times.append(t)
            self._alert(t, SPIKE_CLEANED, [c],
                        "Physically impossible spike removed (neighbours and accelerometers calm, "
                        "no lasting shift). Raw data kept.", notify=False)
            while times and times[0] < t - SPIKE_REPEAT_S:
                times.popleft()
            if len(times) >= SPIKE_REPEAT_COUNT and not self.quarantined[c]:
                if t < self.hold_until[c]:
                    self._alert(t, ENGINEER_REVIEW, [c],
                                "Repeated impossible spikes on a sensor in a damage area: "
                                "engineer decides.")
                else:
                    self.quarantine(c, t, by="spikes",
                                    reason=f"{len(times)} physically impossible spikes within "
                                           f"{SPIKE_REPEAT_S} s")
                    record["status"] = QUARANTINE
                times.clear()
        if chans:
            record["spikes_cleaned"] = ", ".join(name(c) for c in chans)

    def _decide(self, t, a, i, health=None, spikes=(), means=None,
                jump_input=None):
        if means is not None:
            self._watch_raw(t, means)
        if JUMP_CHECK and jump_input is not None:
            self._check_jumps(t, *jump_input)
        record = self._decide_anomaly(t, a, i)
        if health is not None:
            self._apply_health(t, record, *health)
        self._spikes(t, record, spikes)
        self._reminders(t)
        if self.jumped:
            record["jumped"] = ", ".join(name(c) for c in self.jumped)
            if JUMP_ALERT and record["status"] == NORMAL:
                record["status"] = SUDDEN_JUMP
        record["coverage"] = self.coverage
        record["cyber_incident"] = bool(t < self.cyber_until)
        return record

    def _apply_health(self, t, record, frozen, repeat):
        for c in np.flatnonzero((frozen | repeat) & ~self.quarantined):
            what = "frozen (no change for >= 0.5 s)" if frozen[c] else \
                   "repeated old data (exact copy of earlier signal)"
            zone = " (inside a damage zone: engineer informed)" if t < self.hold_until[c] else ""
            self.quarantine(c, t, f"sensor health proof: {what}{zone}")
            record["health"] = (record.get("health", "") + f"{name(c)}: {what}; ")
            if record["status"] not in (POSSIBLE_DAMAGE, EXTREME_EVENT):
                record["status"] = QUARANTINE

    def _decide_anomaly(self, t, a, i):
        top = int(a["top"][i])
        record = {
            "time_s": t,
            "ae_error": float(a["ae_error"][i]),
            "top_sensor": name(top),
            "p_attack": float(a["p_attack"][i]),
            "p_damage": float(a["p_damage"][i]),
            "proof": ("frozen" if a["frozen"][i] else "lone sensor" if a["lone"][i] else ""),
            "quarantined": ", ".join(name(c) for c in np.flatnonzero(self.quarantined)),
        }

        if not a["flagged"][i]:
            record["status"] = NORMAL
            return record

        cross = [c for c in self.cross[top] if c >= 0 and not self.quarantined[c]]

        if a["cross_shift"][i] > PHYSICS_SHIFT:
            record["status"] = POSSIBLE_DAMAGE
            self._hold(self._zone(top), t)
            self._alert(t, POSSIBLE_DAMAGE, [top] + cross,
                        "Unusual reading confirmed by nearby sensors of the other type "
                        "at the same time. Possible structural damage: engineer, inspect. "
                        + self._triage(a, i))
            return record

        if a["beyond"][i] > EXTREME_RANGES:
            record["status"] = EXTREME_EVENT
            self._hold(self._zone(top), t)
            self._alert(t, EXTREME_EVENT, [top],
                        f"Reading {a['beyond'][i]:.0f} healthy ranges beyond normal. Could be "
                        f"damage or an attack: engineer, inspect. Sensor kept in service. "
                        + self._triage(a, i))
            return record

        if a["p_damage"][i] >= DAMAGE_PROBABILITY and a["p_damage"][i] >= a["p_attack"][i]:
            record["status"] = POSSIBLE_DAMAGE
            self._hold(self._zone(top), t)
            self._alert(t, POSSIBLE_DAMAGE, [top] + cross,
                        "Classifier: damage-like pattern. Possible structural damage: "
                        "engineer, inspect. Sensors kept in service. " + self._triage(a, i))
            return record

        if a["p_attack"][i] < ATTACK_PROBABILITY:
            record["status"] = WATCH
            return record

        if t < self.hold_until[top]:
            record["status"] = ENGINEER_REVIEW
            self._alert(t, ENGINEER_REVIEW, [top],
                        "Attack-like reading on a sensor near a recent damage alert. "
                        "Not quarantined automatically: engineer decides.")
            return record

        other = -1
        if not record["proof"]:
            record["status"] = UNCONFIRMED
            if t - self.last_unconfirmed.get(top, -np.inf) >= UNCONFIRMED_REPEAT_S:
                self.last_unconfirmed[top] = t
                hint = (f" Note: its neighbour {name(other)} disagrees even more with the other "
                        "sensors and may be the real source." if other >= 0 else "")
                self._alert(t, UNCONFIRMED, [top] + ([other] if other >= 0 else []),
                            "Classifier suspects an attack, but there is no proof (sensor "
                            "not frozen, nearby sensors also reacting). Could be damage of an "
                            "unknown kind: sensor kept in service, engineer please check." + hint)
            return record

        if record["proof"] == "lone sensor" and top not in self.jumped:
            near = {int(n) for n in list(self.neighbours[top]) + list(self.cross[top]) if n >= 0}
            source = [c for c in self.jumped if c in near]
            if source:
                record["status"] = UNCONFIRMED
                record["blame_check"] = ", ".join(name(c) for c in source)
                if t - self.last_unconfirmed.get(top, -np.inf) >= UNCONFIRMED_REPEAT_S:
                    self.last_unconfirmed[top] = t
                    self._alert(t, UNCONFIRMED, source + [top],
                                f"{name(top)} looks unusual, but its neighbour "
                                f"{record['blame_check']} jumped earlier and is the likely source. "
                                f"{name(top)} is not quarantined: engineer, check "
                                f"{record['blame_check']} first.")
                return record

        if self._proof_event(t, top) or t < self.cyber_until:
            record["status"] = CYBER_INCIDENT
            return record

        self.accusations.append((t, top))
        while self.accusations and self.accusations[0][0] < t - ACCUSE_SLOW_WINDOW_S:
            self.accusations.popleft()
        count = sum(1 for tt, c in self.accusations if c == top and tt >= t - ACCUSE_WINDOW_S)
        slow = sum(1 for _, c in self.accusations if c == top)

        if count >= ACCUSE_COUNT or slow >= ACCUSE_SLOW_COUNT:
            count = max(count, slow)
            zone = self._zone(top)
            earlier = [c for c, info in self.quarantine_info.items()
                       if info["by"] == "classifier" and c in zone and t - info["since_s"] <= SPREAD_S]
            if earlier:
                record["status"] = POSSIBLE_DAMAGE
                self._hold(zone, t)
                self._alert(t, POSSIBLE_DAMAGE, earlier + [top],
                            f"URGENT: {name(top)} looks attacked right after its neighbour "
                            f"{', '.join(name(c) for c in earlier)} was quarantined. This is either "
                            "SPREADING DAMAGE or a COORDINATED ATTACK. The earlier sensor stays "
                            f"quarantined; {name(top)} is KEPT in service so possible damage stays "
                            "visible. The area is on hold: engineer, inspect now. "
                            + " ".join(self._raw_text(c) for c in earlier) + " "
                            + self._triage(a, i))
                self.accusations = deque((tt, c) for tt, c in self.accusations if c != top)
                return record
            record["status"] = QUARANTINE
            self.quarantine(top, t, by="classifier", reason=f"attack with proof ({record['proof']}) "
                                    f"{count} times (within {ACCUSE_WINDOW_S} s or {ACCUSE_SLOW_WINDOW_S} s)")
            self.accusations = deque((tt, c) for tt, c in self.accusations if c != top)
        else:
            record["status"] = SUSPECTED_ATTACK
        return record

    def _clean_spikes(self, X, start_s):
        from scipy.ndimage import median_filter, binary_dilation
        b = self.baseline
        std = b["std_median"]
        Xc = X.copy()
        events = {}
        activity = X.std(axis=1) / std / b["activity_p99"]
        breaks = np.flatnonzero(np.diff(start_s) != 1) + 1
        for seg in np.split(np.arange(len(X)), breaks):
            stream = X[seg][:, :, SG].reshape(-1, len(SG))
            med = median_filter(stream, size=(201, 1), mode="nearest")
            res = np.abs(stream - med) / std[SG]
            peak = res.reshape(len(seg), 200, len(SG)).max(axis=1)
            for w, j in zip(*np.nonzero(peak > SPIKE_K)):
                c = SG[j]
                lo, hi = w * 200, (w + 1) * 200
                mask = binary_dilation(res[lo:hi, j] > SPIKE_SAMPLE_K, iterations=2)
                if mask.sum() > SPIKE_MAX_SAMPLES:
                    continue
                nbs = [int(n) for n in self.neighbours[c] if n >= 0] + \
                      [int(n) for n in self.cross[c] if n >= 0]
                if (activity[seg[w], nbs] >= 1).any():
                    continue
                idx = np.flatnonzero(mask) + lo
                before = stream[max(0, idx[0] - 100):idx[0], j]
                after = stream[idx[-1] + 1:idx[-1] + 101, j]
                if len(before) < 20 or len(after) < 20:
                    continue
                if abs(np.median(after) - np.median(before)) / std[c] > SPIKE_SHIFT_K:
                    continue
                Xc[seg[w], idx - lo, c] = med[idx, j]
                events.setdefault(int(seg[w]), []).append(c)
        return Xc, events

    def run(self, X, start_s):
        start_s = np.asarray(start_s, dtype=float)
        X_raw = X
        means = X_raw.mean(axis=1)
        jump_means = X.mean(axis=1)
        activity = X.std(axis=1) / self.baseline["std_median"] / self.baseline["activity_p99"]
        X, spikes = self._clean_spikes(X, start_s)
        lag = LEVEL_LAG_WINDOWS
        ref = np.searchsorted(start_s, start_s - lag, side="right") - 1
        ref_ok = (ref >= 0) & (start_s - start_s[np.maximum(ref, 0)] <= MAX_REFERENCE_GAP_S)

        i = 0
        while i < len(X):
            X_ref = np.full_like(X[i:], np.nan)
            ok = ref_ok[i:]
            X_ref[ok] = X[ref[i:][ok]]
            a = self._analyse(X[i:], X_ref)
            state = self.quarantined.copy()

            for k in range(len(X) - i):
                health = self.health.check(X_raw[i + k], skip=self.quarantined)
                yield self._decide(float(start_s[i + k]), a, k, health, spikes.get(i + k, ()),
                                   means[i + k], (jump_means[i + k], activity[i + k]))
                if not np.array_equal(state, self.quarantined):
                    break
            i += k + 1
