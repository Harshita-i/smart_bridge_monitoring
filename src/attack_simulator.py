import argparse
import warnings
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import LAYOUT_NEIGHBOURS, SENSOR_NAMES
from config import PROJECT_DIR

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLIT_FILE = PROJECT_DIR / "data" / "splits" / "recording_split.csv"
SCALER_FILE = PROJECT_DIR / "models" / "normal_behavior_scaler.pkl"
OUTPUT_DIR = PROJECT_DIR / "data" / "attacks"


SAMPLE_RATE = 200
WINDOW_SIZE = 200
STEP_SIZE = 200

FEATURES = (
    [f"ch_{i}" for i in range(1, 12)] +
    [f"ch_{i}" for i in range(13, 17)] +
    [f"ch_{i}" for i in range(18, 23)] +
    ["ch_25", "ch_28", "ch_29", "ch_30"]
)

LABEL_NORMAL = 0
LABEL_DAMAGE = 1
LABEL_ATTACK = 2

ATTACK_TYPES = {
    "spike": 1,
    "bias": 2,
    "drift": 3,
    "replay": 4,
    "noise_injection": 5,
    "freeze": 6,
    "delay": 7,
    "noisy_replay": 8,
    "slow_drift": 9,
    "long_bias": 10,
    "repeated_spikes": 11,
    "coordinated_bias": 12,
    "coordinated_replay": 13,
    "fake_damage": 14,
    "mass_attack": 15,
}

V2_TYPES = [t for t in ATTACK_TYPES if t != "mass_attack"]
MASS_SENSORS = (6, 20)
MASS_METHODS = ["freeze", "replay", "bias"]

DEFAULT_TYPES = ["spike", "bias", "drift", "replay", "noise_injection", "freeze", "delay"]

DURATION_S = {
    "spike": (0.05, 0.5),
    "bias": (2, 10),
    "drift": (5, 20),
    "replay": (2, 10),
    "noise_injection": (1, 5),
    "freeze": (2, 10),
    "delay": (2, 10),
    "noisy_replay": (2, 10),
    "slow_drift": (60, 300),
    "long_bias": (20, 120),
    "repeated_spikes": (10, 60),
    "coordinated_bias": (5, 60),
    "coordinated_replay": (5, 30),
    "fake_damage": (40, 120),
    "mass_attack": (20, 60),
}

MAGNITUDE_STD = {
    "spike": (8, 20),
    "bias": (2, 6),
    "drift": (3, 10),
    "noisy_replay": (0.05, 0.3),
    "slow_drift": (3, 10),
    "long_bias": (2, 6),
    "repeated_spikes": (8, 20),
    "coordinated_bias": (2, 6),
}
SPIKES_PER_ATTACK = (3, 8)
SPIKE_LENGTH_S = (0.05, 0.3)

DELAY_SAMPLES = (20, 200)


def spike_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["spike"])
    for ch in channels:
        sign = rng.choice([-1, 1])
        values[start:end, ch] = clean[start:end, ch] + sign * mag * ctx["std"][ch]
    return {"magnitude_std": round(mag, 3)}


def bias_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["bias"])
    for ch in channels:
        sign = rng.choice([-1, 1])
        values[start:end, ch] = clean[start:end, ch] + sign * mag * ctx["std"][ch]
    return {"magnitude_std": round(mag, 3)}


def drift_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["drift"])
    ramp = np.linspace(0.0, 1.0, end - start)
    for ch in channels:
        sign = rng.choice([-1, 1])
        values[start:end, ch] = clean[start:end, ch] + sign * mag * ctx["std"][ch] * ramp
    return {"magnitude_std": round(mag, 3)}


def replay_attack(values, clean, start, end, channels, rng, ctx):
    source = ctx["replay_source"]
    n = end - start
    for ch in channels:
        values[start:end, ch] = clean[source:source + n, ch]
    return {"replay_source_row": int(source)}


def noisy_replay_attack(values, clean, start, end, channels, rng, ctx):
    source = ctx["replay_source"]
    n = end - start
    mag = rng.uniform(*MAGNITUDE_STD["noisy_replay"])
    for ch in channels:
        piece = clean[source:source + n, ch]
        values[start:end, ch] = piece + rng.normal(0, mag * piece.std(), n)
    return {"replay_source_row": int(source), "noise_std": float(mag)}


def noise_injection_attack(values, clean, start, end, channels, rng, ctx):
    n = end - start
    for ch in channels:
        values[start:end, ch] = rng.uniform(ctx["healthy_min"][ch], ctx["healthy_max"][ch], n)
    return {}


def freeze_attack(values, clean, start, end, channels, rng, ctx):
    for ch in channels:
        values[start:end, ch] = clean[start - 1, ch]
    return {}


def delay_attack(values, clean, start, end, channels, rng, ctx):
    d = ctx["delay"]
    for ch in channels:
        values[start:end, ch] = clean[start - d:end - d, ch]
    return {"delay_samples": int(d)}


def slow_drift_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["slow_drift"])
    ramp = np.linspace(0.0, 1.0, end - start)
    for ch in channels:
        values[start:end, ch] = clean[start:end, ch] + rng.choice([-1, 1]) * mag * ctx["std"][ch] * ramp
    return {"magnitude_std": round(mag, 3)}


def long_bias_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["long_bias"])
    for ch in channels:
        values[start:end, ch] = clean[start:end, ch] + rng.choice([-1, 1]) * mag * ctx["std"][ch]
    return {"magnitude_std": round(mag, 3)}


def repeated_spikes_attack(values, clean, start, end, channels, rng, ctx):
    k = int(rng.integers(SPIKES_PER_ATTACK[0], SPIKES_PER_ATTACK[1] + 1))
    mag = rng.uniform(*MAGNITUDE_STD["repeated_spikes"])
    times = np.sort(rng.integers(start, end - SAMPLE_RATE, k))
    for t in times:
        n = int(rng.uniform(*SPIKE_LENGTH_S) * SAMPLE_RATE)
        for ch in channels:
            values[t:t + n, ch] = clean[t:t + n, ch] + rng.choice([-1, 1]) * mag * ctx["std"][ch]
    return {"spikes": k, "magnitude_std": round(mag, 3)}


def coordinated_bias_attack(values, clean, start, end, channels, rng, ctx):
    mag = rng.uniform(*MAGNITUDE_STD["coordinated_bias"])
    sign = rng.choice([-1, 1])
    for ch in channels:
        values[start:end, ch] = clean[start:end, ch] + sign * mag * ctx["std"][ch]
    return {"magnitude_std": round(mag, 3)}


def fake_damage_attack(values, clean, start, end, channels, rng, ctx):
    delta, final = ctx["template"]
    n = min(len(delta), end - start)
    s = rng.uniform(0.3, 1.5)
    for src, dst in ctx["fake_map"].items():
        values[start:start + n, dst] = clean[start:start + n, dst] + s * delta[:n, src]
        values[start + n:end, dst] = clean[start + n:end, dst] + s * final[src]
    return {"scale": round(s, 3)}


def mass_attack(values, clean, start, end, channels, rng, ctx):
    method = ctx["method"]
    ATTACK_FUNCTIONS[method](values, clean, start, end, channels, rng, ctx)
    return {"method": method, "sensors": len(channels)}


ATTACK_FUNCTIONS = {
    "mass_attack": mass_attack,
    "spike": spike_attack,
    "bias": bias_attack,
    "drift": drift_attack,
    "replay": replay_attack,
    "noisy_replay": noisy_replay_attack,
    "slow_drift": slow_drift_attack,
    "long_bias": long_bias_attack,
    "repeated_spikes": repeated_spikes_attack,
    "coordinated_bias": coordinated_bias_attack,
    "coordinated_replay": replay_attack,
    "fake_damage": fake_damage_attack,
    "noise_injection": noise_injection_attack,
    "freeze": freeze_attack,
    "delay": delay_attack,
}


def load_recording(filename):
    df = pd.read_csv(
        PROCESSED_DIR / filename,
        usecols=["ts", "segment_id"] + FEATURES,
    )
    df["ts"] = pd.to_datetime(df["ts"], format="mixed")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)

    df["ch_11"] = df["ch_11"].interpolate(
        method="linear", limit=2, limit_direction="both"
    )

    values = df[FEATURES].to_numpy(dtype=np.float64)
    valid = ~np.isnan(values).any(axis=1)
    return df, values, valid


TEMPLATE = None

MEASURING = [i for i, c in enumerate(FEATURES) if c not in ("ch_25", "ch_28", "ch_29", "ch_30")]


def _channel_of(sensor):
    return next(c for c, n in SENSOR_NAMES.items() if n == sensor)


def _fake_damage_map(rng):
    from damage_simulator import INDEX, LEAF_MAPS
    src = ["A5", "SG9", "SG11"]
    if rng.random() < 0.5:
        m = LEAF_MAPS[rng.integers(len(LEAF_MAPS))]
        return {INDEX[s]: INDEX[m[s]] for s in src}
    return {INDEX[s]: INDEX[s] for s in src}


def schedule_attacks(segment_ids, valid, rng, args):
    attacks = []
    n_rows = len(valid)
    boundaries = np.flatnonzero(np.diff(segment_ids)) + 1
    seg_starts = np.concatenate([[0], boundaries])
    seg_ends = np.concatenate([boundaries, [n_rows]])

    for seg_start, seg_end in zip(seg_starts, seg_ends):
        cursor = seg_start + int(rng.uniform(args.gap_min, args.gap_max) * SAMPLE_RATE)

        while True:
            attack_type = rng.choice(args.types)
            lo, hi = DURATION_S[attack_type]
            length = max(2, int(rng.uniform(lo, hi) * SAMPLE_RATE))
            start, end = cursor, cursor + length

            if end > seg_end:
                break

            ctx = {}
            ok = valid[start:end].all() and start > seg_start

            if attack_type == "mass_attack":
                ctx["method"] = str(rng.choice(MASS_METHODS))
            if attack_type in ("replay", "noisy_replay", "coordinated_replay", "mass_attack"):
                earliest = seg_start
                latest = start - length - SAMPLE_RATE
                if latest <= earliest:
                    ok = False
                else:
                    src = int(rng.integers(earliest, latest))
                    ok = ok and valid[src:src + length].all()
                    ctx["replay_source"] = src

            if attack_type == "delay":
                d = int(rng.integers(*DELAY_SAMPLES))
                ok = ok and (start - d) >= seg_start and valid[start - d:end - d].all()
                ctx["delay"] = d

            if attack_type in ("freeze", "mass_attack"):
                ok = ok and valid[start - 1]

            if ok and attack_type in ("coordinated_bias", "coordinated_replay"):
                main = rng.choice(MEASURING)
                nbs = list(rng.permutation(LAYOUT_NEIGHBOURS[SENSOR_NAMES[FEATURES[main]]]))
                k = int(rng.integers(1, 3))
                channels = sorted([int(main)] + [FEATURES.index(_channel_of(n)) for n in nbs[:k]])
            elif ok and attack_type == "mass_attack":
                k = int(rng.integers(MASS_SENSORS[0], MASS_SENSORS[1] + 1))
                channels = sorted(rng.choice(MEASURING, k, replace=False).tolist())
            elif ok and attack_type == "fake_damage":
                fake_map = _fake_damage_map(rng)
                ctx["fake_map"] = fake_map
                channels = sorted(set(fake_map.values()))
            elif ok:
                n_ch = 1
                if rng.random() < args.multi_channel_prob:
                    n_ch = int(rng.integers(2, args.max_channels + 1))
                channels = sorted(rng.choice(len(FEATURES), n_ch, replace=False).tolist())
            if ok:
                attacks.append({
                    "type": attack_type,
                    "start": start,
                    "end": end,
                    "channels": channels,
                    "ctx": ctx,
                })
                cursor = end
            else:
                cursor += SAMPLE_RATE

            cursor += int(rng.uniform(args.gap_min, args.gap_max) * SAMPLE_RATE)

    return attacks


def window_starts(segment_ids, valid):
    starts = []
    n_rows = len(valid)
    boundaries = np.flatnonzero(np.diff(segment_ids)) + 1
    seg_starts = np.concatenate([[0], boundaries])
    seg_ends = np.concatenate([boundaries, [n_rows]])

    for seg_start, seg_end in zip(seg_starts, seg_ends):
        if seg_end - seg_start < WINDOW_SIZE:
            continue
        for s in range(seg_start, seg_end - WINDOW_SIZE + 1, STEP_SIZE):
            if valid[s:s + WINDOW_SIZE].all():
                starts.append(s)

    return np.array(starts, dtype=np.int64)


def to_windows(scaled, starts):
    if len(starts) == 0:
        return np.empty((0, WINDOW_SIZE, len(FEATURES)), dtype=np.float32)
    idx = starts[:, None] + np.arange(WINDOW_SIZE)[None, :]
    return scaled[idx].astype(np.float32)


def simulate_recording(filename, scaler, rng, args):
    df, clean, valid = load_recording(filename)
    segment_ids = df["segment_id"].to_numpy()

    std = np.nanstd(clean, axis=0)
    data_range = scaler.data_max_ - scaler.data_min_
    std = np.maximum(std, 1e-3 * data_range)

    base_ctx = {
        "template": TEMPLATE,
        "std": std,
        "healthy_min": scaler.data_min_,
        "healthy_max": scaler.data_max_,
    }

    attacked = clean.copy()
    row_attack = np.full(len(clean), -1, dtype=np.int64)
    row_channels = np.zeros(clean.shape, dtype=bool)

    attacks = schedule_attacks(segment_ids, valid, rng, args)
    log = []

    for attack_id, a in enumerate(attacks):
        ctx = {**base_ctx, **a["ctx"]}
        params = ATTACK_FUNCTIONS[a["type"]](
            attacked, clean, a["start"], a["end"], a["channels"], rng, ctx
        )
        row_attack[a["start"]:a["end"]] = attack_id
        row_channels[a["start"]:a["end"], a["channels"]] = True

        log.append({
            "filename": filename,
            "attack_id": attack_id,
            "attack_type": a["type"],
            "attack_type_id": ATTACK_TYPES[a["type"]],
            "channels": ";".join(FEATURES[c] for c in a["channels"]),
            "n_channels": len(a["channels"]),
            "start_row": a["start"],
            "end_row": a["end"],
            "start_ts": df["ts"].iloc[a["start"]],
            "end_ts": df["ts"].iloc[a["end"] - 1],
            "duration_s": (a["end"] - a["start"]) / SAMPLE_RATE,
            "params": json.dumps(params),
        })

    scaled_clean = np.full_like(clean, np.nan)
    scaled_attacked = np.full_like(clean, np.nan)
    scaled_clean[valid] = scaler.transform(clean[valid])
    scaled_attacked[valid] = scaler.transform(attacked[valid])

    starts = window_starts(segment_ids, valid)
    X_clean = to_windows(scaled_clean, starts)
    X = to_windows(scaled_attacked, starts)

    idx = starts[:, None] + np.arange(WINDOW_SIZE)[None, :]
    win_attack = row_attack[idx]
    attacked_fraction = (win_attack >= 0).mean(axis=1)
    label = np.where(attacked_fraction > 0, LABEL_ATTACK, LABEL_NORMAL)

    attack_id = np.full(len(starts), -1, dtype=np.int64)
    attack_type_id = np.zeros(len(starts), dtype=np.int64)
    type_lookup = np.array([ATTACK_TYPES[a["type"]] for a in attacks] or [0])
    for w in np.flatnonzero(label == LABEL_ATTACK):
        ids = win_attack[w][win_attack[w] >= 0]
        main = np.bincount(ids).argmax()
        attack_id[w] = main
        attack_type_id[w] = type_lookup[main]

    channel_mask = row_channels[idx].any(axis=1)
    max_abs_change = np.abs(X - X_clean).max(axis=(1, 2))

    np.savez_compressed(
        OUTPUT_DIR / f"{Path(filename).stem}_attacked.npz",
        X=X,
        X_clean=X_clean,
        label=label,
        attack_id=attack_id,
        attack_type_id=attack_type_id,
        attacked_fraction=attacked_fraction.astype(np.float32),
        channel_mask=channel_mask,
        max_abs_change=max_abs_change.astype(np.float32),
        window_start_row=starts,
        window_start_ts=df["ts"].to_numpy()[starts].astype("datetime64[ns]").astype(np.int64),
        features=np.array(FEATURES),
    )

    return log, X, label, attack_type_id


def parse_args():
    p = argparse.ArgumentParser(description="Inject labelled sensor attacks into healthy recordings.")
    p.add_argument("--splits", nargs="+", default=["validation"],
                   help="Recording splits to attack (only healthy splits make sense).")
    p.add_argument("--types", nargs="+", default=DEFAULT_TYPES, choices=list(ATTACK_TYPES))
    p.add_argument("--recordings", default="all", choices=["all", "dev", "test"],
                   help="dev/test: only the dev or held-out test recordings (config.TEST_RECORDINGS).")
    p.add_argument("--output-dir", default=None,
                   help="Where to save (default data/attacks). Use another folder for extra test sets.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gap-min", type=float, default=10.0, help="Min clean gap between attacks (s).")
    p.add_argument("--gap-max", type=float, default=40.0, help="Max clean gap between attacks (s).")
    p.add_argument("--multi-channel-prob", type=float, default=0.2,
                   help="Probability that one attack hits several channels at once.")
    p.add_argument("--max-channels", type=int, default=3)
    return p.parse_args()


def main():
    global OUTPUT_DIR
    args = parse_args()
    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir).resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    scaler = joblib.load(SCALER_FILE)

    splits = pd.read_csv(SPLIT_FILE)
    files = splits[splits["split"].isin(args.splits)]["filename"].tolist()
    from config import TEST_RECORDINGS
    if args.recordings == "dev":
        files = [f for f in files if f not in TEST_RECORDINGS]
    elif args.recordings == "test":
        files = [f for f in files if f in TEST_RECORDINGS]
    global TEMPLATE
    if "fake_damage" in args.types:
        from damage_simulator import crack_template
        TEMPLATE = crack_template()

    unhealthy = splits[splits["filename"].isin(files) & (splits["state"] != "PRE_FRACTURE")]
    if len(unhealthy):
        raise ValueError("Attacks must be injected into healthy (PRE_FRACTURE) recordings only.")

    print("=" * 70)
    print("ATTACK SIMULATION")
    print("=" * 70)
    print(f"Splits     : {args.splits}")
    print(f"Recordings : {len(files)}")
    print(f"Types      : {args.types}")
    print(f"Seed       : {args.seed}")

    all_logs, summary = [], []

    for i, filename in enumerate(files, start=1):
        log, X, label, type_id = simulate_recording(filename, scaler, rng, args)
        all_logs.extend(log)
        split = splits.loc[splits["filename"] == filename, "split"].iloc[0]
        summary.append({
            "filename": filename,
            "split": split,
            "attacks": len(log),
            "windows": len(X),
            "attack_windows": int((label == LABEL_ATTACK).sum()),
            "normal_windows": int((label == LABEL_NORMAL).sum()),
        })
        print(f"[{i}/{len(files)}] {filename}: {len(log)} attacks, "
              f"{(label == LABEL_ATTACK).sum()}/{len(X)} windows attacked")

    log_df = pd.DataFrame(all_logs)
    summary_df = pd.DataFrame(summary)
    log_df.to_csv(OUTPUT_DIR / "attack_log.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "attack_summary.csv", index=False)

    with open(OUTPUT_DIR / "attack_config.json", "w") as f:
        json.dump({
            **vars(args),
            "attack_types": ATTACK_TYPES,
            "duration_s": DURATION_S,
            "magnitude_std": MAGNITUDE_STD,
            "delay_samples": DELAY_SAMPLES,
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "features": FEATURES,
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("ATTACK SIMULATION COMPLETE")
    print("=" * 70)
    print(f"Total attacks       : {len(log_df)}")
    print(f"Total windows       : {summary_df['windows'].sum():,}")
    print(f"Attacked windows    : {summary_df['attack_windows'].sum():,}")
    print(f"Clean windows       : {summary_df['normal_windows'].sum():,}")
    print("\nAttacks by type:")
    print(log_df["attack_type"].value_counts().to_string())
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
