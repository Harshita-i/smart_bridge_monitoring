import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from attack_simulator import (
    SAMPLE_RATE, SCALER_FILE, WINDOW_SIZE, load_recording, to_windows, window_starts,
)
from build_features import window_table
from config import PROJECT_DIR, TEST_RECORDINGS
from features import CROSS_TYPE_NEIGHBOURS, FEATURES, LAYOUT_NEIGHBOURS, SENSOR_NAMES, load_baseline

MODEL_DIR = PROJECT_DIR / "models"
INDEX = {SENSOR_NAMES[c]: i for i, c in enumerate(FEATURES)}

LABEL_CLEAN, LABEL_DAMAGE, LABEL_AFTER = 0, 3, 4
AFTER_S = 10
MARGIN_S = 20

FRACTURE_FILE = "2023_03_09T23_45_25.csv"
CRACK_ROW = 21309
TEMPLATE_BEFORE_S = 1
TEMPLATE_AFTER_S = 30
STRAIN_SCALE = (0.3, 1.5)
BURST_SCALE = (0.01, 1.0)
ACCELS = ["A1", "A2", "A3", "A4", "A5"]
LEAF_MAPS = [
    {"SG9": "SG3", "SG10": "SG4", "SG11": "SG1", "SG13": "SG7", "SG14": "SG8",
     "SG15": "SG5", "SG16": "SG6", "A5": "A1", "A4": "A2"},
    {"SG9": "SG7", "SG10": "SG8", "SG11": "SG5", "SG13": "SG3", "SG14": "SG4",
     "SG15": "SG1", "SG16": "SG2", "A5": "A2", "A4": "A1"},
]

ALL_GAUGES = [f"SG{i}" for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16]]
LEAF_GAUGES = ALL_GAUGES[:8]
SHIFT_STD = (2, 15)
NEIGHBOUR_SHARE = (0.2, 0.8)
SUDDEN_PROB = 0.7
BURST_STD = (5, 50)
BURST_HZ = (2, 20)
BURST_DECAY_S = (0.2, 2)
RAMP_S = (2, 30)


def crack_template():
    _, v, _ = load_recording(FRACTURE_FILE)
    a, b = CRACK_ROW - TEMPLATE_BEFORE_S * SAMPLE_RATE, CRACK_ROW + TEMPLATE_AFTER_S * SAMPLE_RATE
    seg = pd.DataFrame(v[a:b]).interpolate(limit=20, limit_direction="both").to_numpy()
    pre = np.nanmean(v[CRACK_ROW - 10 * SAMPLE_RATE:CRACK_ROW - SAMPLE_RATE // 2], axis=0)
    delta = seg - pre
    env = list(range(FEATURES.index("ch_25"), len(FEATURES)))
    delta[:, env] = 0.0
    final = delta[-5 * SAMPLE_RATE:].mean(axis=0)
    return delta, final


def add_crack(values, seg_start, seg_end, template, rng):
    delta, final = template
    where = rng.choice(["counterweight", "leaf"])
    perm = np.arange(len(FEATURES))
    if where == "leaf":
        m = LEAF_MAPS[rng.integers(len(LEAF_MAPS))]
        for src, dst in m.items():
            perm[INDEX[src]], perm[INDEX[dst]] = INDEX[dst], INDEX[src]
    s_strain = rng.uniform(*STRAIN_SCALE)
    s_burst = float(np.exp(rng.uniform(*np.log(BURST_SCALE))))
    scale = np.full(len(FEATURES), s_strain)
    scale[[INDEX[x] for x in ACCELS]] = s_burst

    n = len(delta)
    start = int(rng.integers(seg_start + MARGIN_S * SAMPLE_RATE, seg_end - n))
    t0 = start - TEMPLATE_BEFORE_S * SAMPLE_RATE
    for src in range(len(FEATURES)):
        dst = perm[src]
        values[t0:t0 + n, dst] += scale[src] * delta[:, src]
        values[t0 + n:seg_end, dst] += scale[src] * final[src]
    end = min(start + AFTER_S * SAMPLE_RATE, seg_end)
    hit = SENSOR_NAMES[FEATURES[perm[INDEX["A5"]]]]
    return start, end, {"kind": "crack", "where": where, "burst_on": hit,
                        "strain_scale": round(s_strain, 2), "burst_scale": round(s_burst, 4)}


def add_textbook(values, seg_start, seg_end, std, rng, gauges):
    gauge = rng.choice(gauges)
    neighbours = LAYOUT_NEIGHBOURS[gauge]
    accels = [a for a in CROSS_TYPE_NEIGHBOURS[gauge] if a in ACCELS]

    start = int(rng.integers(seg_start + MARGIN_S * SAMPLE_RATE, seg_end - MARGIN_S * SAMPLE_RATE))
    sudden = rng.random() < SUDDEN_PROB
    ramp = 1 if sudden else int(rng.uniform(*RAMP_S) * SAMPLE_RATE)
    shape = np.minimum(np.arange(seg_end - start) / ramp, 1.0)

    m = rng.uniform(*SHIFT_STD)
    sign = rng.choice([-1, 1])
    values[start:seg_end, INDEX[gauge]] += sign * m * std[INDEX[gauge]] * shape
    for n in neighbours:
        share = rng.uniform(*NEIGHBOUR_SHARE)
        values[start:seg_end, INDEX[n]] -= sign * share * m * std[INDEX[n]] * shape

    if sudden:
        hz, decay = rng.uniform(*BURST_HZ), rng.uniform(*BURST_DECAY_S)
        t = np.arange(min(int(5 * decay * SAMPLE_RATE) + 1, seg_end - start)) / SAMPLE_RATE
        for a in accels:
            amp = rng.uniform(*BURST_STD)
            values[start:start + len(t), INDEX[a]] += amp * std[INDEX[a]] * \
                np.exp(-t / decay) * np.sin(2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi))

    end = min(start + ramp + AFTER_S * SAMPLE_RATE, seg_end)
    return start, end, {"kind": "textbook", "gauge": gauge, "sudden": bool(sudden),
                        "shift_std": round(m, 2), "ramp_s": ramp / SAMPLE_RATE}


def simulate(filename, args, scaler, rng, template, model, baseline, threshold):
    df, clean, valid = load_recording(filename)
    seg = df["segment_id"].to_numpy()
    std = np.nanstd(clean, axis=0)
    std = np.maximum(std, 1e-3 * (scaler.data_max_ - scaler.data_min_))
    starts = window_starts(seg, valid)

    bounds = np.flatnonzero(np.diff(seg)) + 1
    segs = list(zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(seg)]])))
    need = (MARGIN_S + TEMPLATE_AFTER_S + 10) * SAMPLE_RATE
    segs = [(s, e) for s, e in segs if e - s > need]
    if not segs:
        return [], []

    tables, log = [], []
    for v in range(args.variants):
        s0, e0 = segs[rng.integers(len(segs))]
        values = clean.copy()
        kind = args.mode if args.mode in ("crack", "textbook", "leaf_textbook") else \
            rng.choice(["crack", "textbook"])
        if kind == "crack":
            start, end, info = add_crack(values, s0, e0, template, rng)
        else:
            gauges = LEAF_GAUGES if kind == "leaf_textbook" else ALL_GAUGES
            start, end, info = add_textbook(values, s0, e0, std, rng, gauges)

        scaled = np.full_like(values, np.nan)
        scaled[valid] = scaler.transform(values[valid])
        X = to_windows(scaled, starts)
        w_end = starts + WINDOW_SIZE
        same = (starts >= s0) & (starts < e0)
        label = np.full(len(starts), LABEL_CLEAN)
        label[same & (w_end > start) & (starts < end)] = LABEL_DAMAGE
        label[same & (starts >= end)] = LABEL_AFTER

        name = f"{filename.replace('.csv', '')}_v{v}"
        np.savez_compressed(args.output_dir / f"{name}.npz", X=X, label=label,
                            window_start_row=starts)
        tables.append(window_table(X, starts, model, baseline, threshold, {
            "recording": filename,
            "variant": name,
            "window_index": np.arange(len(X)),
            "condition": np.select([label == LABEL_DAMAGE, label == LABEL_AFTER],
                                   ["sim_damage", "sim_after"], "sim_clean"),
            "damage_kind": info["kind"] if info["kind"] == "crack" else
                           ("textbook_sudden" if info["sudden"] else "textbook_gradual"),
        }))
        log.append({"recording": filename, "variant": name, "start_row": start,
                    "end_row": end, "info": json.dumps(info)})
    return tables, log


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="both", choices=["both", "crack", "textbook", "leaf_textbook"])
    p.add_argument("--recordings", default="all", choices=["all", "dev", "test"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--variants", type=int, default=4)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--feature-file", default=None)
    a = p.parse_args()
    if a.mode == "leaf_textbook" and a.output_dir is None:
        a.output_dir = PROJECT_DIR / "data" / "damage_sim"
        a.feature_file = PROJECT_DIR / "data" / "features" / "damage_features.csv"
    a.output_dir = Path(a.output_dir or PROJECT_DIR / "data" / "v2" / f"damage_{a.recordings}").resolve()
    a.feature_file = Path(a.feature_file or a.output_dir / "damage_features.csv").resolve()
    return a


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scaler = joblib.load(SCALER_FILE)
    model = tf.keras.models.load_model(MODEL_DIR / "lstm_autoencoder_best.keras")
    threshold = float((MODEL_DIR / "anomaly_threshold.txt").read_text().strip())
    baseline = load_baseline(model)
    template = crack_template() if args.mode in ("both", "crack") else None

    summary = pd.read_csv(PROJECT_DIR / "data" / "sequences" / "sequence_summary.csv")
    files = summary[summary["split"] == "validation"]["filename"].tolist()
    if args.recordings == "dev":
        files = [f for f in files if f not in TEST_RECORDINGS]
    elif args.recordings == "test":
        files = [f for f in files if f in TEST_RECORDINGS]

    tables, logs = [], []
    for f in files:
        t, l = simulate(f, args, scaler, rng, template, model, baseline, threshold)
        tables += t
        logs += l
        print(f"{f}: {len(l)} damage events")

    df = pd.concat(tables, ignore_index=True)
    df.to_csv(args.feature_file, index=False)
    pd.DataFrame(logs).to_csv(args.output_dir / "damage_log.csv", index=False)
    ev = df[df["condition"] == "sim_damage"]
    print(f"\nDamage events: {len(logs)}; event windows: {len(ev)}, "
          f"flagged by autoencoder: {ev['flagged'].mean():.1%}")
    print(ev.groupby("damage_kind")["flagged"].agg(["count", "mean"]).round(3).to_string())
    print(f"Saved: {args.output_dir}, {args.feature_file}")


if __name__ == "__main__":
    main()
