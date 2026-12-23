import warnings

import numpy as np
import pandas as pd

from config import PROJECT_DIR


SEQUENCE_DIR = PROJECT_DIR / "data" / "sequences"
SPLIT_SUMMARY = SEQUENCE_DIR / "sequence_summary.csv"
BASELINE_FILE = PROJECT_DIR / "models" / "feature_baseline.npz"

FEATURES = (
    [f"ch_{i}" for i in range(1, 12)] +
    [f"ch_{i}" for i in range(13, 17)] +
    [f"ch_{i}" for i in range(18, 23)] +
    ["ch_25", "ch_28", "ch_29", "ch_30"]
)

GROUPS = {
    "strain": [FEATURES.index(c) for c in FEATURES if int(c[3:]) <= 16],
    "acceleration": [FEATURES.index(c) for c in FEATURES if 18 <= int(c[3:]) <= 22],
    "environment": [FEATURES.index(c) for c in ["ch_25", "ch_28", "ch_29", "ch_30"]],
}
CHANNEL_GROUP = np.zeros(len(FEATURES), dtype=np.int64)
for g, (name, idx) in enumerate(GROUPS.items()):
    CHANNEL_GROUP[idx] = g

SENSOR_NAMES = {
    **{f"ch_{i}": f"SG{i}" for i in range(1, 17)},
    "ch_18": "A1", "ch_19": "A2", "ch_20": "A3", "ch_21": "A4", "ch_22": "A5",
    "ch_25": "Inc", "ch_28": "WindDir", "ch_29": "WindSpeed", "ch_30": "AirTemp",
}

LAYOUT_NEIGHBOURS = {
    "SG1": ["SG2", "SG3", "SG4"],
    "SG2": ["SG1", "SG4", "SG3"],
    "SG3": ["SG4", "SG1", "SG2"],
    "SG4": ["SG3", "SG2", "SG1"],
    "SG5": ["SG6", "SG7", "SG8"],
    "SG6": ["SG5", "SG8", "SG7"],
    "SG7": ["SG8", "SG5", "SG6"],
    "SG8": ["SG7", "SG6", "SG5"],
    "SG9": ["SG10", "SG11", "SG13"],
    "SG10": ["SG9", "SG11", "SG14"],
    "SG11": ["SG9", "SG10", "SG15"],
    "SG13": ["SG14", "SG15", "SG9"],
    "SG14": ["SG13", "SG16", "SG10"],
    "SG15": ["SG16", "SG13", "SG11"],
    "SG16": ["SG15", "SG14", "SG11"],
    "A1": ["A2", "A3", "A5"],
    "A2": ["A1", "A3", "A5"],
    "A3": ["A1", "A2", "A5"],
    "A4": ["A5", "A3", "A1"],
    "A5": ["A4", "A3", "A1"],
    "Inc": ["WindDir", "WindSpeed", "AirTemp"],
    "WindDir": ["WindSpeed", "AirTemp", "Inc"],
    "WindSpeed": ["WindDir", "AirTemp", "Inc"],
    "AirTemp": ["WindDir", "WindSpeed", "Inc"],
}
N_NEIGHBOURS = 3

CROSS_TYPE_NEIGHBOURS = {
    "A1": ["SG3", "SG4", "SG7", "SG8"],
    "A2": ["SG3", "SG4", "SG7", "SG8"],
    "A3": ["SG1", "SG2", "SG5", "SG6"],
    "A4": ["SG13", "SG14", "SG9", "SG10"],
    "A5": ["SG13", "SG14", "SG9", "SG10"],
    "SG1": ["A3"], "SG2": ["A3"], "SG5": ["A3"], "SG6": ["A3"],
    "SG3": ["A1", "A2"], "SG4": ["A1", "A2"], "SG7": ["A1", "A2"], "SG8": ["A1", "A2"],
    "SG9": ["A5", "A4"], "SG10": ["A5", "A4"], "SG13": ["A5", "A4"], "SG14": ["A5", "A4"],
    "SG11": ["A5", "A4"], "SG15": ["A5", "A4"], "SG16": ["A5", "A4"],
}

LEVEL_LAG_WINDOWS = 2
MAX_REFERENCE_GAP_S = 5

NEIGHBOUR_FILE = PROJECT_DIR / "models" / "sensor_neighbours.csv"


def cross_type_neighbours():
    index = {SENSOR_NAMES[c]: i for i, c in enumerate(FEATURES)}
    width = max(len(v) for v in CROSS_TYPE_NEIGHBOURS.values())
    arr = np.full((len(FEATURES), width), -1, dtype=np.int64)
    for i, c in enumerate(FEATURES):
        nbs = CROSS_TYPE_NEIGHBOURS.get(SENSOR_NAMES[c], [])
        arr[i, :len(nbs)] = [index[nb] for nb in nbs]
    return arr, arr >= 0


def layout_neighbours():
    index = {SENSOR_NAMES[c]: i for i, c in enumerate(FEATURES)}
    return np.array([[index[nb] for nb in LAYOUT_NEIGHBOURS[SENSOR_NAMES[c]]]
                     for c in FEATURES], dtype=np.int64)

EPS = 1e-12


def reconstruct(model, X, batch_size=256):
    return model.predict(X, batch_size=batch_size, verbose=0)


def channel_errors(X, R):
    return np.mean(np.square(X - R), axis=1)


def window_correlations(X):
    Z = X - X.mean(axis=1, keepdims=True)
    sd = Z.std(axis=1, keepdims=True)
    Z = np.where(sd > EPS, Z / np.maximum(sd, EPS), 0.0)
    return np.einsum("ntf,ntg->nfg", Z, Z) / X.shape[1]


def data_neighbours(C, k=N_NEIGHBOURS):
    typical = np.median(np.abs(C), axis=0)
    neighbours = np.zeros((len(FEATURES), k), dtype=np.int64)
    for f in range(len(FEATURES)):
        same_type = [c for c in GROUPS[list(GROUPS)[CHANNEL_GROUP[f]]] if c != f]
        ranked = sorted(same_type, key=lambda c: typical[f, c], reverse=True)
        neighbours[f] = ranked[:k]
    return neighbours, typical


def peer_correlation(C, neighbours):
    f = np.arange(C.shape[1])[:, None]
    return np.abs(C[:, f, neighbours]).mean(axis=2)


def max_jump(X):
    return np.abs(np.diff(X, axis=1)).max(axis=1)


def flat_fraction(X):
    return (np.abs(np.diff(X, axis=1)) < 1e-9).mean(axis=1)


def level_changes(X, lag=LEVEL_LAG_WINDOWS):
    m = X.mean(axis=1)
    return np.abs(m[lag:] - m[:-lag])


def build_baseline(model, n_windows=4000, seed=0):
    summary = pd.read_csv(SPLIT_SUMMARY)
    files = summary[summary["split"] == "train"]["output_file"].tolist()
    per_file = [np.load(SEQUENCE_DIR / f)["X"] for f in files]
    level = np.concatenate([level_changes(x) for x in per_file if len(x) > LEVEL_LAG_WINDOWS])
    X = np.concatenate(per_file)

    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(n_windows, len(X)), replace=False)]
    R = reconstruct(model, X)
    E = channel_errors(X, R)
    C = window_correlations(X)
    neighbours = layout_neighbours()
    found, typical = data_neighbours(C)

    baseline = {
        "neighbours": neighbours,
        "err_median": np.median(E, axis=0) + EPS,
        "err_p95": np.percentile(E, 95, axis=0) + EPS,
        "peer_corr": np.median(peer_correlation(C, neighbours), axis=0),
        "jump_median": np.median(max_jump(X), axis=0) + EPS,
        "flat_median": np.median(flat_fraction(X), axis=0),
        "std_median": np.median(X.std(axis=1), axis=0) + EPS,
        "level_change_p95": np.percentile(level, 95, axis=0) + EPS,
        "level_median": np.median(X.mean(axis=1), axis=0),
        "activity_p99": np.percentile(X.std(axis=1), 99, axis=0) / (np.median(X.std(axis=1), axis=0) + EPS),
        "flat_max": flat_fraction(X).max(axis=0),
        "cross_neighbours": cross_type_neighbours()[0],
    }
    np.savez(BASELINE_FILE, **baseline)

    def names(idx):
        return [SENSOR_NAMES[FEATURES[c]] for c in idx]
    table = {"channel": FEATURES,
             "sensor": names(range(len(FEATURES))),
             "type": [list(GROUPS)[g] for g in CHANNEL_GROUP]}
    for j in range(neighbours.shape[1]):
        table[f"layout_neighbour_{j + 1}"] = names(neighbours[:, j])
        table[f"healthy_corr_{j + 1}"] = [round(typical[f, c], 2)
                                          for f, c in enumerate(neighbours[:, j])]
    for j in range(found.shape[1]):
        table[f"data_neighbour_{j + 1}"] = names(found[:, j])
    pd.DataFrame(table).to_csv(NEIGHBOUR_FILE, index=False)
    return baseline


def load_baseline(model=None):
    if BASELINE_FILE.exists():
        baseline = dict(np.load(BASELINE_FILE))
        current = (
            "neighbours" in baseline
            and np.array_equal(baseline["neighbours"], layout_neighbours())
            and "cross_neighbours" in baseline
            and np.array_equal(baseline["cross_neighbours"], cross_type_neighbours()[0])
            and "level_median" in baseline
            and "activity_p99" in baseline
        )
        if current or model is None:
            return baseline
        return build_baseline(model)
    if model is None:
        raise FileNotFoundError(f"{BASELINE_FILE} missing; pass the model to build it.")
    return build_baseline(model)


def extract_features(X, R, baseline, X_ref=None, exclude=None):
    n = len(X)
    if exclude is None:
        exclude = np.zeros(X.shape[2], dtype=bool)
    E = channel_errors(X, R)
    E[:, exclude] = 0.0
    En = E / baseline["err_p95"]
    share = E / (E.sum(axis=1, keepdims=True) + EPS)

    top = En.argmax(axis=1)
    rows = np.arange(n)
    sorted_en = np.sort(En, axis=1)[:, ::-1]

    nb = baseline["neighbours"][top]
    C = window_correlations(X)
    peer = peer_correlation(C, baseline["neighbours"])
    corr_break = baseline["peer_corr"][top] - peer[rows, top]

    raised = En > 1.0
    groups_raised = np.zeros(n)
    for idx in GROUPS.values():
        groups_raised += raised[:, idx].any(axis=1)

    neighbours_raised = raised[rows[:, None], nb].sum(axis=1)

    entropy = -(share * np.log(share + EPS)).sum(axis=1) / np.log(E.shape[1])

    jump = max_jump(X)[rows, top] / baseline["jump_median"][top]
    flat = flat_fraction(X)[rows, top] - baseline["flat_median"][top]
    spread = X.std(axis=1)[rows, top] / baseline["std_median"][top]
    d = np.diff(X[rows, :, top], axis=1)
    jump_concentration = np.abs(d).max(axis=1) / (np.abs(d).sum(axis=1) + EPS)

    log_activity = np.log10(X.std(axis=1) / baseline["std_median"] + EPS)
    nb_act = np.where(exclude[nb], np.nan, log_activity[rows[:, None], nb])
    nb_act[np.isnan(nb_act).all(axis=1)] = 0.0
    peer_activity = np.nanmedian(nb_act, axis=1)
    top_vs_peers = log_activity[rows, top] - peer_activity

    cross = baseline["cross_neighbours"][top]
    safe = np.where(cross >= 0, cross, 0)
    has = (cross >= 0) & ~exclude[safe]

    any_cross = has.any(axis=1)
    act = np.where(has, log_activity[rows[:, None], safe], np.nan)
    act[~any_cross] = 0.0
    cross_activity = np.nanmedian(act, axis=1)

    if X_ref is None:
        X_ref = np.full_like(X, np.nan)
    shift = np.abs(X.mean(axis=1) - X_ref.mean(axis=1)) / baseline["level_change_p95"]
    shift = np.where(has, shift[rows[:, None], safe], np.nan)
    shift[~any_cross] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        biggest = np.nanmax(shift, axis=1)
    cross_level_shift = np.log10(np.nan_to_num(biggest, nan=1.0) + EPS)

    feats = pd.DataFrame({
        "log_total_error": np.log10(E.mean(axis=1) + EPS),
        "log_top_error_norm": np.log10(sorted_en[:, 0] + EPS),
        "top_vs_second": np.log10((sorted_en[:, 0] + EPS) / (sorted_en[:, 1] + EPS)),
        "top_share": share.max(axis=1),
        "error_entropy": entropy,
        "n_channels_raised": raised.sum(axis=1),
        "n_groups_raised": groups_raised,
        "neighbours_raised": neighbours_raised,
        "corr_break": corr_break,
        "log_jump_ratio": np.log10(jump + EPS),
        "jump_concentration": jump_concentration,
        "flat_excess": flat,
        "log_spread_ratio": np.log10(spread + EPS),
        "peer_activity": peer_activity,
        "top_vs_peers": top_vs_peers,
        "cross_activity": cross_activity,
        "cross_level_shift": cross_level_shift,
    })
    return feats, top, En


FEATURE_COLUMNS = [
    "log_total_error", "log_top_error_norm", "top_vs_second", "top_share",
    "error_entropy", "n_channels_raised", "n_groups_raised", "neighbours_raised",
    "corr_break", "log_jump_ratio", "jump_concentration", "flat_excess",
    "log_spread_ratio", "peer_activity", "top_vs_peers",
    "cross_activity", "cross_level_shift",
]
