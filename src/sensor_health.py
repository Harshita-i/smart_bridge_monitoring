import numpy as np

from features import CHANNEL_GROUP, GROUPS, flat_fraction

FROZEN_FRACTION = 0.5
BLOCK = 16
MIN_DISTINCT = 8
ANCHOR_EVERY = 8
MIN_LAG = 20
MIN_REPEATS = 2
HISTORY_S = 3600
SAMPLE_RATE = 200


class SensorHealth:

    def __init__(self, baseline):
        n = len(CHANNEL_GROUP)
        env = list(GROUPS).index("environment")
        self.checked = (CHANNEL_GROUP != env) & (baseline["flat_max"] < FROZEN_FRACTION / 2)
        self.n_channels = n
        self.reset()

    def reset(self):
        self.history = [dict() for _ in range(self.n_channels)]
        self.samples_seen = 0

    def check(self, window, skip=None):
        L, C = window.shape
        use = self.checked.copy()
        if skip is not None:
            use &= ~skip

        frozen = (flat_fraction(window[None])[0] >= FROZEN_FRACTION) & use

        w = np.ascontiguousarray(window, dtype=np.float32)
        bits = w.view(np.uint32).astype(np.uint64)
        key = (bits[:-1] * 2654435761 + bits[1:]) & 0xFFFFFFFF
        anchor = key % ANCHOR_EVERY == 0
        anchor[L - BLOCK + 1:] = False

        repeats = np.zeros(C, dtype=int)
        oldest = self.samples_seen - HISTORY_S * SAMPLE_RATE
        for c in np.flatnonzero(use):
            col = w[:, c]
            hist = self.history[c]
            for i in np.flatnonzero(anchor[:, c]):
                piece = col[i:i + BLOCK]
                if len(np.unique(piece)) < MIN_DISTINCT:
                    continue
                k = piece.tobytes()
                pos = self.samples_seen + i
                seen = hist.get(k)
                if seen is not None and oldest <= seen <= pos - MIN_LAG:
                    repeats[c] += 1
                hist[k] = pos

        if self.samples_seen % (600 * SAMPLE_RATE) == 0 and self.samples_seen:
            for c in range(C):
                self.history[c] = {k: p for k, p in self.history[c].items() if p >= oldest}

        self.samples_seen += L
        return frozen, repeats >= MIN_REPEATS
