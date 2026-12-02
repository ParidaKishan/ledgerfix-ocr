# noisy channel for OCR digits, same idea as a spell checker:
# P(what OCR printed | real value). learned from training pages.
# biggest ones on our scans: 1->4 by far, then 0->9, 0->8, and zeros just disappearing
import math
from collections import Counter

DIGITS = "0123456789"


# plain levenshtein w/ backtrace
def align(true, obs):
    n, m = len(true), len(obs)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (true[i - 1] != obs[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (true[i - 1] != obs[j - 1]):
            ops.append(("match" if true[i - 1] == obs[j - 1] else "sub", true[i - 1], obs[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", true[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, obs[j - 1]))
            j -= 1
    return ops[::-1]


class NoisyChannel:
    def __init__(self, smoothing=0.5):
        self.smoothing = smoothing
        self.sub = Counter()       # (true digit, observed digit) incl. matches
        self.dele = Counter()      # true digit dropped
        self.ins = Counter()       # stray observed digit
        self.true_chars = Counter()
        self.n_chars = 0
        self.missing = Counter()   # cell lost entirely, keyed by "zero"/"nonzero"
        self.cells = Counter()

    def fit(self, pairs):
        for true, obs in pairs:
            obs = obs if isinstance(obs, str) and obs else None
            kind = "zero" if true == "0" else "nonzero"
            self.cells[kind] += 1
            if obs is None:
                self.missing[kind] += 1
                continue
            for op, t, o in align(true, obs):
                if op in ("match", "sub"):
                    self.sub[(t, o)] += 1
                    self.true_chars[t] += 1
                elif op == "del":
                    self.dele[t] += 1
                    self.true_chars[t] += 1
                else:
                    self.ins[o] += 1
            self.n_chars += len(true)
        return self

    def _p_sub(self, t, o):
        s = self.smoothing
        return (self.sub[(t, o)] + (s * 20 if t == o else s)) / (self.true_chars[t] + s * 20 + s * 10)

    def _p_del(self, t):
        return (self.dele[t] + self.smoothing) / (self.true_chars[t] + self.smoothing * 30)

    def _p_ins(self, o):
        return (self.ins[o] + self.smoothing) / (self.n_chars + self.smoothing * 10)

    def log_prob(self, true, obs):
        obs = obs if isinstance(obs, str) and obs else None
        kind = "zero" if true == "0" else "nonzero"
        p_missing = (self.missing[kind] + 1) / (self.cells[kind] + 2)
        if obs is None:
            return math.log(p_missing)
        total = math.log(1 - p_missing)
        for op, t, o in align(true, obs):
            if op in ("match", "sub"):
                total += math.log(self._p_sub(t, o))
            elif op == "del":
                total += math.log(self._p_del(t))
            else:
                total += math.log(self._p_ins(o))
        return total

    def top_confusions(self, k=8):
        subs = [((t, o), n) for (t, o), n in self.sub.items() if t != o]
        return sorted(subs, key=lambda x: -x[1])[:k]
