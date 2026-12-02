# constraint repair. rows sum to TOTAL, columns sum to PAGE TOTAL, so a wrong cell
# breaks its row + its column -> basically parity bits
import math

import numpy as np

from . import checks


def _gain(channel, text, current, candidate, p_wrong):
    p_wrong = min(max(p_wrong, 1e-4), 1 - 1e-4)
    stay = channel.log_prob(str(int(current)), text) + math.log(1 - p_wrong)
    move = channel.log_prob(str(int(candidate)), text) + math.log(p_wrong)
    return move - stay


# only "certified" fixes: the new value has to balance the cell's row AND column.
# tried allowing row-only fixes too - fixed more cells but only ~60% were right. not worth it
def repair_page(v, texts, p_wrong, channel, max_edits=40):
    v = v.copy()
    edits = [(int(i), int(j), None, 0.0, "blank-as-zero") for i, j in zip(*np.where(np.isnan(v)))]
    v[np.isnan(v)] = 0.0
    for _ in range(max_edits):
        rr, cr = checks.row_residuals(v), checks.col_residuals(v)
        best = None
        for axis, residuals in (("row", rr), ("col", cr)):
            implied = checks.implied_by_row if axis == "row" else checks.implied_by_col
            for k in np.flatnonzero(residuals != 0):
                cells = [(k, j) for j in range(6)] if axis == "row" else [(i, k) for i in range(13)]
                for i, j in cells:
                    cand = implied(v, i, j)
                    if cand < 0 or cand == v[i, j]:
                        continue
                    trial = v.copy()
                    trial[i, j] = cand
                    if checks.row_residuals(trial)[i] != 0 or checks.col_residuals(trial)[j] != 0:
                        continue                      # not certified
                    score = _gain(channel, texts[i][j], v[i, j], cand, p_wrong[i, j])
                    if score > 0 and (best is None or score > best[0]):
                        best = (score, i, j, cand)
        if best is None:
            break
        _, i, j, cand = best
        edits.append((int(i), int(j), float(v[i, j]), float(cand), "certified-fix"))
        v[i, j] = cand
    return v, edits


def verified_mask(v):
    rr, cr = checks.row_residuals(v), checks.col_residuals(v)
    return (rr[:, None] == 0) & (cr[None, :] == 0)
