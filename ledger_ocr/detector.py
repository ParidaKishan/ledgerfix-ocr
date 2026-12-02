# GBM that predicts which cells OCR got wrong. ranks the review queue
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import checks

CONFUSABLE = "014689"


def grid_from_cells(cells):
    v = np.full((13, 6), np.nan)
    texts = [[None] * 6 for _ in range(13)]
    confs = np.zeros((13, 6))
    for r in cells.itertuples():
        v[r.row, r.col] = r.value
        texts[r.row][r.col] = r.text if isinstance(r.text, str) else None
        confs[r.row, r.col] = r.conf
    return v, texts, confs


def page_features(v, texts, confs, channel):
    rr, cr = checks.row_residuals(v), checks.col_residuals(v)
    n_bad_rows = int(np.sum(np.nan_to_num(rr, nan=1) != 0))
    n_bad_cols = int(np.sum(np.nan_to_num(cr, nan=1) != 0))
    feats = []
    for i in range(13):
        row_vals = v[i, :5]
        for j in range(6):
            text = texts[i][j]
            val = v[i, j]
            row_bad = not (rr[i] == 0)
            col_bad = not (cr[j] == 0)
            implied_r = checks.implied_by_row(v, i, j)
            implied_c = checks.implied_by_col(v, i, j)
            agree = (not np.isnan(implied_r)) and implied_r == implied_c and implied_r != val
            plaus = -30.0
            for cand in (implied_r, implied_c):
                if not np.isnan(cand) and cand >= 0 and cand != val:
                    plaus = max(plaus, channel.log_prob(str(int(cand)), text) - (
                        channel.log_prob(text, text) if text else 0))
            med = np.nanmedian(row_vals) if np.any(~np.isnan(row_vals)) else np.nan
            feats.append({
                "row": i, "col": j,
                "conf": confs[i, j],
                "missing": int(text is None),
                "n_digits": len(text) if text else 0,
                **{f"has_{d}": (text.count(d) if text else 0) for d in CONFUSABLE},
                "log_value": math.log10(val + 1) if not np.isnan(val) else -1,
                "log_ratio_to_row_median": (math.log10((val + 1) / (med + 1))
                                            if not (np.isnan(val) or np.isnan(med)) else 0),
                "row_bad": int(row_bad), "col_bad": int(col_bad),
                "both_bad": int(row_bad and col_bad),
                "row_and_col_agree_on_fix": int(agree),
                "fix_plausibility": plaus,
                "page_bad_rows": n_bad_rows, "page_bad_cols": n_bad_cols,
                "is_total_row": int(i == 12), "is_total_col": int(j == 5),
            })
    return pd.DataFrame(feats)


def features_for_cells(cells, channel):
    frames = []
    for page, page_cells in cells.groupby("page"):
        v, texts, confs = grid_from_cells(page_cells)
        f = page_features(v, texts, confs, channel)
        f.insert(0, "page", page)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    return cells.merge(feats, on=["page", "row", "col"], suffixes=("", "_f"))


class ErrorDetector:
    def __init__(self, seed=0):
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    max_leaf_nodes=15, random_state=seed)

    @staticmethod
    def columns(df):
        skip = {"page", "row", "col", "text", "true", "value", "wrong", "conf_f"}
        return [c for c in df.columns if c not in skip]

    def fit(self, df):
        self.cols = self.columns(df)
        self.model.fit(df[self.cols], df["wrong"].astype(int))
        return self

    def predict_proba(self, df):
        return self.model.predict_proba(df[self.cols])[:, 1]
