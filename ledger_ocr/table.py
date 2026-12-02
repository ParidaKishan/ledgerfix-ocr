# ocr json -> 13x6 grid, and (for eval only) one row per cell with the truth next to it
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .generate import COLUMNS, ROWS_PER_PAGE

N_ROWS, N_COLS = ROWS_PER_PAGE + 1, len(COLUMNS)


def load_ocr(path):
    return json.loads(Path(path).read_text())


# 12 projects + PAGE TOTAL or the page goes to manual review
def to_grid(ocr):
    rows = ocr["rows"]
    if len(rows) != N_ROWS or not re.search(r"TOT|PAG", rows[-1]["label"]):
        return None
    texts = [r["texts"] for r in rows]
    confs = [r["confs"] for r in rows]
    return texts, confs


# not used anymore - was for matching ocr rows to truth by project id before
# I switched to requiring exactly 13 rows. leaving it for now
def label_similarity(a, b):
    norm = lambda s: re.sub(r"[^A-Z0-9]", "", s.upper())
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def cells_frame(truth, ocr_dir, pages):
    records, unusable = [], []
    for page in pages:
        grid = to_grid(load_ocr(Path(ocr_dir) / f"page_{page:03d}.json"))
        if grid is None:
            unusable.append(page)
            continue
        texts, confs = grid
        t = truth[truth.page == page].sort_values("row")
        for i, (_, tr) in enumerate(t.iterrows()):
            for j, col in enumerate(COLUMNS):
                records.append({"page": page, "row": i, "col": j, "text": texts[i][j],
                                "conf": confs[i][j], "true": int(tr[col])})
    df = pd.DataFrame(records)
    if len(df):
        # pandas turns None into NaN, force it back so the channel model sees None
        df["text"] = df["text"].map(lambda s: s if isinstance(s, str) and s else None).astype(object)
        df["value"] = df["text"].map(lambda s: float(s) if s else np.nan)
        df["wrong"] = df["value"] != df["true"]
    return df, unusable
