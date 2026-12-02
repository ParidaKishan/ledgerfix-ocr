# row / column checks. rows 0-11 = projects, row 12 = PAGE TOTAL, col 5 = TOTAL
import numpy as np

YEAR_COLS = slice(0, 5)
TOTAL_COL = 5
TOTAL_ROW = 12


def row_residuals(v):
    return v[:, YEAR_COLS].sum(axis=1) - v[:, TOTAL_COL]


def col_residuals(v):
    return v[:TOTAL_ROW].sum(axis=0) - v[TOTAL_ROW]


def implied_by_row(v, i, j):
    others = np.delete(v[i, YEAR_COLS], j) if j < TOTAL_COL else None
    if j < TOTAL_COL:
        return v[i, TOTAL_COL] - others.sum()
    return v[i, YEAR_COLS].sum()


def implied_by_col(v, i, j):
    if i < TOTAL_ROW:
        return v[TOTAL_ROW, j] - (v[:TOTAL_ROW, j].sum() - v[i, j])
    return v[:TOTAL_ROW, j].sum()
