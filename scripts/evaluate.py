# train channel + detector on pages 0-49, then repair/triage pages 50-79 and score it
# -> results/evaluation.md, metrics.json, review_curve.png
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")  # sklearn feature name spam

from ledger_ocr.channel import NoisyChannel  # noqa: E402
from ledger_ocr.detector import ErrorDetector, features_for_cells, grid_from_cells  # noqa: E402
from ledger_ocr.repair import repair_page, verified_mask  # noqa: E402
from ledger_ocr.table import cells_frame  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "results"
TRAIN, TEST = range(0, 50), range(50, 80)
OUT.mkdir(exist_ok=True)


def share_to_check(scores, err, target=0.95):
    # review cells in this order -> what fraction until we've caught `target` of the errors
    order = np.argsort(-scores, kind="stable")
    caught = np.cumsum(err[order])
    return (np.searchsorted(caught, target * err.sum()) + 1) / len(err)


truth = pd.read_csv(DATA / "truth.csv")
train, _ = cells_frame(truth, DATA / "ocr", TRAIN)
test, unusable = cells_frame(truth, DATA / "ocr", TEST)

ch = NoisyChannel().fit(zip(train["true"].astype(str), train["text"]))
det = ErrorDetector().fit(features_for_cells(train, ch))
test = features_for_cells(test, ch)
test["p_wrong"] = det.predict_proba(test)

raw_wrong = left_wrong = reconciled = 0
edits, rows = [], []
for page, cells in test.groupby("page"):
    v, texts, _ = grid_from_cells(cells)
    p, t = np.zeros((13, 6)), np.zeros((13, 6))
    for r in cells.itertuples():
        p[r.row, r.col], t[r.row, r.col] = r.p_wrong, r.true
    fixed, log = repair_page(v, texts, p, ch)
    ok = verified_mask(fixed)
    reconciled += bool(ok.all())
    raw_wrong += int((v != t).sum())
    left_wrong += int((fixed != t).sum())
    edits += [{"kind": kind, "correct": new == t[i, j]} for i, j, _, new, kind in log]
    rows += [{"verified": ok[r.row, r.col], "err": fixed[r.row, r.col] != r.true,
              "p_wrong": r.p_wrong, "conf": r.conf} for r in cells.itertuples()]

rows, edits = pd.DataFrame(rows), pd.DataFrame(edits)
n = len(rows)
queue = rows[~rows.verified]
err = queue["err"].to_numpy()
frac = len(queue) / n
rng = np.random.default_rng(0)
effort = {"Error detector (ours)": share_to_check(queue["p_wrong"].to_numpy(), err) * frac,
          "OCR confidence only": share_to_check(-queue["conf"].to_numpy(), err) * frac,
          "Random order": share_to_check(rng.random(len(queue)), err) * frac}

y = test["wrong"].astype(int)
ap_det, ap_conf = average_precision_score(y, test["p_wrong"]), average_precision_score(y, -test["conf"])
cert = edits[edits.kind == "certified-fix"]
blank = edits[edits.kind == "blank-as-zero"]
ver = rows[rows.verified]

md = f"""# results on held out pages

pages {TEST.start}-{TEST.stop - 1}, {test.page.nunique()} usable ({len(unusable)} unreadable -> manual review), {n:,} cells

| | |
|---|---|
| raw OCR cell errors | {raw_wrong / n:.1%} ({raw_wrong}) |
| after repair | {left_wrong / n:.1%} ({left_wrong}) |
| errors fixed automatically | {(raw_wrong - left_wrong) / raw_wrong:.0%} |
| certified fixes / correct | {len(cert)} / {int(cert.correct.sum())} |
| blanks filled as 0 / correct | {len(blank)} / {int(blank.correct.sum())} |
| cells auto-verified | {len(ver) / n:.0%} |
| errors in verified cells | {int(ver.err.sum())} |
| pages fully reconciled | {reconciled} of {test.page.nunique()} |

detector PR-AUC **{ap_det:.3f}** vs OCR confidence **{ap_conf:.3f}** (base rate {y.mean():.1%})

cells to check to catch 95% of the remaining errors:

| order | cells |
|---|---|
| check everything | 100% |
""" + "\n".join(f"| {k} | {v:.0%} |" for k, v in effort.items()) + "\n"
(OUT / "evaluation.md").write_text(md)
print(md)
(OUT / "metrics.json").write_text(json.dumps({
    "raw_error_rate": raw_wrong / n, "repaired_error_rate": left_wrong / n,
    "verified_share": len(ver) / n, "verified_errors": int(ver.err.sum()),
    "pr_auc_detector": ap_det, "pr_auc_ocr_conf": ap_conf, "review_effort_95": effort}, indent=1))
print("top confusions:", ch.top_confusions(6))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit()
plt.figure(figsize=(7, 4.5))
for name, sc in [("Error detector (ours)", queue["p_wrong"].to_numpy()),
                 ("OCR confidence only", -queue["conf"].to_numpy()),
                 ("Random order", rng.random(len(queue)))]:
    caught = np.cumsum(err[np.argsort(-sc, kind="stable")]) / err.sum()
    plt.plot((np.arange(len(queue)) + 1) / n * 100, caught * 100, label=name)
plt.xlabel("% of all cells reviewed (verified cells skipped)")
plt.ylabel("% of remaining errors caught")
plt.title("review effort after repair")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "review_curve.png", dpi=120)
