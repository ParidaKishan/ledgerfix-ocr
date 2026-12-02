import shutil
import unittest

import numpy as np

from ledger_ocr import checks
from ledger_ocr.channel import NoisyChannel, align
from ledger_ocr.generate import COLUMNS, make_pages
from ledger_ocr.repair import repair_page, verified_mask


def clean_grid(seed=0):
    page = make_pages(1, seed=seed)
    return page[COLUMNS].to_numpy(dtype=float).copy()


def trained_channel():
    rng = np.random.default_rng(0)
    pairs = []
    for value in rng.integers(0, 20000, 3000):
        true = str(value)
        obs = "".join("4" if ch == "1" and rng.random() < 0.15 else ch for ch in true)
        pairs.append((true, obs))
    pairs += [("0", None)] * 30 + [("0", "0")] * 60
    return NoisyChannel().fit(pairs)


class TestChecks(unittest.TestCase):
    def test_clean_page(self):
        v = clean_grid()
        self.assertTrue(np.all(checks.row_residuals(v) == 0))
        self.assertTrue(np.all(checks.col_residuals(v) == 0))

    def test_implied_values(self):
        v = clean_grid()
        for i, j in [(3, 2), (12, 4), (5, 5), (12, 5)]:
            truth = v[i, j]
            v2 = v.copy()
            v2[i, j] = truth + 999
            self.assertEqual(checks.implied_by_row(v2, i, j), truth)
            self.assertEqual(checks.implied_by_col(v2, i, j), truth)


class TestChannel(unittest.TestCase):
    def test_align(self):
        self.assertEqual([op for op, _, _ in align("1766", "4766")], ["sub", "match", "match", "match"])
        self.assertIn("del", [op for op, _, _ in align("1811", "181")])

    def test_common_misreads_score_higher(self):
        ch = trained_channel()
        self.assertGreater(ch.log_prob("1766", "4766"), ch.log_prob("1766", "9766"))
        self.assertGreater(ch.log_prob("0", None), ch.log_prob("1234", None))


class TestRepair(unittest.TestCase):
    def setUp(self):
        self.channel = trained_channel()
        self.v = clean_grid(seed=3)
        self.texts = [[str(int(x)) for x in row] for row in self.v]
        self.p = np.full((13, 6), 0.1)

    def corrupt(self, i, j, text):
        self.texts[i][j] = text
        self.v[i, j] = float(text) if text else np.nan

    def test_fixes_single_misread(self):
        truth = self.v.copy()
        cell = next((i, j) for i in range(12) for j in range(5) if str(int(truth[i, j])).startswith("1"))
        self.corrupt(*cell, "4" + self.texts[cell[0]][cell[1]][1:])
        # the trained detector gives ~0.95 to a cell whose row and column both fail and agree
        # on the same correction
        self.p[cell] = 0.95
        repaired, edits = repair_page(self.v, self.texts, self.p, self.channel)
        np.testing.assert_array_equal(repaired, truth)
        self.assertTrue(verified_mask(repaired).all())

    def test_dropped_zero(self):
        truth = self.v.copy()
        self.v[0, 0], truth[0, 0] = 0.0, 0.0
        truth[0, 5] = truth[0, :5].sum()
        truth[12] = truth[:12].sum(axis=0)
        self.v = truth.copy()
        self.texts = [[str(int(x)) for x in row] for row in truth]
        self.corrupt(0, 0, None)
        repaired, _ = repair_page(self.v, self.texts, self.p, self.channel)
        np.testing.assert_array_equal(repaired, truth)

    def test_unfixable_errors_not_verified(self):
        truth = self.v.copy()
        self.corrupt(2, 1, "99999")  # nothing plausible maps to these
        self.corrupt(2, 3, "88888")
        repaired, _ = repair_page(self.v, self.texts, self.p, self.channel)
        ok = verified_mask(repaired)
        self.assertTrue(np.all(repaired[ok] == truth[ok]))
        self.assertFalse(ok[2, 1] or ok[2, 3])


@unittest.skipUnless(shutil.which("tesseract"), "Tesseract not installed")
class TestOcr(unittest.TestCase):
    def test_render_then_ocr(self):
        import tempfile
        from pathlib import Path

        from PIL import Image

        from ledger_ocr.ocr import ocr_page
        from ledger_ocr.render import render_all
        truth = make_pages(1, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            render_all(truth, tmp, seed=11)
            rows, _ = ocr_page(Image.open(Path(tmp) / "page_000.png"))
        self.assertGreaterEqual(len(rows), 10)


if __name__ == "__main__":
    unittest.main()
