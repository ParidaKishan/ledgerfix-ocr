# ledgerfix-ocr

Fixing OCR mistakes in budget tables using the fact that the tables have to add up.

Each row of a capital budget table adds up to its 5-year total, and each column adds up to the page total. So if OCR misreads one number, exactly one row and one column stop balancing, and the cell where they cross is the bad one. Basically parity bits.

## where it came from

At my co-op I built pipelines pulling budget numbers out of PDFs (with an OCR fallback for rotated pages and weird fonts), plus reconciliation checks. The checks could tell me a table didn't add up, but not which number was wrong. This is me trying that follow-up on synthetic data.

## how

1. generate 80 pages of fake budget tables, render them as bad scans (rotated, skewed, blurry, noisy, JPEG, 5 fonts)
2. real Tesseract OCR (orientation fix, deskew, digit whitelist, 1-D k-means to assign numbers to columns)
3. **noisy channel**: learns how Tesseract misreads digits (1->4 is the big one, then 0->9, 0->8, and dropped zeros)
4. **error detector**: gradient boosting on OCR confidence + whether the cell's row/column balance + how plausible the fix is
5. **repair**: blanks start as 0, then only apply a fix if it balances the cell's row AND column
6. whatever still doesn't balance goes to a review list sorted by the detector

## results (30 test pages, 2,340 cells)

| | |
|---|---|
| raw OCR cell errors | 10.8% |
| after repair | 7.8% |
| certified fixes correct | 14/14 |
| cells auto-verified | 46%, 0 wrong |
| detector PR-AUC | 0.89 (OCR confidence alone: 0.63) |
| cells to check to catch 95% of what's left | 22% (vs 100%) |

## stuff I tried that didn't work
- fixes that balance only one equation: fixed more cells but only ~60% right, so I dropped them
- a plausible misread alone isn't enough evidence; the detector's probability is what tips it

## limits
synthetic tables with one layout; two errors that cancel out can't be caught; the repair is greedy.

## run

```
pip install -r requirements.txt
python scripts/evaluate.py
python -m unittest discover tests      # OCR test only runs if tesseract is installed
```

OCR output is cached in `data/ocr/`, so you don't need Tesseract unless you rebuild with `scripts/build_dataset.py`.

## paper

wrote up the method and results as a short paper: [docs/paper.pdf](docs/paper.pdf)
