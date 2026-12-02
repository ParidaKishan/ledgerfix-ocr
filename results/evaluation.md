# results on held out pages

pages 50-79, 30 usable (0 unreadable -> manual review), 2,340 cells

| | |
|---|---|
| raw OCR cell errors | 10.8% (252) |
| after repair | 7.8% (182) |
| errors fixed automatically | 28% |
| certified fixes / correct | 14 / 14 |
| blanks filled as 0 / correct | 79 / 56 |
| cells auto-verified | 46% |
| errors in verified cells | 0 |
| pages fully reconciled | 9 of 30 |

detector PR-AUC **0.892** vs OCR confidence **0.630** (base rate 10.8%)

cells to check to catch 95% of the remaining errors:

| order | cells |
|---|---|
| check everything | 100% |
| Error detector (ours) | 22% |
| OCR confidence only | 28% |
| Random order | 50% |
