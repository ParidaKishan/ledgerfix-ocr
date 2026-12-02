# generate truth -> render scans -> OCR every page (cached in data/ocr, safe to rerun)
# needs tesseract. you only need this if you want to rebuild the data from scratch
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from ledger_ocr.generate import make_pages  # noqa: E402
from ledger_ocr.render import render_all  # noqa: E402

DATA = ROOT / "data"

ap = argparse.ArgumentParser()
ap.add_argument("--pages", type=int, default=80)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--max-seconds", type=float, default=0)  # stop early, rerun to continue
args = ap.parse_args()

if not (DATA / "truth.csv").exists():
    truth = make_pages(args.pages, seed=args.seed)
    DATA.mkdir(exist_ok=True)
    truth.to_csv(DATA / "truth.csv", index=False)
    meta = render_all(truth, DATA / "pages", seed=args.seed)
    (DATA / "render_meta.json").write_text(json.dumps(meta, indent=1))
    print("rendered", args.pages, "pages")

from ledger_ocr.ocr import ocr_page  # noqa: E402  (imports pytesseract, so only when needed)

(DATA / "ocr").mkdir(exist_ok=True)
t0 = time.perf_counter()
for img in sorted((DATA / "pages").glob("page_*.png")):
    out = DATA / "ocr" / (img.stem + ".json")
    if out.exists():
        continue
    if args.max_seconds and time.perf_counter() - t0 > args.max_seconds:
        sys.exit("time limit, rerun to keep going")
    rows, meta = ocr_page(Image.open(img))
    out.write_text(json.dumps({"meta": meta, "rows": rows}))
    print(img.name, len(rows), "rows")
print("ocr done")
