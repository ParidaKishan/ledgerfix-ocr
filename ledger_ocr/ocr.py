# tesseract wrapper: fix orientation -> deskew -> OCR -> parse rows into 6 columns
# TODO: rows with a merged/split token still go to the wrong column sometimes
import re

import numpy as np
import pytesseract
from PIL import Image, ImageOps

WHITELIST = "0123456789,CPAGETOL- "
NUM = re.compile(r"^[\d,]+$")


def _mean_conf(img, config="--psm 6"):
    data = pytesseract.image_to_data(img, config=config, output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, t in zip(data["conf"], data["text"]) if t.strip() and float(c) >= 0]
    return np.mean(confs) if confs else 0.0


def fix_orientation(img):
    if img.height <= img.width:
        return img, 0
    try:
        osd = pytesseract.image_to_osd(img, config="--psm 0 -c min_characters_to_try=5")
        clockwise = int(re.search(r"Rotate: (\d+)", osd).group(1))
        angle = (360 - clockwise) % 360           # PIL rotates counter-clockwise
        if angle in (90, 270):
            return img.rotate(angle, expand=True, fillcolor=255), angle
    except (pytesseract.TesseractError, AttributeError):
        pass
    small = img.resize((img.width // 2, img.height // 2))
    best = max((90, 270), key=lambda a: _mean_conf(small.rotate(a, expand=True, fillcolor=255)))
    return img.rotate(best, expand=True, fillcolor=255), best


# small skew fix - pick the angle where the horizontal ink profile is sharpest
def deskew(img):
    gray = Image.fromarray(255 - np.asarray(img.convert("L")))

    def sharpness(angle):
        rotated = np.asarray(gray.rotate(angle, fillcolor=0), dtype=float)
        return np.var(rotated.sum(axis=1))

    best = max(np.arange(-2.0, 2.01, 0.25), key=sharpness)
    return img.rotate(best, expand=True, fillcolor=255), float(best)


# numbers are right aligned so cluster on the right edge (1d kmeans)
def _column_centres(right_edges, n_cols=6, iters=20):
    xs = np.sort(np.asarray(right_edges, dtype=float))
    centres = np.quantile(xs, (np.arange(n_cols) + 0.5) / n_cols)
    for _ in range(iters):
        labels = np.abs(xs[:, None] - centres[None, :]).argmin(axis=1)
        centres = np.array([xs[labels == k].mean() if np.any(labels == k) else centres[k]
                            for k in range(n_cols)])
    return np.sort(centres)


def ocr_page(img, n_cols=6):
    img = img.convert("L")
    img, orientation = fix_orientation(img)
    img, skew = deskew(img)
    img = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)   # Tesseract likes bigger text
    config = f"--psm 6 -c tessedit_char_whitelist={WHITELIST.replace(' ', '')}"
    data = pytesseract.image_to_data(img, config=config, output_type=pytesseract.Output.DICT)

    lines = {}
    for i, text in enumerate(data["text"]):
        if not text.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        right = data["left"][i] + data["width"][i]
        lines.setdefault(key, []).append((data["left"][i], right, text.strip(), float(data["conf"][i])))

    parsed = []
    for words in lines.values():
        words.sort()
        label = []
        numbers = []
        for left, right, text, conf in words:
            if NUM.match(text) and any(ch.isdigit() for ch in text) and (numbers or label):
                numbers.append((right, text, conf))
            elif not numbers:
                label.append(text)
        if numbers:
            parsed.append((" ".join(label), numbers))
    # header line ("PROJECT FY27 ...") has no project-like label; drop lines without one
    parsed = [(lab, nums) for lab, nums in parsed if re.search(r"\d{3}", lab) or "TOT" in lab or "PAG" in lab]
    edges = [r for _, nums in parsed for r, _, _ in nums]
    if len(edges) < n_cols:
        return [], {"orientation": orientation, "deskew": skew}
    centres = _column_centres(edges, n_cols)

    rows = []
    for label, nums in parsed:
        texts, confs = [None] * n_cols, [0.0] * n_cols
        for right, text, conf in nums:
            col = int(np.abs(centres - right).argmin())
            digits = text.replace(",", "")
            if digits and (texts[col] is None or conf > confs[col]):  # two tokens, one column: keep surer
                texts[col], confs[col] = digits, conf
        rows.append({"label": label, "texts": texts, "confs": confs})
    return rows, {"orientation": orientation, "deskew": skew}
