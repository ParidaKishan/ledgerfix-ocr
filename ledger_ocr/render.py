# draws each page and then makes it look like a bad scan:
# low res, skew, 1/4 of pages rotated 90deg, blur, noise, jpeg
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .generate import COLUMNS

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf",
    "/usr/share/fonts/truetype/google-fonts/ofl/anonymouspro/AnonymousPro-Regular.ttf",
    # windows fallbacks so it runs on my laptop too
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/calibri.ttf",
]


def available_fonts():
    return [f for f in FONT_CANDIDATES if Path(f).exists()]


def render_page(page_df, rng, fonts):
    font_path = fonts[rng.integers(len(fonts))]
    font = ImageFont.truetype(font_path, 22)
    img = Image.new("L", (1250, 70 + 42 * (len(page_df) + 2)), 255)
    draw = ImageDraw.Draw(img)
    x_cols = [40, 280, 430, 580, 730, 880, 1050]
    header = ["PROJECT"] + COLUMNS
    for x, text in zip(x_cols, header):
        draw.text((x, 30), text, font=font, fill=0)
    for i, (_, r) in enumerate(page_df.iterrows()):
        y = 80 + 42 * i
        draw.text((x_cols[0], y), r["project"], font=font, fill=0)
        for x, col in zip(x_cols[1:], COLUMNS):
            text = f"{int(r[col]):,}"
            w = draw.textlength(text, font=font)
            draw.text((x + 130 - w, y), text, font=font, fill=0)  # right align

    meta = {"font": Path(font_path).stem}
    # first try had scale 0.45 + heavy blur -> tesseract read basically nothing. toned it down
    scale = rng.uniform(0.6, 0.95)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
    skew = rng.uniform(-1.5, 1.5)
    img = img.rotate(skew, expand=True, fillcolor=255)
    meta["skew"] = round(skew, 2)
    meta["rotated"] = bool(rng.random() < 0.25)
    if meta["rotated"]:
        img = img.rotate(90, expand=True, fillcolor=255)
    blur = rng.uniform(0, 0.7)
    img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, dtype=float) + rng.normal(0, rng.uniform(5, 18), (img.height, img.width))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(rng.integers(35, 80)))
    meta.update(scale=round(scale, 2), blur=round(blur, 2))
    return Image.open(io.BytesIO(buf.getvalue())), meta


def render_all(truth, out_dir, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng, fonts = np.random.default_rng(seed), available_fonts()
    if not fonts:
        raise RuntimeError("no fonts found, add a .ttf to FONT_CANDIDATES")
    metas = []
    for page, page_df in truth.groupby("page"):
        img, meta = render_page(page_df, rng, fonts)
        img.save(out_dir / f"page_{page:03d}.png")
        metas.append({"page": page, **meta})
    return metas
