#!/usr/bin/env python3
"""Render PDF pages to PNG for visual inspection, with an optional greyscale set and a contact sheet.

    python render_pages.py WORKSPACE/latex/main.pdf --out WORKSPACE/build/pages [--gray] [--dpi 110] [--pages 1-4]

Outputs page_01.png ... (A4 at 110 dpi is 909 x 1286 px: close to reading size on screen), gray/page_01.png ...
when --gray is set, and contact_sheet.png with every page as a thumbnail. Then LOOK at the pages: open each PNG
and judge it against review_protocol.md Part C. Use --dpi 200 --pages N to examine one page closely.
"""
import argparse
from pathlib import Path

import pymupdf
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--gray", action="store_true")
    ap.add_argument("--pages", default="")
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    if a.pages:
        lo, _, hi = a.pages.partition("-")
        idx = range(int(lo) - 1, min(int(hi or lo), doc.page_count))
    else:
        idx = range(doc.page_count)
    a.out.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for i in idx:
        pix = doc[i].get_pixmap(dpi=a.dpi, alpha=False)
        p = a.out / f"page_{i + 1:02d}.png"
        pix.save(p)
        img = Image.open(p)
        if a.gray:
            (a.out / "gray").mkdir(exist_ok=True)
            img.convert("L").save(a.out / "gray" / f"page_{i + 1:02d}.png")
        t = img.copy()
        t.thumbnail((420, 600))
        thumbs.append(t)
    cols = min(4, len(thumbs))
    rows = -(-len(thumbs) // cols)
    w, h = thumbs[0].size
    sheet = Image.new("RGB", (cols * (w + 12) + 12, rows * (h + 12) + 12), "#888888")
    for k, t in enumerate(thumbs):
        sheet.paste(t, (12 + (k % cols) * (w + 12), 12 + (k // cols) * (h + 12)))
    sheet.save(a.out / "contact_sheet.png")
    print(f"rendered {len(thumbs)} pages at {a.dpi} dpi to {a.out}/ (contact_sheet.png"
          f"{', gray/' if a.gray else ''}). Now read every page image.")


if __name__ == "__main__":
    main()
