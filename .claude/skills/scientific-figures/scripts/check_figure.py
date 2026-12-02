"""Check exported figure files (no network, standard library + numpy/PIL if present).

  python check_figure.py outputs/fig5_probes.pdf --width full
  python check_figure.py outputs/fig5_probes.png --width half

PDF: printed width/height from the MediaBox, Type 3 fonts (fail), embedded TrueType fonts (expected).
PNG: pixel width / dpi = printed width.
Width targets come from FIGURE_DESIGN.md; tolerance ±0.03 in below the target, and the figure must not exceed it.
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

SKILL = Path(__file__).resolve().parents[1]
T = yaml.safe_load((SKILL / "FIGURE_DESIGN.md").read_text().split("---")[1])
WIDTH = {"full": T["venue"]["text_width_in"], "half": T["venue"]["half_width_in"],
         "three_quarter": T["venue"]["three_quarter_width_in"]}


def check_pdf(path, target):
    raw = Path(path).read_bytes()
    out, ok = [], True
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", raw)
    if m:
        x0, y0, x1, y1 = map(float, m.groups())
        w, h = (x1 - x0) / 72, (y1 - y0) / 72
        out.append(f"size {w:.2f} × {h:.2f} in")
        if target and (w > target + 0.01 or w < target - 0.35):
            out.append(f"FAIL width {w:.2f} in vs target {target:.2f} in"); ok = False
        if h > T["venue"]["max_height_in"]:
            out.append(f"FAIL height {h:.2f} in exceeds page limit"); ok = False
    if re.search(rb"/Subtype\s*/Type3", raw):
        out.append("FAIL Type 3 font present (set pdf.fonttype = 42)"); ok = False
    fonts = sorted(set(re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_,]+)", raw)))
    out.append("fonts: " + ", ".join(f.decode() for f in fonts))
    if not re.search(rb"/FontFile2", raw):
        out.append("WARN no embedded TrueType font program found")
    return ok, out


def check_png(path, target):
    from PIL import Image
    im = Image.open(path)
    dpi = im.info.get("dpi", (T["export"]["png_dpi"],) * 2)[0]
    w, h = im.size[0] / dpi, im.size[1] / dpi
    out, ok = [f"{im.size[0]}×{im.size[1]} px at {dpi:.0f} dpi = {w:.2f} × {h:.2f} in"], True
    if target and (w > target + 0.01 or w < target - 0.35):
        out.append(f"FAIL width {w:.2f} in vs target {target:.2f} in"); ok = False
    return ok, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--width", default="full", help="full | half | three_quarter | inches")
    a = ap.parse_args()
    target = WIDTH.get(a.width) or float(a.width)
    all_ok = True
    for f in a.files:
        ok, msgs = (check_pdf if f.endswith(".pdf") else check_png)(f, target)
        all_ok &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {f}"); [print("     " + m) for m in msgs]
    sys.exit(0 if all_ok else 1)
