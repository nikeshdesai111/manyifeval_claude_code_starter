"""Audit a categorical palette for print and colour-vision robustness (numpy only, no network).

Reports, for every pair of colours: CIEDE2000 colour difference under normal vision and under simulated protanopia,
deuteranopia and tritanopia (Machado et al. 2009, severity 1.0), plus CIELAB lightness L* (what survives grayscale) and
WCAG contrast against white. Heuristic thresholds (not standards): ΔE00 ≥ 20 distinct as small markers, 10–20 usable
with a second cue (marker/line style), < 10 confusable; ΔL* ≥ 15 separable in grayscale.

  python palette_audit.py "#2563EB" "#0E9F8E" "#7C3AED" --names Llama Gemma-2B Gemma-9B
"""
import argparse
import itertools
import numpy as np

MACHADO = {  # severity 1.0, linear RGB
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def delin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(rgb):
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = M @ lin(rgb) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def de2000(l1, l2):
    L1, a1, b1 = l1; L2, a2, b2 = l2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dL, dC = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = dh - 360 if dh > 180 else dh + 360 if dh < -180 else dh
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lb, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hb = (h1p + h2p) / 2 if abs(h1p - h2p) <= 180 else (h1p + h2p + 360) / 2
    T = 1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb)) + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63))
    SL = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2); SC = 1 + 0.045 * Cbp; SH = 1 + 0.015 * Cbp * T
    RT = -2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7)) * np.sin(np.radians(60 * np.exp(-((hb - 275) / 25) ** 2)))
    return float(np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH)))


def contrast_white(rgb):
    L = float(np.dot([0.2126, 0.7152, 0.0722], lin(rgb)))
    return 1.05 / (L + 0.05)


def audit(colors, names):
    rgb = [hex2rgb(c) for c in colors]
    rows = []
    print(f"{'colour':10s} {'hex':8s} {'L*':>5s} {'contrast/white':>15s}")
    for n, c, r in zip(names, colors, rgb):
        print(f"{n:10s} {c:8s} {lab(r)[0]:5.1f} {contrast_white(r):15.2f}")
    print(f"\n{'pair':22s} {'ΔE00 normal':>11s} {'protan':>7s} {'deutan':>7s} {'tritan':>7s} {'ΔL*':>5s}")
    worst = 1e9
    for (i, j) in itertools.combinations(range(len(colors)), 2):
        d = {"normal": de2000(lab(rgb[i]), lab(rgb[j]))}
        for k, M in MACHADO.items():
            si, sj = delin(M @ lin(rgb[i])), delin(M @ lin(rgb[j]))
            d[k] = de2000(lab(si), lab(sj))
        dl = abs(lab(rgb[i])[0] - lab(rgb[j])[0])
        worst = min(worst, min(d.values()))
        print(f"{names[i] + ' vs ' + names[j]:22s} {d['normal']:11.1f} {d['protan']:7.1f} {d['deutan']:7.1f} {d['tritan']:7.1f} {dl:5.1f}")
        rows.append((names[i], names[j], d, dl))
    print(f"\nworst pairwise ΔE00 across all vision types: {worst:.1f}  ({'distinct' if worst >= 20 else 'needs a second cue' if worst >= 10 else 'confusable'})")
    return rows, worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("colors", nargs="+")
    ap.add_argument("--names", nargs="+")
    a = ap.parse_args()
    audit(a.colors, a.names or a.colors)
