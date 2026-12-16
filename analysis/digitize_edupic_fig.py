#!/usr/bin/env python3
"""Digitize Figs 12 (EEPF) and 13 (IFEDF) of Donko et al., PSST 30, 095017 (2021).

Input is the raster figure `Fig12.jpg` or `Fig13.jpg` from the arXiv source archive of
arXiv:2103.09642v1 (https://arxiv.org/e-print/2103.09642). The figures are not
committed; only the digitized curves are (provenance: Supplementary Section S1 of [P1]).

Usage:
    python3 analysis/digitize_edupic_fig.py 12 <path/to/Fig12.jpg> [-o out.csv]
    python3 analysis/digitize_edupic_fig.py 13 <path/to/Fig13.jpg> [-o out.csv]
Default output: analysis/data/donko2021_fig12_eepf.csv, analysis/data/donko2021_fig13_ifedf.csv

Method:
  - axis frame and dotted gridlines are detected from dark pixels;
  - calibration: linear in eps [eV] and linear in the y value (log10 f for Fig. 12,
    F for Fig. 13), least-squares fit through frame and gridlines; residuals printed;
  - curve: coloured pixels per pixel column; the curve value is the centre (median row) of
    those pixels, and the half-spread of the coloured run is the uncertainty. The drawn
    line is ~5 px thick, so the centre is good to ~1 px where the curve is not steep.

Units: eps in eV. Fig. 12: f in eV^-3/2 (int f sqrt(eps) d(eps) = 1), stored as log10 f.
Fig. 13: F in eV^-1 (int F d(eps) = 1), stored linearly.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).parent / "data"

# Axis values at the frame edges and gridlines, read from the figure tick labels.
FIGS = {
    12: dict(colour="blue", x_frame=(0.0, 50.0), x_grid=(10.0, 20.0, 30.0, 40.0),
             y_frame=(None, -9.0), y_grid=tuple(float(v) for v in range(0, -9, -1)),
             out=DATA / "donko2021_fig12_eepf.csv",
             what="Fig. 12 (EEPF at the discharge centre)",
             norm="Normalization int f sqrt(eps) d(eps) = 1.",
             ycol="log10 f [f in eV^-3/2] (centre of the drawn line)", yunit="decade",
             fmt="%.4f"),
    # frame bottom is 0, top 0.035; gridline at 0 coincides with the frame
    13: dict(colour="red", x_frame=(0.0, 130.0), x_grid=(20.0, 40.0, 60.0, 80.0, 100.0, 120.0),
             y_frame=(0.035, 0.0), y_grid=(0.030, 0.025, 0.020, 0.015, 0.010, 0.005),
             out=DATA / "donko2021_fig13_ifedf.csv",
             what="Fig. 13 (IFEDF of Ar+ at the powered electrode)",
             norm="Normalization int F d(eps) = 1.",
             ycol="F [eV^-1] (centre of the drawn line)", yunit="eV^-1", fmt="%.6f"),
}


def runs(idx):
    """Centres of runs of consecutive integers in idx."""
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    return [g.mean() for g in groups]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fig", type=int, choices=sorted(FIGS))
    ap.add_argument("image", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()
    cfg = FIGS[args.fig]
    out_path = args.out or cfg["out"]

    a = np.asarray(Image.open(args.image).convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dark = (r + g + b) < 300
    if cfg["colour"] == "blue":
        line = (b > 150) & (r < 100) & (g < 100)
    else:
        line = (r > 150) & (g < 100) & (b < 100)
    H, W = dark.shape

    # frame: rows / columns that are dark over most of the plot
    fr = runs(np.nonzero(dark.sum(1) > 0.5 * W)[0])
    fc = runs(np.nonzero(dark.sum(0) > 0.5 * H)[0])
    assert len(fr) == 2 and len(fc) == 2, (fr, fc)
    top, bot = fr
    left, right = fc
    i0, i1, j0, j1 = int(top) + 5, int(bot) - 5, int(left) + 5, int(right) - 5

    # dotted gridlines inside the frame
    inner = dark[i0:i1, j0:j1]
    gr = [v + i0 for v in runs(np.nonzero(inner.sum(1) > 0.12 * (j1 - j0))[0])]
    gc = [v + j0 for v in runs(np.nonzero(inner.sum(0) > 0.12 * (i1 - i0))[0])]
    assert len(gr) == len(cfg["y_grid"]) and len(gc) == len(cfg["x_grid"]), (gr, gc)

    # calibration fits
    px = np.array([left, *gc, right]); vx = np.array([cfg["x_frame"][0], *cfg["x_grid"], cfg["x_frame"][1]])
    yt, yb = cfg["y_frame"]
    py = [top] * (yt is not None) + gr + [bot] * (yb is not None)
    vy = [yt] * (yt is not None) + list(cfg["y_grid"]) + [yb] * (yb is not None)
    py, vy = np.array(py), np.array(vy)
    cx = np.polyfit(px, vx, 1); cy = np.polyfit(py, vy, 1)
    print(f"frame rows {top:.1f}, {bot:.1f}; cols {left:.1f}, {right:.1f}")
    print(f"x: {1/cx[0]:.3f} px/eV, residuals [eV] {np.round(np.polyval(cx, px) - vx, 4)}")
    print(f"y: {-1/cy[0]:.4g} px/{cfg['yunit']}, residuals [{cfg['yunit']}] "
          f"{np.round(np.polyval(cy, py) - vy, 6)}")

    # curve: centre of the coloured pixels in each column (skip columns touching the frame)
    rows_out = []
    for j in range(j0, j1 + 1):
        ii = np.nonzero(line[i0 - 3:i1 + 3, j])[0] + i0 - 3
        if len(ii) == 0:
            continue
        c = np.median(ii)
        half = 0.5 * (ii.max() - ii.min())
        rows_out.append((np.polyval(cx, j), np.polyval(cy, c), half * abs(cy[0]), len(ii)))
    out = np.array(rows_out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = (f"Digitized {cfg['what']}, Donko et al., PSST 30, 095017 (2021),\n"
           f"arXiv:2103.09642v1 source file Fig{args.fig}.jpg; script analysis/digitize_edupic_fig.py.\n"
           f"One row per pixel column. {cfg['norm']}\n"
           f"Columns: eps [eV], {cfg['ycol']},\n"
           f"half-spread of the drawn line [{cfg['yunit']}] (= uncertainty), number of line pixels")
    np.savetxt(out_path, out, fmt=["%.4f", cfg["fmt"], cfg["fmt"], "%d"], delimiter=",", header=hdr)
    print(f"{len(out)} points, eps {out[0,0]:.3f}..{out[-1,0]:.3f} eV -> {out_path}")


if __name__ == "__main__":
    main()
