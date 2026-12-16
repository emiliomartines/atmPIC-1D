#!/usr/bin/env python3
"""Figure for paper 1 Section 3.3 (discharge at atmospheric pressure), 2026-11-12.

Usage: python3 analysis/paper1_fig_discharge.py [MEAS_DIR] [OUTDIR]
  default MEAS_DIR runs/2026-11-11_meas_j980_c122 (option 3, measurement cycle 123 after E2 at cycle 122), default OUTDIR papers/paper1_code/manuscript/figures. Writes fig_discharge.pdf/.png:
  (a) time-averaged n_e, n_i, n(He*), n(He2*) [m^-3] vs x [um] (ne_xt, ni_xt period means; meta_profile.dat);
  (b) ground-state ionization rate [m^-3 s^-1] over x and t/T (ioniz_xt.dat), with the sheath edges
      n_e = 0.5 n_i (definition of analysis/discharge_numbers.py);
  (c) time-averaged ion sources [m^-3 s^-1]: ground-state ionization (ioniz_xt) and metastable pooling
      (meta_profile.dat column 5, pairs = ions); stepwise ionization (0.4 %) not shown.
Style and palette slots as analysis/paper1_figs.py (slots 1-4, line style as second encoding).
"""
import sys, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent.parent
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/2026-11-11_meas_j980_c122"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "papers/paper1_code/manuscript/figures"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID = "#0b0b0b", "#555555", "#e3e3e3"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})
def style(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)

info = (RUN / "info.txt").read_text()
num = lambda l: float(re.search(re.escape(l) + r"\s*=\s*([-+0-9.eE]+)", info).group(1))
L, NG = num("Gap distance"), int(num("# of grid divisions"))
x = np.linspace(0, L, NG) * 1e6                              # um
ld = lambda n: np.loadtxt(RUN / n)
ne, ni, ion = ld("ne_xt.dat"), ld("ni_xt.dat"), ld("ioniz_xt.dat")
mp = ld("meta_profile.dat")
NXT = ne.shape[1]
ep, eg = np.zeros(NXT), np.zeros(NXT)
for k in range(NXT):
    q = ne[:, k] >= 0.5 * ni[:, k]
    ep[k] = x[np.argmax(q)]; eg[k] = x[NG - 1 - np.argmax(q[::-1])]

fig, axs = plt.subplots(3, 1, figsize=(3.4, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1]})
a = axs[0]
for y, lab, c, ls in ((ne.mean(1), r"$n_\mathrm{e}$", SLOT[0], "-"), (ni.mean(1), r"$n_\mathrm{i}$", SLOT[1], "--"),
                      (mp[:, 1], r"He$^*$", SLOT[2], "-."), (mp[:, 2], r"He$_2^*$", SLOT[3], ":")):
    a.semilogy(mp[:, 0] * 1e6 if "He" in lab else x, y, color=c, ls=ls, label=lab)
a.set_ylim(1e16, 2e20); a.set_ylabel(r"density (m$^{-3}$)"); style(a)
a.legend(loc="lower center", ncol=4, handlelength=2.2, columnspacing=1.0)
a.text(0.02, 0.92, "(a)", transform=a.transAxes, color=INK)
b = axs[1]
t = (np.arange(NXT) + 0.5) / NXT
vmax = ion.max()
im = b.pcolormesh(x, t, np.maximum(ion.T, vmax * 1e-3), norm=LogNorm(vmax * 1e-3, vmax), cmap="Blues",
                  shading="auto", rasterized=True)
b.plot(ep, t, color=INK, lw=0.6); b.plot(eg, t, color=INK, lw=0.6)
b.set_ylabel(r"$t/T_\mathrm{RF}$")
cax = b.inset_axes([1.02, 0.0, 0.035, 1.0])
cb = fig.colorbar(im, cax=cax); cb.set_label(r"$S_\mathrm{iz}$ (m$^{-3}$ s$^{-1}$)", fontsize=7)
cb.ax.tick_params(labelsize=6)
b.text(0.02, 0.92, "(b)", transform=b.transAxes, color=INK)
c = axs[2]
c.semilogy(x, ion.mean(1), color=SLOT[0], label="ground-state ionization")
c.semilogy(mp[:, 0] * 1e6, mp[:, 4], color=SLOT[1], ls="--", label="metastable pooling")
c.set_ylim(1e20, 3e25); c.set_xlim(0, L * 1e6); style(c)
c.set_xlabel(r"$x$ ($\mu$m)"); c.set_ylabel(r"ion source (m$^{-3}$ s$^{-1}$)")
c.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0)); c.text(0.02, 0.92, "(c)", transform=c.transAxes, color=INK)
fig.align_ylabels(axs)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_discharge.{ext}", bbox_inches="tight")
print("written", OUT / "fig_discharge.pdf")
