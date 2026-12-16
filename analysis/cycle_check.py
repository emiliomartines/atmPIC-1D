#!/usr/bin/env python3
"""Per-cycle check of a multi-cycle discharge run (plain cycles, no measurement mode).

Usage:
    python3 analysis/cycle_check.py RUN_DIR [PROGRESS_LOG]

Reads input.txt (gap, weight, electrode area), conv.dat (cycle, N_e, N_i after every cycle), picdata.bin
(state at the end of the last cycle, i.e. at phase 0 of the drive) and, if given, the progress log of the last
cycle (time-stamped eduPIC output, particle numbers every 1000 steps). Prints one summary line.
SI units throughout; energies and temperatures in eV.

Local resolution: electrons binned in 2 cells (2 dx); in every bin with >= MIN_E electrons,
n_e = count weight / (area bin width) and T_e = (2/3) mean kinetic energy in the bin's drift frame;
lambda_D = (eps0 T_e / (e n_e))^1/2. Reported: max dx/lambda_D over those bins and where. This is a
snapshot at phase 0 only (not a cycle maximum).

Asymmetry: fraction of ions in x < L/2, and the position of the n_i maximum in each half (10 um bins).

Exit status (stop rules agreed with the user 2026-10-26, [P1]):
    0 continue, 10 saturated (N_i ratio within 1 +- SAT_TOL for the last 2 cycles), 11 decaying (both < 1 - SAT_TOL),
    12 resolution (dx/lambda_D > RES_MAX), 13 cost (N_e > NE_MAX or N_i > NI_MAX). Checked in the order 12, 13, 10, 11.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import picdata  # noqa: E402

E_CHARGE = 1.602176634e-19   # C
EPS0 = 8.8541878128e-12      # F/m
M_E = 9.1093837015e-31       # kg

SAT_TOL = 0.03
RES_MAX = 0.7
NE_MAX = 6.0e5
NI_MAX = 9.0e5
MIN_E = 50                   # electrons per bin for a T_e estimate

run = Path(sys.argv[1])
prog = Path(sys.argv[2]) if len(sys.argv) > 2 else None

par = {}
for line in open(run / "input.txt"):
    line = line.split("#")[0].strip()
    if "=" in line:
        k, v = (s.strip() for s in line.split("=", 1))
        par[k] = v
L = float(par["gap_m"])
NG = int(par["n_grid"])
DX = L / (NG - 1)
W_A = float(par["weight"]) / float(par["electrode_area_m2"])   # real particles per m^2 per superparticle

# --- growth from conv.dat ---
conv = np.loadtxt(run / "conv.dat", ndmin=2)
cyc, ne_c, ni_c = conv[:, 0].astype(int), conv[:, 1], conv[:, 2]
ri = ni_c[1:] / ni_c[:-1]
re_ = ne_c[1:] / ne_c[:-1]

# --- state at the end of the last cycle ---
d = picdata.read(run / "picdata.bin")
xe, vxe, vye, vze = d["electrons"]
xi = np.concatenate([a[0] for a in d["ions"].values()])

# local dx / lambda_D
bw = 2 * DX
nb = int(np.ceil(L / bw))
idx = np.minimum((xe / bw).astype(int), nb - 1)
cnt = np.bincount(idx, minlength=nb)
worst, worst_x, worst_n, worst_T = 0.0, float("nan"), float("nan"), float("nan")
for b in np.nonzero(cnt >= MIN_E)[0]:
    m = idx == b
    var = vxe[m].var() + vye[m].var() + vze[m].var()          # drift frame: velocity variance
    Te = M_E * var / 3 / E_CHARGE                              # (2/3) <eps> in the drift frame [eV]
    n = cnt[b] * W_A / bw
    r = DX / np.sqrt(EPS0 * Te / (E_CHARGE * n))
    if r > worst:
        worst, worst_x, worst_n, worst_T = r, (b + 0.5) * bw, n, Te

# asymmetry
f_pow = np.mean(xi < L / 2)
hb = 10e-6
h, edges = np.histogram(xi, bins=int(round(L / hb)), range=(0, L))
half = len(h) // 2
x_pk_pow = (np.argmax(h[:half]) + 0.5) * hb
x_pk_gnd = (half + np.argmax(h[half:]) + 0.5) * hb
ni_pk = h.max() * W_A / hb

# half-period ratios from the progress log of the last cycle
hp = ""
if prog is not None and prog.exists():
    pat = re.compile(r"c =\s*(\d+)\s+t =\s*(\d+)\s+#e =\s*(\d+)\s+#i =\s*(\d+)")
    rows = [tuple(map(int, m.groups())) for m in map(pat.search, open(prog)) if m]
    if rows:
        nt = int(par["steps_per_cycle"])
        t = np.array([r_[1] for r_ in rows]); e = np.array([r_[2] for r_ in rows]); i = np.array([r_[3] for r_ in rows])
        k = int(np.argmin(np.abs(t - nt / 2)))
        hp = (f" half-periods N_e {e[k] / ne_c[-2]:.3f} {e[-1] / e[k]:.3f}"
              f" N_i {i[k] / ni_c[-2]:.3f} {i[-1] / i[k]:.3f}") if len(ni_c) > 1 else ""

print(f"cycle {cyc[-1]} N_e {int(ne_c[-1])} N_i {int(ni_c[-1])}"
      + (f" ratio N_e {re_[-1]:.3f} N_i {ri[-1]:.3f}" if len(ri) else " ratio n/a (one cycle in conv.dat)") + f"{hp}"
      f" | max dx/lambda_D {worst:.3f} at x = {worst_x * 1e6:.0f} um (n_e {worst_n:.2e} m^-3, T_e {worst_T:.2f} eV)"
      f" | ions in x<L/2 {f_pow:.3f}, n_i peaks at {x_pk_pow * 1e6:.0f} / {x_pk_gnd * 1e6:.0f} um, max n_i {ni_pk:.2e} m^-3")

if worst > RES_MAX:
    print(f"STOP resolution: dx/lambda_D = {worst:.3f} > {RES_MAX}"); sys.exit(12)
if ne_c[-1] > NE_MAX or ni_c[-1] > NI_MAX:
    print(f"STOP cost: N_e = {int(ne_c[-1])} (max {NE_MAX:.0f}), N_i = {int(ni_c[-1])} (max {NI_MAX:.0f})"); sys.exit(13)
if len(ri) >= 2 and np.all(np.abs(ri[-2:] - 1) < SAT_TOL):
    print(f"STOP saturated: N_i ratios {ri[-2]:.3f}, {ri[-1]:.3f}"); sys.exit(10)
if len(ri) >= 2 and np.all(ri[-2:] < 1 - SAT_TOL):
    print(f"STOP decaying: N_i ratios {ri[-2]:.3f}, {ri[-1]:.3f}"); sys.exit(11)
sys.exit(0)
