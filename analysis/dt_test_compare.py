#!/usr/bin/env python3
"""Discharge time-step test and residual drift of option 3 (paper 1 D1; 2026-11-15).

Usage (from the repository root):
  python3 analysis/dt_test_compare.py RUN_REF RUN_DT [--hist-cycles 123-137] [--cmp-cycles 123-127]

RUN_REF: continuation of option 3 from its E2 state (cycle 122) at nu_max dt_e = 0.05 (runs/2026-11-14_cont_j980_1601).
RUN_DT : same start with all particle steps halved (nu_max dt_e = 0.025; runs/2026-11-14_dt025_j980_1601).

Part 1 (drift): over HIST_CYCLES of RUN_REF, a straight line in the cycle number is fitted to each quantity; slope in
% per period of the mean, total change, residual standard deviation sigma (n - 2 dof) = cycle-to-cycle noise.
Part 2 (time step): per period of CMP_CYCLES, RUN_DT / RUN_REF - 1 and z = (DT - REF) / (sqrt 2 sigma); then the mean
difference over the periods with z_mean = mean / (sqrt(2/n) sigma). Both runs start from the same particles, so they
are not independent realisations in the first period; the yardstick is lenient (as analysis/restest_compare.py).

Quantities (SI; per RF period): drive_log.dat V1 [V], power factor cos(phiV1 - phiJ1), P_abs, P_abs_e, P_abs_i,
P_src [W/m^2]; conv.dat N_e, N_i, N_He2+ (superparticles, end of period); meta_log.dat n_trip, n_sing (electron-impact
excitation events of ground-state He, superparticles; normal mode does not log the ionization, so these stand in for
the sheath-electron energetics, thresholds 19.82 / 20.61 eV against 24.59 eV), n_stepwise, pairs_He+ + pairs_He2+
(pooling ions), see_pow, see_gnd, inv_He, inv_He2 [m^-2], prod [m^-2]; recomb_log.dat events.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np


def table(path, names_line_prefix="# cycle"):
    names = None
    rows = []
    for line in open(path):
        if line.startswith(names_line_prefix):
            names = line[2:].split()
        elif line.strip() and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    a = np.array(rows)
    return names, a


def load(run):
    run = Path(run)
    q = {}
    names, d = table(run / "drive_log.dat")
    c = d[:, 0].astype(int)
    col = lambda n: d[:, names.index(n)]
    for k, n in [("V1 [V]", "V1[V]"), ("P_abs [W/m2]", "P_abs[W/m2]"), ("P_abs_e [W/m2]", "P_abs_e[W/m2]"),
                 ("P_abs_i [W/m2]", "P_abs_i[W/m2]"), ("P_src [W/m2]", "P_src[W/m2]")]:
        q[k] = dict(zip(c, col(n)))
    q["power factor"] = dict(zip(c, np.cos(col("phiV1") - col("phiJ1"))))
    cv = np.loadtxt(run / "conv.dat", ndmin=2)
    for i, k in [(1, "N_e"), (2, "N_i"), (4, "N_He2+")]:
        q[k] = dict(zip(cv[:, 0].astype(int), cv[:, i]))
    names, m = table(run / "meta_log.dat")
    c = m[:, 0].astype(int)
    col = lambda n: m[:, names.index(n)]
    q["exc triplet"] = dict(zip(c, col("n_trip")))
    q["exc singlet"] = dict(zip(c, col("n_sing")))
    q["exc total"] = dict(zip(c, col("n_trip") + col("n_sing")))
    q["pooling ions"] = dict(zip(c, col("pairs_He+") + col("pairs_He2+")))
    q["stepwise ion."] = dict(zip(c, col("n_stepwise")))
    q["meta SEE pow"] = dict(zip(c, col("see_pow")))
    q["meta SEE gnd"] = dict(zip(c, col("see_gnd")))
    q["He* prod [m-2]"] = dict(zip(c, col("prod")))
    q["inv He* [m-2]"] = dict(zip(c, col("inv_He")))
    q["inv He2* [m-2]"] = dict(zip(c, col("inv_He2")))
    r = np.loadtxt(run / "recomb_log.dat", ndmin=2)
    q["recomb events"] = dict(zip(r[:, 0].astype(int), r[:, 3]))
    return q


def rng(s):
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("dt")
    ap.add_argument("--hist-cycles", default="123-137")
    ap.add_argument("--cmp-cycles", default="123-127")
    a = ap.parse_args()
    ref, dt = load(a.ref), load(a.dt)
    hc, cc = rng(a.hist_cycles), rng(a.cmp_cycles)

    print(f"Part 1: drift of {a.ref} over cycles {hc[0]}-{hc[-1]} (linear fit, {len(hc) - 2} dof)")
    print(f"{'quantity':16s} {'first':>12s} {'last':>12s} {'last/first-1':>12s} {'slope %/per':>11s} "
          f"{'+-':>6s} {'sigma/mean':>10s}")
    sig = {}
    for k in ref:
        if not all(c in ref[k] for c in hc):
            continue
        y = np.array([ref[k][c] for c in hc])
        x = np.array(hc, float)
        A = np.vstack([np.ones_like(x), x - x.mean()]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ coef
        s = math.sqrt((r @ r) / (len(y) - 2))
        se_slope = s / math.sqrt(((x - x.mean()) ** 2).sum())
        sig[k] = s
        mu = y.mean()
        print(f"{k:16s} {y[0]:12.5g} {y[-1]:12.5g} {100 * (y[-1] / y[0] - 1):+11.2f}% "
              f"{100 * coef[1] / mu:+11.3f} {100 * se_slope / mu:6.3f} {100 * s / mu:9.3f}%")
    # late-window drift (last 5 periods) for N_e, N_i
    for k in ("N_e", "N_i"):
        y = np.array([ref[k][c] for c in hc[-5:]]); x = np.array(hc[-5:], float)
        p = np.polyfit(x, y, 1)
        print(f"  {k}: slope over cycles {hc[-5]}-{hc[-1]}: {100 * p[0] / y.mean():+.3f} %/period")

    print(f"\nPart 2: {a.dt} / {a.ref} - 1 per period (z = diff / (sqrt2 sigma), sigma from part 1)")
    hdr = f"{'quantity':16s}" + "".join(f"{c:>15d}" for c in cc) + f"{'mean':>10s}{'z_mean':>8s}"
    print(hdr)
    for k in ref:
        if k not in sig or not all(c in dt[k] and c in ref[k] for c in cc):
            continue
        rel = [dt[k][c] / ref[k][c] - 1 for c in cc]
        z = [(dt[k][c] - ref[k][c]) / (math.sqrt(2) * sig[k]) if sig[k] > 0 else float("nan") for c in cc]
        dmean = np.mean([dt[k][c] - ref[k][c] for c in cc])
        zm = dmean / (sig[k] * math.sqrt(2 / len(cc))) if sig[k] > 0 else float("nan")
        rm = np.mean(rel)
        print(f"{k:16s}" + "".join(f"{100 * r:+8.2f}%({zz:+4.1f})" for r, zz in zip(rel, z))
              + f"{100 * rm:+9.2f}%{zm:+8.1f}")


if __name__ == "__main__":
    sys.exit(main())
