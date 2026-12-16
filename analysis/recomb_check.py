#!/usr/bin/env python3
"""He2+ volume recombination (not in the code) estimated from one measurement-mode run (2026-11-08).
Threshold check of [P1], step 0.
Usage (from the repository root): python3 analysis/recomb_check.py RUN_DIR [--table]
Reads RUN_DIR: ne_xt.dat, ni_xt.dat, meanee_xt.dat, je_xt.dat, ioniz_xt.dat (N_G rows x N_XT time bins), info.txt,
input.txt. Normalization of the files (src/atmPIC1D.cpp norm_all_xt): ne/ni [m^-3] bin means; meanee [eV] mean energy
per electron with the mean x velocity; je [A m^-2] = -e n_e u_e; ioniz [m^-3 s^-1] ground-state e-impact ionization.
T_e [eV] per (x, t) bin without the drift ([P1]): (2/3) (meanee - m_e u_e^2 / (2 e)), u_e = -je / (e n_e);
floored at T_gas ([P1]). n(He2+) is taken as the total ion density (He+ is < 1e-3 of the ions in the 1601 hold;
the He+ share from info.txt fluxes is printed). Bins with < NMIN electron superparticles on average are skipped.
Rates (references in [P1]; cm units inside the formulas, T in K):
  upper  Deloche 1976 pp.1164-1165: a = k0 n0 (T/293)^-1 + ke n_e (T/293)^-4, k0 5e-27 cm6/s, ke 4e-20 cm6/s
  lower  Bates 1984 Table 1 (our reading, ~0.5e-27 cm6/s at 1 atm) x n0 + Stevefelt 1975 eq. 29 (CR):
         1.55e-10 T^-0.63 + 6.0e-9 T^-2.18 n_e^0.37 + 3.8e-9 T^-4.5 n_e   [cm3/s]
Output per RF period, all as areal densities [m^-2]: recombination R (both bounds), ground-state ionization P_ion,
ions produced by pooling (info.txt), ions lost to the electrodes (info.txt), ion inventory; ratios; verdict of §8.
"""
import sys, re
import numpy as np
run = sys.argv[1]; table = "--table" in sys.argv
NMIN = 5.0
me, e, kB = 9.1093837e-31, 1.602176634e-19, 1.380649e-23
info = open(f"{run}/info.txt").read()
def num(label):
    m = re.search(re.escape(label) + r"\s*=\s*([-+0-9.eE]+)", info)
    if not m: raise SystemExit(f"'{label}' not in info.txt")
    return float(m.group(1))
L, NG, f = num("Gap distance"), int(num("# of grid divisions")), num("Frequency")
p_gas, T_gas, W = num(f"Pressure (He)"), num("Temperature"), num("Superparticle weight")
ncyc = num("# of simulation cycles in this run")
A = None
for line in open(f"{run}/input.txt"):
    k = line.split("#")[0].split("=")
    if len(k) == 2 and k[0].strip() == "electrode_area_m2": A = float(k[1])
if A is None: raise SystemExit("electrode_area_m2 not in input.txt")
T_RF, dx = 1.0 / f, L / (NG - 1)
n0 = p_gas / (kB * T_gas)                                   # m^-3
ld = lambda n: np.loadtxt(f"{run}/{n}")
ne, ni, mee, je, ion = ld("ne_xt.dat"), ld("ni_xt.dat"), ld("meanee_xt.dat"), ld("je_xt.dat"), ld("ioniz_xt.dat")
assert ne.shape[0] == NG, (ne.shape, NG)
NXT = ne.shape[1]
w = np.full(NG, dx); w[0] = w[-1] = dx / 2                  # trapezoidal weights over the grid points
with np.errstate(divide="ignore", invalid="ignore"):
    ue = np.where(ne > 0, -je / (e * ne), 0.0)
Te_eV = (2.0 / 3.0) * (mee - 0.5 * me * ue ** 2 / e)
npart = ne * A * dx / W                                     # electron superparticles per cell (bin mean)
ok = npart >= NMIN
T = np.maximum(Te_eV * e / kB, T_gas)                       # K, floored at T_gas
n0c, nec = n0 * 1e-6, ne * 1e-6                             # cm^-3
a_up = 5e-27 * n0c * (T / 293) ** -1 + 4e-20 * nec * (T / 293) ** -4
a_lo = 0.5e-27 * n0c + 1.55e-10 * T ** -0.63 + 6.0e-9 * T ** -2.18 * nec ** 0.37 + 3.8e-9 * T ** -4.5 * nec
r_up = np.where(ok, a_up * 1e-6 * ne * ni, 0.0)             # m^-3 s^-1
r_lo = np.where(ok, a_lo * 1e-6 * ne * ni, 0.0)
per = lambda r: float((r.mean(axis=1) * w).sum() * T_RF)    # time mean over the bins, x integral, x T_RF -> m^-2
R_up, R_lo, P_ion = per(r_up), per(r_lo), per(ion)
N_i = float((ni.mean(axis=1) * w).sum()); N_e = float((ne.mean(axis=1) * w).sum())
skipped = float((np.where(~ok, ne, 0).mean(axis=1) * w).sum()) / N_e
loss = (num("Ion flux at powered electrode") + num("Ion flux at grounded electrode")) * T_RF
if "He2+ flux at powered electrode" in info:
    hep = (num("He+ flux at powered electrode") + num("He+ flux at grounded electrode")) * T_RF
else:                                                      # no stage C: the only ion is He+, not He2+ (format test only)
    hep = num("Ion flux at powered electrode") * T_RF + num("Ion flux at grounded electrode") * T_RF
    print("WARNING: no He2+ in this run; the ions are He+ and the He2+ rates below do not apply")
m = re.search(r"Pooling pairs He\+ / He2\+\s*=\s*([-+0-9.eE]+)\s*/\s*([-+0-9.eE]+)", info)
pool = (float(m.group(1)) + float(m.group(2))) * W / A if m else 0.0
floor_share = float((np.where(Te_eV * e / kB <= T_gas, r_up, 0).mean(axis=1) * w).sum() * T_RF) / R_up if R_up else 0
prod = P_ion + pool
print(f"run {run}: {ncyc:.0f} measured cycle(s), N_G {NG}, N_XT {NXT}, f {f:.4g} Hz, n0 {n0:.4e} m^-3, W {W:.4g}, A {A:.3g} m^2")
print(f"cycle means: N_e {N_e:.4e} m^-2, N_i {N_i:.4e} m^-2; bins skipped (< {NMIN:g} electrons) hold {skipped*100:.2f} % of N_e")
print(f"per RF period [m^-2]: R lower {R_lo:.4e}, R upper {R_up:.4e}; ground-state ionization {P_ion:.4e}; "
      f"pooling ions {pool:.4e}; ions to the electrodes {loss:.4e} (He+ share {hep/loss*100 if loss else 0:.3f} %)")
print(f"R / (ionization + pooling): lower {R_lo/prod*100:.2f} %, upper {R_up/prod*100:.2f} %")
print(f"R / ions to the electrodes: lower {R_lo/loss*100:.2f} %, upper {R_up/loss*100:.2f} %")
print(f"R / ion inventory per RF period: lower {R_lo/N_i*100:.2f} %, upper {R_up/N_i*100:.2f} %")
print(f"production - electrode loss = {prod - loss:.4e} m^-2 per period ({(prod-loss)/N_i*100:+.2f} % of N_i; the run has no recombination)")
print(f"share of R upper from bins at the T_gas floor: {floor_share*100:.1f} %")
lo, up = R_lo / prod, R_up / prod
verdict = ("IMPLEMENT (lower bound > 10 % of the production)" if lo > 0.10 else
           "LIMITATION (upper bound < 2 % of the production)" if up < 0.02 else "IN BETWEEN: user decides")
print(f"§8 threshold: {verdict}")
if table:
    print("  x[um]  <n_e>[m-3]  <n_i>[m-3]  <T_e>_ne[eV]  <ion>[m-3s-1]  <r_lo>   <r_up>[m-3s-1]  share R_up")
    tm = lambda a: a.mean(axis=1)
    Tn = np.where(tm(ne) > 0, tm(np.where(ok, ne * Te_eV, 0)) / np.maximum(tm(np.where(ok, ne, 0)), 1e-300), 0)
    ru = tm(r_up); step = max(1, NG // 40)
    for i in range(NG):
        if i % step == 0 or ru[i] * w[i] * T_RF > 0.02 * R_up / 1:
            if i % step and ru[i] < 0.5 * ru.max(): continue
            print(f"{i*dx*1e6:7.1f} {tm(ne)[i]:10.3e} {tm(ni)[i]:10.3e} {Tn[i]:10.4f} {tm(ion)[i]:12.3e} "
                  f"{tm(r_lo)[i]:10.3e} {ru[i]:10.3e} {ru[i]*w[i]*T_RF/R_up if R_up else 0:8.4f}")
