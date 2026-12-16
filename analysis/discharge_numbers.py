#!/usr/bin/env python3
"""Spatial structure of one measurement-mode cycle, for the text of paper 1 §3.3 (2026-11-12).
Usage (from the repository root): python3 analysis/discharge_numbers.py MEAS_DIR
Reads (N_G rows x N_XT time bins, src/atmPIC1D.cpp norm_all_xt): ne_xt, ni_xt [m^-3], pot_xt [V], ioniz_xt [m^-3 s^-1]
(ground-state e-impact ionization), exc_xt_1/2 [m^-3 s^-1] (triplet / singlet excitation), powere_xt, poweri_xt
[W m^-3]; meta_profile.dat (x [m], n_He, n_He2 [m^-3], S_He, pooling pairs, conv_k3 [m^-3 s^-1], period means).
Grid from info.txt. Sheath edge at each time bin: the first grid point, counted from the electrode, where
n_e >= 0.5 n_i (our definition, stated in the output). Output: areal values [m^-2 per RF period] and shares.
"""
import sys, re
import numpy as np
run = sys.argv[1]
info = open(f"{run}/info.txt").read()
num = lambda l: float(re.search(re.escape(l) + r"\s*=\s*([-+0-9.eE]+)", info).group(1))
L, NG, f = num("Gap distance"), int(num("# of grid divisions")), num("Frequency")
T_RF, dx = 1 / f, L / (NG - 1)
x = np.arange(NG) * dx
ld = lambda n: np.loadtxt(f"{run}/{n}")
ne, ni, pot, ion = ld("ne_xt.dat"), ld("ni_xt.dat"), ld("pot_xt.dat"), ld("ioniz_xt.dat")
ex = ld("exc_xt_1.dat") + ld("exc_xt_2.dat")
pe, pi = ld("powere_xt.dat"), ld("poweri_xt.dat")
mp = ld("meta_profile.dat")
NXT = ne.shape[1]
w = np.full(NG, dx); w[0] = w[-1] = dx / 2
integ = lambda a: float((a * w).sum())                     # x integral of a profile
tm = lambda a: a.mean(axis=1)
# sheath edges per time bin
edge_p = np.zeros(NXT); edge_g = np.zeros(NXT)
for k in range(NXT):
    q = ne[:, k] >= 0.5 * ni[:, k]
    ip = np.argmax(q); ig = NG - 1 - np.argmax(q[::-1])
    edge_p[k], edge_g[k] = x[ip], L - x[ig]
ph = np.arange(NXT) / NXT
kp, kg = edge_p.argmax(), edge_g.argmax()
print(f"sheath (n_e < 0.5 n_i) max width: powered {edge_p.max()*1e6:.1f} um at t/T {ph[kp]:.3f}, "
      f"min {edge_p.min()*1e6:.1f} um; grounded {edge_g.max()*1e6:.1f} um at t/T {ph[kg]:.3f}, min {edge_g.min()*1e6:.1f} um")
# ionization inside / outside the instantaneous sheaths
insh = np.zeros_like(ne, dtype=bool)
for k in range(NXT):
    insh[:, k] = (x < edge_p[k]) | (x > L - edge_g[k])
tot_ion = integ(tm(ion)) * T_RF; sh_ion = integ(tm(np.where(insh, ion, 0))) * T_RF
tot_ex = integ(tm(ex)) * T_RF; sh_ex = integ(tm(np.where(insh, ex, 0))) * T_RF
print(f"ground-state ionization {tot_ion:.4e} m^-2/period, inside the instantaneous sheaths {sh_ion/tot_ion*100:.1f} %")
print(f"excitation (triplet + singlet) {tot_ex:.4e} m^-2/period, inside the sheaths {sh_ex/tot_ex*100:.1f} %")
for a, b in ((0, 50e-6), (0, 100e-6), (L - 100e-6, L), (L - 50e-6, L)):
    m = (x >= a) & (x <= b)
    print(f"  x {a*1e6:.0f}-{b*1e6:.0f} um: ionization {integ(np.where(m, tm(ion), 0))*T_RF/tot_ion*100:.1f} %, "
          f"excitation {integ(np.where(m, tm(ex), 0))*T_RF/tot_ex*100:.1f} %")
# ionization by half period (phase of the drive: current source, phases as in the file)
for h in (0, 1):
    s = slice(h * NXT // 2, (h + 1) * NXT // 2)
    print(f"  ionization in time bins {s.start}-{s.stop-1}: {ion[:, s].mean(axis=1).dot(w)*T_RF/2/tot_ion*100:.1f} %")
# pooling and metastables
xm, nHe, nHe2, SHe, pairs = mp[:, 0], mp[:, 1], mp[:, 2], mp[:, 3], mp[:, 4]
wm = np.full(len(xm), dx); wm[0] = wm[-1] = dx / 2
pool = float((pairs * wm).sum()) * T_RF
lay = (xm >= 36.2e-6) & (xm <= 958.8e-6)
print(f"pooling ion pairs {pool:.4e} m^-2/period, inside the dense layer 36-959 um {float((np.where(lay, pairs, 0)*wm).sum())*T_RF/pool*100:.1f} %")
for n, a in (("He*", nHe), ("He2*", nHe2)):
    i = a.argmax(); print(f"{n}: peak {a.max():.3e} m^-3 at {xm[i]*1e6:.0f} um, gap mean {float((a*wm).sum())/L:.3e} m^-3, "
                          f"at the grids {a[0]:.2e} / {a[-1]:.2e} m^-3")
nem = tm(ne); print(f"n_e: peak {nem.max():.3e} m^-3 at {x[nem.argmax()]*1e6:.0f} um, gap mean {integ(nem)/L:.3e} m^-3; "
                    f"n_He2*/n_e at the n_e peak {np.interp(x[nem.argmax()], xm, nHe2)/nem.max():.1f}")
# potential
pm = tm(pot); print(f"time-averaged potential: max {pm.max():.1f} V at {x[pm.argmax()]*1e6:.0f} um; powered grid {pm[0]:.1f} V")
print(f"potential at the n_e peak: min/max over the period {pot[nem.argmax()].min():.1f} / {pot[nem.argmax()].max():.1f} V")
# power
Pe, Pi = integ(tm(pe)), integ(tm(pi))
print(f"absorbed power (x_t files): electrons {Pe:.4e}, ions {Pi:.4e} W/m^2, ion share {Pi/(Pe+Pi):.3f}")
for name, P in (("electrons", pe), ("ions", pi)):
    m = lay; inl = integ(np.where(m, tm(P), 0))
    print(f"  {name}: inside 36-959 um {inl/integ(tm(P))*100:.1f} %")
