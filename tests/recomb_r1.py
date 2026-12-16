#!/usr/bin/env python3
"""Test R1 ([P1]): alpha(T_e, n_e) printed by `atmPIC1D recombtest` against values computed
here from the formulas in the papers' units (cm, K), independently of the C++ code; limit 1e-12 relative.
Formulas: Deloche 1976 pp. 1164-1165 (central values); Stevefelt 1975 eq. (29) p. 1250 + k0 n0 (Bates 1984 reading).
Also two hand values computed from Stevefelt et al. 1975 (, 350 K, 9e12 cm^-3).
Usage: python3 tests/recomb_r1.py BINARY
"""
import subprocess, sys
out = subprocess.run([sys.argv[1], "recombtest"], capture_output=True, text=True, check=True).stdout
def deloche(T, nec, n0c):
    T = max(T, 300.0); return 0.0 + 5e-27 * n0c * (T / 293) ** -1 + 4.0e-20 * nec * (T / 293) ** -4
def stevefelt_cr(T, nec):
    return 1.55e-10 * T ** -0.63 + 6.0e-9 * T ** -2.18 * nec ** 0.37 + 3.8e-9 * T ** -4.5 * nec
def stevefelt(T, nec, n0c):
    T = max(T, 300.0); return 0.5e-27 * n0c + stevefelt_cr(T, nec)
worst, n = 0.0, 0
for line in out.splitlines():
    if not (line.startswith("deloche ") or line.startswith("stevefelt ")): continue
    m, T, ne, n0, a = line.split(); T, ne, n0, a = map(float, (T, ne, n0, a))
    ref = (deloche if m == "deloche" else stevefelt)(T, ne * 1e-6, n0 * 1e-6) * 1e-6     # cm3/s -> m3/s
    worst = max(worst, abs(a / ref - 1)); n += 1
ok1 = n == 30 and worst <= 1e-12
print(f"{'PASS' if ok1 else 'FAIL'} R1 code vs formulas: {n} points, max relative difference {worst:.2e} (limit 1e-12)")
h1, h2 = stevefelt_cr(350, 9e12), 4.0e-20 * 9e12 * (350 / 293) ** -4
ok2 = abs(h1 / 1.23e-7 - 1) < 0.005 and abs(h2 / 1.77e-7 - 1) < 0.005
print(f"{'PASS' if ok2 else 'FAIL'} R1 hand values (literature_notes, 350 K, 9e12 cm^-3): Stevefelt CR {h1:.3e} (noted 1.23e-7),"
      f" Deloche ke term {h2:.3e} (noted 1.77e-7) cm3/s")
sys.exit(0 if ok1 and ok2 else 1)
