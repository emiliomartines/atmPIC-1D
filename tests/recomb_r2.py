#!/usr/bin/env python3
"""Test R2 ([P1]): decay of a uniform plasma under the event step (`atmPIC1D recombtest decay`)
against the expected-value recursion n_{k+1} = n_k exp(-alpha(T_e, n_k) n_k dt_R), with alpha from the papers' formulas
in cm units, written here independently of the C++ code (Deloche 1976 pp. 1164-1165; Stevefelt 1975 eq. 29 + 0.5e-27
cm6/s n0). PASS if N_e = N(He2+) at every printed test (pairing, R3) and |z| < 3 at every printed point,
z = (N_code - N_model) / sqrt(N_removed). T_e is the input temperature (the code estimates it from the electrons).
Usage: python3 tests/recomb_r2.py BINARY"""
import subprocess, sys, math
out = subprocess.run([sys.argv[1], "recombtest", "decay"], capture_output=True, text=True, check=True).stdout
def alpha(model, T, nec, n0c):
    T = max(T, 300.0)
    if model == "deloche": return 5e-27 * n0c * (T / 293) ** -1 + 4.0e-20 * nec * (T / 293) ** -4
    return 0.5e-27 * n0c + 1.55e-10 * T ** -0.63 + 6.0e-9 * T ** -2.18 * nec ** 0.37 + 3.8e-9 * T ** -4.5 * nec
cases = {}
for line in out.splitlines():
    if line.startswith("decay "):
        _, m, T, ng, ni, dt, i, ne, nion = line.split()
        cases.setdefault((m, float(T)), []).append((int(i), int(ne), int(nion), float(ng), float(ni), float(dt)))
ok_all = len(cases) == 4
for (m, T), rows in cases.items():
    ng, n_init, dt = rows[0][3], rows[0][4], rows[0][5]
    N0 = rows[0][1]
    n, k, zmax, pair = n_init, 0, 0.0, all(r[1] == r[2] for r in rows)
    model = {}
    for i in range(rows[-1][0] + 1):
        model[i] = n
        n *= math.exp(-alpha(m, T, n * 1e-6, ng * 1e-6) * 1e-6 * n * dt)
    for i, ne, _, *_ in rows[1:]:
        Nm = N0 * model[i] / n_init
        z = (ne - Nm) / math.sqrt(max(N0 - Nm, 1.0)); zmax = max(zmax, abs(z))
    ok = pair and zmax < 3
    ok_all &= ok
    i, ne = rows[-1][0], rows[-1][1]
    print(f"{'PASS' if ok else 'FAIL'} R2 {m} T_e = {T:.0f} K: N {N0} -> {ne} after {i} tests (model {N0*model[i]/n_init:.0f}); "
          f"max |z| {zmax:.2f}; N_e = N(He2+) at every point: {pair}")
for line in out.splitlines():
    if line.startswith("# ") and "events" in line: print("   ", line[2:])
sys.exit(0 if ok_all else 1)
