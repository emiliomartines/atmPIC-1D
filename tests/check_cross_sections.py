#!/usr/bin/env python3
"""Check the cross-section tables of eduPIC (gas = He) against the source files, and compute nu_max.

Input: cross_sections.dat written by './atmPIC1D cs' (first the energy grid i*DE_CS [eV], then one block per
table in the order printed by the code: electron processes, then He+ isotropic, He+ backward).
For every table, the code values (float32) are compared with linear interpolation of the source file onto the
same grid (numpy.interp: first/last value outside the table, as prescribed by Turner et al. 2013). Note that
the code evaluates grid entry 0 at DE_CS, not 0.

Usage: check_cross_sections.py CROSS_SECTIONS_DAT LXCAT_FILE ION_TABLE ION_UNIT_M2 OUT_PNG [n_gas_m3 ...]
Prints the maximum relative difference per table, and for each gas density n_gas [m^-3] the maximum
electron collision frequency nu_max = n_gas * max_E(sigma_tot(E) v(E)) [1/s] and the time step for a
collision probability 1 - exp(-nu_max dt) of 0.1, 0.05 and 0.025.
"""
import sys

import numpy as np

E_CHARGE = 1.60217662e-19   # C, as in src/atmPIC1D.cpp
E_MASS = 9.10938356e-31     # kg
DE_CS = 0.001               # eV
CS_RANGES = 1000000


def read_lxcat(path):
    lines = open(path).read().splitlines()
    out, i = [], 0
    dash = lambda s: s.strip().startswith("-----")
    while i < len(lines):
        kw = lines[i].strip()
        if kw not in ("ELASTIC", "EXCITATION", "IONIZATION"):
            i += 1
            continue
        name = lines[i + 1].strip()
        i += 3
        while not dash(lines[i]):
            i += 1
        i += 1
        rows = []
        while not dash(lines[i]):
            rows.append([float(v) for v in lines[i].split()[:2]])
            i += 1
        i += 1
        a = np.array(rows)
        out.append((kw + " " + name, a[:, 0], a[:, 1]))
    return out


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    csfile, lxcat, iontab, ion_unit, png = sys.argv[1:6]
    ngas = [float(v) for v in sys.argv[6:]]
    ion_unit = float(ion_unit)

    data = np.fromstring(open(csfile).read(), sep="\n")
    ntab = len(data) // CS_RANGES - 1
    egrid_file = data[:CS_RANGES]
    tabs = data[CS_RANGES:].reshape(ntab, CS_RANGES)
    egrid = np.arange(CS_RANGES) * DE_CS
    egrid[0] = DE_CS                      # grid entry 0 is evaluated at DE_CS in the code
    assert np.allclose(egrid_file[1:], egrid[1:], rtol=1e-6)

    src = read_lxcat(lxcat)
    ion = np.loadtxt(iontab)
    src += [("He+ isotropic (CM)", ion[:, 0], ion[:, 1] * ion_unit),
            ("He+ backward (CM)", ion[:, 0], ion[:, 2] * ion_unit)]
    if len(src) != ntab:
        sys.exit(f"{ntab} tables in {csfile}, {len(src)} in the source files")

    worst = 0.0
    print("table                                   points  E range [eV]        max rel. diff (sigma > 1e-30 m^2)")
    for (name, E, S), code in zip(src, tabs):
        ref = np.interp(egrid, E, S).astype(np.float32).astype(float)
        mask = np.abs(ref) > 1e-30
        rel = np.max(np.abs(code[mask] - ref[mask]) / np.abs(ref[mask]))
        zero_ok = np.all(code[~mask] == 0) if (~mask).any() else True
        worst = max(worst, rel)
        print(f"{name:40s} {len(E):5d}  {E[0]:8.3g} - {E[-1]:8.4g}  {rel:.2e}{'' if zero_ok else '  (nonzero where source is 0!)'}")
    print("RESULT:", "PASS" if worst < 1e-6 else "FAIL", f"(worst {worst:.2e}, tolerance 1e-6 = float32 rounding)")

    # nu_max from the code tables (electron processes = all but the last two tables)
    sig_tot = tabs[:-2].sum(axis=0)
    v = np.sqrt(2.0 * np.arange(CS_RANGES) * DE_CS * E_CHARGE / E_MASS)      # as max_electron_coll_freq()
    k = np.argmax(sig_tot * v)
    print(f"\nmax of sigma_tot(E) v(E) = {sig_tot[k] * v[k]:.4e} m^3/s at E = {k * DE_CS:.3f} eV")
    for n in ngas:
        nu = n * sig_tot[k] * v[k]
        dts = ", ".join(f"P={P}: dt={-np.log(1 - P) / nu:.3e} s" for P in (0.1, 0.05, 0.025))
        print(f"n_gas = {n:.4e} m^-3: nu_max = {nu:.4e} 1/s; {dts}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(7, 8))
    for i, ((name, E, S), code) in enumerate(zip(src, tabs)):
        a = ax[0] if i < len(src) - 2 else ax[1]
        sel = slice(None, None, 97)
        l, = a.loglog(egrid[sel], code[sel], lw=1, label=name + " (code)")
        a.loglog(E[E > 0], S[E > 0], "o", ms=2.5, color=l.get_color(), label="source file")
    ax[0].set(xlabel="electron energy [eV]", ylabel="cross section [m$^2$]", ylim=(1e-23, 1e-18),
              title="e–He (Biagi 7.1), cf. Turner et al. 2013 Fig. 1")
    ax[1].set(xlabel="centre-of-mass energy [eV]", ylabel="cross section [m$^2$]", title="He$^+$–He (Phelps)")
    for a in ax:
        a.legend(fontsize=7)
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print(f"\nplot: {png}")


if __name__ == "__main__":
    main()
