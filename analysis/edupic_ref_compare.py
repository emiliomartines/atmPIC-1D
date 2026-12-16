#!/usr/bin/env python3
"""Compare the eduPIC Ar reference run with Donko et al., PSST 30, 095017 (2021).

Argon reference comparison with the original eduPIC paper (Supplementary Section S1 of [P1]):
  table A  - comparison with the paper (values read from arXiv:2103.09642)
  table B  - internal consistency checks (independent of the paper)
  plots    - laid out like Figs 9-13 of the paper

Usage:
    python3 analysis/edupic_ref_compare.py runs/2026-10-15_edupic_ar_ref [--no-plots]

Reads the eduPIC output files of a measurement run (`./atmPIC1D <n> m`) from the run
directory. Writes `compare_results.txt` and `compare_fig*.png` into the same run
directory (output is never committed). Exit code 1 if any check FAILs.

Units: SI throughout (m, s, V, V/m, A/m^2, W/m^3, m^-3, m^-3 s^-1), energies in eV,
as in eduPIC ([P1]). Plots use scaled units stated on the axes.

Status values: PASS / FAIL against the tolerance in [P1]; INFO when
the plan gives no numeric tolerance (shape, figure read by eye), and for the B2
electron flux (choice of 2026-10-16, Poisson sigma not reliable); tolerances marked
"(prov.)" are provisional, proposed here and not yet agreed (none since 2026-10-16:
B3 4 %, B4 2 %, B6 0.5 % agreed with the user).
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Physical constant, same value as src/atmPIC1D.cpp [C]
E_CHARGE = 1.60217662e-19

# Digitized paper Figs 12 and 13 (analysis/digitize_edupic_fig.py). Columns: eps [eV],
# log10 f [eV^-3/2] (Fig. 12) or F [eV^-1] (Fig. 13), half-width of the drawn line, pixel count
FIG12_CSV = Path(__file__).parent / "data" / "donko2021_fig12_eepf.csv"
FIG13_CSV = Path(__file__).parent / "data" / "donko2021_fig13_ifedf.csv"
FIG13_PX = 1 / 2.744e4   # one pixel of Fig. 13 [eV^-1] (digitizer calibration)

# Run parameter not written to info.txt. Must match the binary that produced the
# run (src/atmPIC1D.cpp): fictive electrode area [m^2].
ELECTRODE_AREA = 1.0e-4

# Colors (categorical slots 1-2 of the dataviz reference palette); paper values in ink
C_E, C_I, C_REF = "#2a78d6", "#eb6834", "#0b0b0b"


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

XT_NAMES = ["pot", "efield", "ne", "ni", "je", "ji", "powere", "poweri",
            "meanee", "meanei", "ioniz"]


def parse_info(path):
    """Return (dict label -> float, raw text) from the code's info.txt."""
    text = path.read_text()
    vals = {}
    for line in text.splitlines():
        m = re.match(r"^(.+?)\s*=\s*([-+0-9.eE]+)", line)
        if m:
            vals[m.group(1).strip()] = float(m.group(2))
    return vals, text


def load_run(run):
    info, info_text = parse_info(run / "info.txt")
    if "VIOLATED" in info_text or "Total power density (average)" not in info_text:
        sys.exit(f"{run}/info.txt reports violated conditions or is incomplete; "
                 "eduPIC wrote no diagnostics.")
    d = dict(info=info, info_text=info_text)
    d["L"] = info["Gap distance"]                       # [m]
    d["N_G"] = int(info["# of grid divisions"])         # grid points incl. electrodes ([P1])
    d["f"] = info["Frequency"]                          # [Hz]
    d["T"] = 1.0 / d["f"]                               # [s]
    d["N_T"] = int(info["# of time steps / period"])
    d["W"] = info["Superparticle weight"]
    d["ncyc"] = int(info["# of simulation cycles in this run"])
    d["DX"] = d["L"] / (d["N_G"] - 1)                   # [m]
    d["x"] = np.arange(d["N_G"]) * d["DX"]              # [m]

    d["conv"] = np.loadtxt(run / "conv.dat")            # cycle, N_e, N_i (superparticles)
    d["dens"] = np.loadtxt(run / "density.dat")         # x [m], n_e, n_i [m^-3]
    d["eepf"] = np.loadtxt(run / "eepf.dat")            # eps [eV], f [eV^-3/2]
    d["ifed"] = np.loadtxt(run / "ifed.dat")            # eps [eV], F_pow, F_gnd [eV^-1]
    d["xt"] = {n: np.loadtxt(run / f"{n}_xt.dat") for n in XT_NAMES}   # rows x, cols t

    shape = d["xt"]["ne"].shape
    if shape[0] != d["N_G"] or d["dens"].shape[0] != d["N_G"]:
        sys.exit(f"grid mismatch: XT rows {shape[0]}, density rows {d['dens'].shape[0]}, "
                 f"N_G {d['N_G']}")
    d["N_XT"] = shape[1]
    # Column k averages steps k*N_BIN ... (k+1)*N_BIN-1; bin centre in time [s]
    d["t"] = (np.arange(d["N_XT"]) + 0.5) * d["T"] / d["N_XT"]
    return d


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def mirror(a, n_xt):
    """a(x, t) -> a(L - x, t + T/2) for an XT array (rows x, cols t)."""
    return np.roll(a[::-1], -(n_xt // 2), axis=1)


def cumtrapz0(y, x):
    """Cumulative trapezoidal integral along axis 0, starting at 0."""
    dx = np.diff(x)[:, None] if y.ndim == 2 else np.diff(x)
    inc = 0.5 * (y[1:] + y[:-1]) * dx
    return np.concatenate([np.zeros_like(y[:1]), np.cumsum(inc, axis=0)])


def sheath_edge(ne, ni, x):
    """Sheath width s(t) [m] from one electrode, Brinkmann criterion.

    int_0^s n_e dx = int_s^{L/2} (n_i - n_e) dx, equivalent to
    int_0^s n_i dx = int_0^{L/2} (n_i - n_e) dx (unique root, LHS monotonic).
    ne, ni: XT arrays over the half gap, row 0 at the electrode; x: distance [m].
    Brinkmann, J. Appl. Phys. 102, 093303 (2007), eq. (13) (ref. [134] of eduPIC arXiv v1,
    [141] of the journal version); confirmed 2026-10-16 in the original and in
    Klich et al., PSST 31, 045014 (2022), doi:10.1088/1361-6595/ac5dd3, arXiv:2107.00270
    (Q(t) = e int_0^{x_B} (n_i - n_e) dx = e int_0^s n_i dx). There x_B is the first point
    that is quasineutral over the whole RF period; using L/2 instead changes max s by
    < 0.03 mm and s(t) by < 0.11 mm here ([P1]).
    """
    q = cumtrapz0(ni - ne, x)[-1]
    c = cumtrapz0(ni, x)
    return np.array([np.interp(q[k], c[:, k], x) for k in range(ne.shape[1])])


def window_mean(x, y, x0, w):
    m = np.abs(x - x0) <= w
    return y[m].mean()


def ifed_peaks(F):
    """Bin indices of IFEDF peaks: maxima of the 3-bin running mean within +-5 bins, F > 2e-3 eV^-1."""
    s = np.convolve(F, np.ones(3) / 3, mode="same")
    return [j for j in range(len(s)) if s[j] > 2e-3 and s[j] == s[max(0, j - 5):j + 6].max()]


def fmt(v):
    if isinstance(v, str):
        return v
    return f"{v:.4g}"


class Table:
    def __init__(self, title):
        self.title, self.rows = title, []

    def add(self, cid, quantity, ours, ref, tol, status, note=""):
        self.rows.append((cid, quantity, ours, ref, tol, status, note))

    def render(self):
        hdr = ("#", "Quantity", "Ours", "Reference", "Tolerance", "Status")
        rows = [r[:6] for r in self.rows]
        w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(6)]
        line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()
        out = [self.title, line(hdr), line(["-" * n for n in w])]
        for r in self.rows:
            out.append(line(r[:6]))
            if r[6]:
                out.append(" " * (w[0] + 2) + "note: " + r[6])
        return "\n".join(out)


def rel_status(ours, lo, hi, tol):
    """PASS if lo*(1-tol) <= ours <= hi*(1+tol) (lo, hi > 0)."""
    return "PASS" if lo * (1 - tol) <= ours <= hi * (1 + tol) else "FAIL"


def pg(a, b, unit=""):
    """'mean (pow a / gnd b)' string; a, b are the powered / grounded side values."""
    return f"{fmt(0.5 * (a + b))}{unit} (pow {fmt(a)} / gnd {fmt(b)})"


# ----------------------------------------------------------------------------
# Table A: comparison with the paper
# ----------------------------------------------------------------------------

def table_a(d):
    A = Table("A. Comparison with Donko et al. 2021 (fig. = read by eye, +-5-10 %)")
    x, t, L, N_G, N_XT = d["x"], d["t"], d["L"], d["N_G"], d["N_XT"]
    xt, info = d["xt"], d["info"]
    h = N_G // 2                       # rows 0..h-1: powered half, h..N_G-1: grounded half
    ic = [h - 1, h] if N_G % 2 == 0 else [h, h]   # nodes nearest to L/2 (mirror pair)
    res = {}

    # A1 superparticle numbers in the measurement run
    conv = d["conv"]
    meas = conv[:, 0] > conv[-1, 0] - d["ncyc"]
    ne_m, ni_m = conv[meas, 1].mean(), conv[meas, 2].mean()
    ne_sd, ni_sd = conv[meas, 1].std(), conv[meas, 2].std()
    # first cycle whose 50-cycle running mean of N_e is within 1 % of the measurement mean
    rm = np.convolve(conv[:, 1], np.ones(50) / 50, mode="valid")
    c_conv = int(conv[np.argmax(np.abs(rm / ne_m - 1) < 0.01) + 49, 0])
    A.add("A1", "N_e superparticles", f"{ne_m:.4g} +- {ne_sd:.2g}", "1.07e5", "+-3 %",
          rel_status(ne_m, 1.07e5, 1.07e5, 0.03),
          f"mean +- std over cycles {int(conv[meas, 0][0])}-{int(conv[-1, 0])}; "
          f"N_e within 1 % of final from cycle ~{c_conv} (paper ~1500)")
    A.add("A1", "N_i superparticles", f"{ni_m:.4g} +- {ni_sd:.2g}", "1.12-1.13e5", "+-3 %",
          rel_status(ni_m, 1.12e5, 1.13e5, 0.03))
    res["c_conv"] = c_conv

    # A2 peak density at L/2
    dens = d["dens"]
    ne_c, ni_c = dens[ic, 1], dens[ic, 2]
    A.add("A2", "n_e at L/2 [m^-3]", pg(ne_c[0], ne_c[1]), "7.5e15 (fig.)", "+-7 %",
          rel_status(ne_c.mean(), 7.5e15, 7.5e15, 0.07),
          f"nodes {ic[0]}, {ic[1]} (x = {x[ic[0]]*1e3:.3f}, {x[ic[1]]*1e3:.3f} mm); "
          f"max n_e over x {dens[:, 1].max():.4g}")
    A.add("A2", "n_i at L/2 [m^-3]", pg(ni_c[0], ni_c[1]), "7.5e15 (fig.)", "+-7 %",
          rel_status(ni_c.mean(), 7.5e15, 7.5e15, 0.07))

    # A3 ion density at the electrodes; where n_e << n_i
    ni_p, ni_g = dens[0, 2], dens[-1, 2]
    ratio = dens[:, 1] / dens[:, 2]
    x05_p = x[np.argmax(ratio >= 0.5)]                  # first node from x = 0 with n_e/n_i >= 0.5
    x05_g = x[N_G - 1 - np.argmax(ratio[::-1] >= 0.5)]  # same from x = L
    A.add("A3", "n_i at electrodes [m^-3]", pg(ni_p, ni_g), "0.3e15 (fig.)", "shape", "INFO",
          "eduPIC doubles the electrode-node density (half cell)")
    A.add("A3", "x where n_e/n_i = 0.5 [mm]",
          f"pow {x05_p*1e3:.2f} / gnd {x05_g*1e3:.2f}", "n_e<<n_i for x<~5, x>~20", "shape",
          "INFO", "compare plot compare_fig10.png with paper Fig. 10")

    # A4 space- and time-averaged power density
    pe, pi = info["Electron power density (average)"], info["Ion power density (average)"]
    pe_h = xt["powere"][:h].mean(), xt["powere"][h:].mean()
    pi_h = xt["poweri"][:h].mean(), xt["poweri"][h:].mean()
    A.add("A4", "<P_e> [W m^-3]", f"{fmt(pe)} (halves {fmt(pe_h[0])} / {fmt(pe_h[1])})",
          "1.58e3 (text)", "+-10 %", rel_status(pe, 1.58e3, 1.58e3, 0.10),
          "info.txt value; halves = powered / grounded half of the gap (noise estimate)")
    A.add("A4", "<P_i> [W m^-3]", f"{fmt(pi)} (halves {fmt(pi_h[0])} / {fmt(pi_h[1])})",
          "3.28e3 (text)", "+-10 %", rel_status(pi, 3.28e3, 3.28e3, 0.10))

    # A5 bulk electron current density amplitude at L/2
    amp = [0.5 * (xt["je"][i].max() - xt["je"][i].min()) for i in ic]
    A.add("A5", "j_e amplitude at L/2 [A m^-2]", pg(*amp), "18-20 (text)", "+-10 %",
          rel_status(np.mean(amp), 18, 20, 0.10), "(max - min)/2 over the RF period")

    # A6 ion current density at the electrodes, time averaged
    ji_p, ji_g = xt["ji"][0].mean(), xt["ji"][-1].mean()
    A.add("A6", "<j_i> at electrodes [A m^-2]", f"pow {fmt(ji_p)} / gnd {fmt(ji_g)}",
          "-0.4 / +0.4 (text)", "+-10 %",
          "PASS" if ji_p < 0 < ji_g and rel_status(0.5 * (ji_g - ji_p), 0.4, 0.4, 0.10) == "PASS"
          else "FAIL", "sign: powered electrode at x = 0, ions move towards -x")
    res["ji"] = (ji_p, ji_g)

    # A7 maximum sheath width (Brinkmann criterion)
    ne, ni = xt["ne"], xt["ni"]
    s_p = sheath_edge(ne[:h], ni[:h], x[:h])
    s_g = sheath_edge(ne[::-1][:h], ni[::-1][:h], x[:h])      # distance from x = L
    res["s_p"], res["s_g"] = s_p, s_g
    A.add("A7", "max sheath width [mm]", pg(s_p.max() * 1e3, s_g.max() * 1e3), "6 (fig.)",
          "+-0.5 mm", "PASS" if abs(0.5 * (s_p.max() + s_g.max()) * 1e3 - 6) <= 0.5 else "FAIL",
          "Brinkmann criterion (eduPIC ref. [134]), checked 2026-10-16")

    # A8 peak electric field
    E = xt["efield"]
    emax = np.abs(E[:h]).max(), np.abs(E[h:]).max()
    A.add("A8", "max |E| [V m^-1]", pg(*emax), "5-6e4 (fig.)", "+-15 %",
          rel_status(np.mean(emax), 5e4, 6e4, 0.15))

    # A9 electron power density range
    P = xt["powere"]
    pmin, pmax = (P[:h].min(), P[h:].min()), (P[:h].max(), P[h:].max())
    A.add("A9", "min P_e(x,t) [W m^-3]", pg(*pmin), "-4e4 (fig.)", "+-20 %",
          rel_status(-np.mean(pmin), 4e4, 4e4, 0.20))
    A.add("A9", "max P_e(x,t) [W m^-3]", pg(*pmax), "6e4 (fig.)", "+-20 %",
          rel_status(np.mean(pmax), 6e4, 6e4, 0.20))

    # A10 ion power density maximum
    Pi = xt["poweri"]
    pimax = Pi[:h].max(), Pi[h:].max()
    A.add("A10", "max P_i(x,t) [W m^-3]", pg(*pimax), "2.5e4 (fig.)", "+-20 %",
          rel_status(np.mean(pimax), 2.5e4, 2.5e4, 0.20))

    # A11 mean electron energy: bulk (time average at L/2) and maximum
    me = xt["meanee"]
    bulk = [me[i].mean() for i in ic]
    bulk_rng = me[ic].min(), me[ic].max()
    ok = 1.5 - 0.3 <= np.mean(bulk) <= 2.0 + 0.3
    A.add("A11", "<eps_e> at L/2, time avg [eV]", pg(*bulk), "1.5-2 (text)", "+-0.3 eV",
          "PASS" if ok else "FAIL",
          f"range over the RF period at L/2: {bulk_rng[0]:.3g}-{bulk_rng[1]:.3g} eV")
    mask = ne > 0.01 * ne.max()            # exclude cells with almost no electrons
    me_max = me[:h][mask[:h]].max(), me[h:][mask[h:]].max()
    A.add("A11", "max <eps_e>(x,t) [eV]", pg(*me_max), "~5 (fig.)", "-", "INFO",
          "over cells with n_e > 1 % of max n_e")

    # A12 maximum mean ion energy
    mi = xt["meanei"]
    mimax = mi[:h].max(), mi[h:].max()
    A.add("A12", "max <eps_i>(x,t) [eV]", pg(*mimax), "20 (text)", "+-15 %",
          rel_status(np.mean(mimax), 20, 20, 0.15))

    # A13 ionization rate maxima (powered half: t ~ 20 ns, x ~ 8 mm; grounded: 57 ns, 17 mm).
    # The maximum is broad (>= 90 % region spans ~6 ns x 2 mm), so its single-cell argmax is
    # set by noise; the position is the rate-weighted centroid of the >= 90 % region.
    R = xt["ioniz"]
    for side, rows, (t_ref, x_ref) in (("pow", slice(0, h), (20e-9, 8e-3)),
                                       ("gnd", slice(h, N_G), (57e-9, 17e-3))):
        sub = R[rows]
        rmax = sub.max()
        i, k = np.unravel_index(np.argmax(sub), sub.shape)
        w = sub * (sub >= 0.9 * rmax)
        tc = (w.sum(axis=0) * t).sum() / w.sum()
        xc = (w.sum(axis=1) * x[rows]).sum() / w.sum()
        ok = (rel_status(rmax, 1e21, 1e21, 0.20) == "PASS" and abs(tc - t_ref) <= 2e-9
              and abs(xc - x_ref) <= 1e-3)
        A.add("A13", f"max ionization rate, {side} half",
              f"{rmax:.3g} m^-3 s^-1 at t={tc*1e9:.1f} ns, x={xc*1e3:.2f} mm",
              f"1e21 at {t_ref*1e9:.0f} ns, {x_ref*1e3:.0f} mm (fig.)", "+-20 %, 2 ns, 1 mm",
              "PASS" if ok else "FAIL",
              f"centroid of the >= 90 % region; single-cell argmax at t={t[k]*1e9:.1f} ns, "
              f"x={x[rows][i]*1e3:.2f} mm")

    # A14 EEPF at the centre (0.45 L < x < 0.55 L) vs the digitized paper curve (2026-10-16).
    # Ratio ours/paper in 0.5 eV windows; ours = window mean of f, paper = window mean of log10 f.
    eps, f = d["eepf"][:, 0], d["eepf"][:, 1]
    pd = np.loadtxt(FIG12_CSV, delimiter=",")
    for lo, hi, tol in ((0.5, 30.0, 0.10), (30.0, 45.0, None)):
        cen = np.arange(lo + 0.25, hi, 0.5)
        ratio = np.array([window_mean(eps, f, c, 0.25)
                          / 10 ** window_mean(pd[:, 0], pd[:, 1], c, 0.25) for c in cen])
        k = np.argmax(np.abs(ratio - 1))
        A.add("A14", f"EEPF ours/paper, {lo:g}-{hi:g} eV",
              f"{ratio.min():.3f}..{ratio.max():.3f} (worst {ratio[k]:.3f} at {cen[k]:.2f} eV)",
              "1 (digitized Fig. 12)", f"+-{tol:.0%}" if tol else "-",
              ("PASS" if np.abs(ratio - 1).max() <= tol else "FAIL") if tol else "INFO",
              "0.5 eV windows; drawn line +-0.07 decade below 2 eV, +-0.03 decade at 5-30 eV"
              if tol else "noisy tail in both curves")

    # A15 IFEDF at the powered electrode vs the digitized paper Fig. 13 (2026-10-16).
    # Peaks are found with the same finder on both curves; the paper curve is sampled at our
    # bin centres (1 eV bins, as in the paper).
    ei, Fp, Fg = d["ifed"][:, 0], d["ifed"][:, 1], d["ifed"][:, 2]
    dig = np.loadtxt(FIG13_CSV, delimiter=",")
    Fref = np.interp(ei, dig[:, 0], dig[:, 1], left=np.nan, right=np.nan)
    peaks = {"pow": ifed_peaks(Fp), "gnd": ifed_peaks(Fg)}
    res["peaks"] = peaks
    ref_pk = ifed_peaks(np.nan_to_num(Fref))
    for n, jr in enumerate(ref_pk, 1):
        j = min(peaks["pow"], key=lambda j: abs(ei[j] - ei[jr]))
        jg = min(peaks["gnd"], key=lambda j: abs(ei[j] - ei[jr]))
        ours = (f"{ei[j]:.1f} eV, F={Fp[j]:.3g} eV^-1 (gnd {ei[jg]:.1f} eV, {Fg[jg]:.3g})")
        ref = f"{ei[jr]:.1f} eV, {Fref[jr]:.3g} eV^-1 (dig.)"
        if n <= 5:
            ok = abs(ei[j] - ei[jr]) <= 2 and rel_status(Fp[j], Fref[jr], Fref[jr], 0.10) == "PASS"
            A.add("A15", f"IFEDF peak {n}", ours, ref, "+-2 eV, +-10 %", "PASS" if ok else "FAIL",
                  "fifth peak: double hump ~80 / ~85 eV in both curves" if n == 5 else "")
        else:
            A.add("A15", f"IFEDF peak {n} (paper only)", f"F({ei[jr]:.1f} eV)={Fp[jr]:.3g} eV^-1",
                  ref, "-", "INFO", "small bump; not a local maximum of ours within +-5 bins")
    # whole curve: chi^2 with Poisson noise in both runs (paper ion count assumed equal to ours)
    # plus 1 px digitization error; stops at 120 eV, where the paper line sits on the frame
    Np = d["info"]["Ion flux at powered electrode"] * ELECTRODE_AREA * d["ncyc"] * d["T"] / d["W"]
    dE = ei[1] - ei[0]
    m = np.isfinite(Fref) & (ei < 120) & (Fp + Fref > 0)
    var = (Fp[m] + Fref[m]) / (Np * dE) + FIG13_PX ** 2
    chi2 = ((Fp[m] - Fref[m]) ** 2 / var).sum()
    dof = m.sum()
    z = (chi2 - dof) / np.sqrt(2 * dof)
    A.add("A15", "IFEDF ours vs paper, chi^2/dof", f"{chi2:.1f}/{dof} (z = {z:+.1f})", "~1",
          "z < 3", "PASS" if z < 3 else "FAIL",
          f"0.5-119.5 eV; Poisson in both ({Np:.0f} ions each) + 1 px = {FIG13_PX:.1e} eV^-1")
    cum = np.cumsum(Fp) * (ei[1] - ei[0])
    A.add("A15", "IFEDF tail (powered) [eV]",
          f"99.9 % below {ei[np.argmax(cum >= 0.999)]:.0f}; last nonzero bin "
          f"{ei[np.nonzero(Fp)[0][-1]]:.1f}", "120-125 (fig.)", "-", "INFO")
    return A, res


# ----------------------------------------------------------------------------
# Table B: internal consistency
# ----------------------------------------------------------------------------

def table_b(d, res):
    B = Table("B. Internal consistency")
    info, xt, x, N_G, N_XT = d["info"], d["xt"], d["x"], d["N_G"], d["N_XT"]
    t_run = d["ncyc"] * d["T"]                                   # measured time [s]
    n_count = lambda flux: flux * ELECTRODE_AREA * t_run / d["W"]   # absorbed superparticles

    # B1 stability and accuracy conditions
    conds = re.findall(r"^(.+?)\s*=\s*([-+0-9.eE]+) \(OK if less than ([0-9.]+)",
                       d["info_text"], flags=re.M)
    bad = [c[0] for c in conds if float(c[1]) >= float(c[2])]
    B.add("B1", "info.txt stability conditions",
          ", ".join(f"{float(c[1]):.3g}<{c[2]}" for c in conds), "all OK", "-",
          "PASS" if len(conds) == 4 and not bad else "FAIL")
    e_cfl = info["Max e- energy for CFL     condition"]
    eps, f = d["eepf"][:, 0], d["eepf"][:, 1]
    de = eps[1] - eps[0]
    frac = (f * np.sqrt(eps) * de)[eps > e_cfl].sum()
    B.add("B1", f"EEPF fraction above CFL energy {e_cfl:.3g} eV", f"{frac:.2g}", "<< 1", "-",
          "INFO", "centre EEPF only (0.45-0.55 L)")

    # B2 powered vs grounded: fluxes and mean ion energy vs Poisson noise
    for name in ("Ion flux", "Electron flux"):
        a = info[f"{name} at powered electrode"]
        b = info[f"{name} at grounded electrode"]
        sig = np.sqrt(1 / n_count(a) + 1 / n_count(b))
        rd = (a - b) / (0.5 * (a + b))
        B.add("B2", f"{name} pow/gnd [m^-2 s^-1]", f"{a:.4g} / {b:.4g} (diff {rd:+.2%})",
              "equal", f"3 sigma Poisson = {3*sig:.2%}",
              # electrons: INFO (Supplementary Section S1 of [P1])
              "INFO" if name == "Electron flux" else "PASS" if abs(rd) <= 3 * sig else "FAIL",
              "INFO, not PASS/FAIL: sigma assumes independent losses; electrons leave in "
              "bursts at sheath collapse and a DC current can drift (B5), so it may be too small"
              if name == "Electron flux" else "")
    ei, Fp, Fg = d["ifed"][:, 0], d["ifed"][:, 1], d["ifed"][:, 2]
    dE = ei[1] - ei[0]
    Np = n_count(info["Ion flux at powered electrode"])
    Ng = n_count(info["Ion flux at grounded electrode"])
    ep, eg = info["Mean ion energy at powered electrode"], info["Mean ion energy at grounded electrode"]
    sd = lambda F, m: np.sqrt((F * dE * (ei - m) ** 2).sum())
    sig = np.sqrt(sd(Fp, ep) ** 2 / Np + sd(Fg, eg) ** 2 / Ng)
    B.add("B2", "mean ion energy pow/gnd [eV]", f"{ep:.4g} / {eg:.4g} (diff {ep-eg:+.3g})",
          "equal", f"3 sigma = {3*sig:.2g} eV", "PASS" if abs(ep - eg) <= 3 * sig else "FAIL")
    # two-sample chi^2 on the IFED counts
    cp, cg = np.rint(Fp * dE * Np), np.rint(Fg * dE * Ng)
    m = (cp + cg) > 0
    chi2 = (((np.sqrt(Ng / Np) * cp - np.sqrt(Np / Ng) * cg) ** 2)[m] / (cp + cg)[m]).sum()
    dof = m.sum() - 1
    z = (chi2 - dof) / np.sqrt(2 * dof)
    B.add("B2", "IFEDF pow vs gnd, chi^2/dof", f"{chi2:.1f}/{dof} (z = {z:+.1f})",
          "~1", "z < 3", "PASS" if z < 3 else "FAIL",
          f"counts from flux: {Np:.0f} / {Ng:.0f} ions; assumes Poisson bins")

    # B3 symmetry
    dens = d["dens"]
    for col, name in ((1, "n_e(x)"), (2, "n_i(x)")):
        a = dens[:, col]
        r = np.linalg.norm(a - a[::-1]) / np.linalg.norm(a + a[::-1]) * 2
        B.add("B3", f"symmetry {name}, density.dat", f"{r:.2%}", "0", "4 %",
              "PASS" if r < 0.04 else "FAIL", "rel. L2 norm of a(x) - a(L-x)")
    ne = xt["ne"]
    good = (ne > 0.01 * ne.max()) & (mirror(ne, N_XT) > 0.01 * ne.max())
    for n in XT_NAMES[1:]:          # pot needs the V0 cos(wt) offset; E covers it
        sgn = -1 if n in ("efield", "je", "ji") else 1
        a = xt[n]
        b = sgn * mirror(a, N_XT)
        msk = good if n == "meanee" else np.ones_like(a, dtype=bool)
        r = 2 * np.linalg.norm((a - b)[msk]) / np.linalg.norm((a + b)[msk])
        B.add("B3", f"symmetry {n}_xt", f"{r:.2%}", "0", "4 %",
              "PASS" if r < 0.04 else "FAIL")
    B.rows[-1] = B.rows[-1][:6] + ("a(x,t) vs s*a(L-x,t+T/2), s=-1 for E, j; "
                                   "meanee only where n_e > 1 % of max",)

    # B4 ion flux vs ion current density at the electrodes
    ji_p, ji_g = res["ji"]
    for side, j, key in (("pow", ji_p, "powered"), ("gnd", ji_g, "grounded")):
        G = info[f"Ion flux at {key} electrode"]
        rd = abs(j) / E_CHARGE / G - 1
        B.add("B4", f"|j_i|/e vs Gamma_i, {side}", f"{abs(j)/E_CHARGE:.4g} vs {G:.4g} ({rd:+.1%})",
              "equal", "2 %", "PASS" if abs(rd) <= 0.02 else "FAIL",
              "j_i from the electrode node of ji_xt" if side == "pow" else "")

    # B5 no net DC current at each electrode; global particle balance
    for side, key in (("pow", "powered"), ("gnd", "grounded")):
        ge, gi = info[f"Electron flux at {key} electrode"], info[f"Ion flux at {key} electrode"]
        sig = np.sqrt(1 / n_count(ge) + 1 / n_count(gi))
        rd = (ge - gi) / gi
        B.add("B5", f"Gamma_e - Gamma_i, {side}", f"{rd:+.2%} of Gamma_i", "0",
              f"3 sigma Poisson = {3*sig:.2%}", "PASS" if abs(rd) <= 3 * sig else "FAIL",
              "no blocking capacitor: a DC current is allowed, but its mean is 0 by symmetry"
              if side == "pow" else "")
    conv = d["conv"]
    i0 = np.nonzero(conv[:, 0] == conv[-1, 0] - d["ncyc"])[0]
    if i0.size:
        dNe = conv[-1, 1] - conv[i0[0], 1]
        dNi = conv[-1, 2] - conv[i0[0], 2]
        lost_e = n_count(info["Electron flux at powered electrode"]
                         + info["Electron flux at grounded electrode"])
        lost_i = n_count(info["Ion flux at powered electrode"]
                         + info["Ion flux at grounded electrode"])
        # ionization creates e-ion pairs: lost_e - lost_i = dN_i - dN_e exactly
        tol = 5e-4 * (lost_e + lost_i)       # info.txt fluxes have 5 significant digits
        diff = (lost_e - lost_i) - (dNi - dNe)
        B.add("B5", "particle balance lost_e-lost_i = dN_i-dN_e",
              f"{lost_e-lost_i:.0f} vs {dNi-dNe:.0f}", "equal", f"{tol:.0f} (rounding)",
              "PASS" if abs(diff) <= tol else "FAIL", "superparticles over the measurement run")

    # B6 quasi-neutral bulk
    h = N_G // 2
    ic = [h - 1, h] if N_G % 2 == 0 else [h, h]
    q = dens[ic, 1].mean() / dens[ic, 2].mean()
    B.add("B6", "n_e/n_i at L/2", f"{q:.4f}", "1", "0.5 %",
          "PASS" if abs(q - 1) <= 0.005 else "FAIL")

    # B7 normalizations and mean ion energy from ifed.dat
    for side, F, key in (("pow", Fp, "powered"), ("gnd", Fg, "grounded")):
        m1 = (ei * F).sum() * dE
        ref = info[f"Mean ion energy at {key} electrode"]
        B.add("B7", f"mean ion energy from ifed.dat, {side} [eV]", f"{m1:.5g} vs {ref:.5g}",
              "equal", "1e-3 rel.", "PASS" if abs(m1 / ref - 1) <= 1e-3 else "FAIL")
    for name, integ in (("int F_pow d(eps)", Fp.sum() * dE),
                        ("int F_gnd d(eps)", Fg.sum() * dE),
                        ("int f sqrt(eps) d(eps)", (f * np.sqrt(eps)).sum() * de)):
        B.add("B7", f"normalization {name}", f"{integ:.6f}", "1", "1e-3",
              "PASS" if abs(integ - 1) <= 1e-3 else "FAIL")
    return B


# ----------------------------------------------------------------------------
# Plots (layout of Figs 9-13; paper values read by eye shown as black markers)
# ----------------------------------------------------------------------------

def style(ax):
    ax.grid(True, color="#e0e0e0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plots(d, res, run):
    x_mm, t_ns = d["x"] * 1e3, d["t"] * 1e9
    xt = d["xt"]

    # Fig 9: convergence
    c = d["conv"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(c[:, 0], c[:, 1], color=C_E, lw=1.5, label="electrons")
    ax.plot(c[:, 0], c[:, 2], color=C_I, lw=1.5, label="ions")
    ax.axvspan(c[-1, 0] - d["ncyc"], c[-1, 0], color="#f0f0f0", zorder=0)
    ax.text(c[-1, 0] - d["ncyc"] / 2, 0.5e4, "measurement", ha="center", color="#52514e")
    ax.plot([1500, 1500], [1.07e5, 1.125e5], "o", color=C_REF, ms=7, label="paper (fig.)")
    ax.set(xlabel="RF cycle", ylabel="number of superparticles",
           title="Convergence (cf. paper Fig. 9)")
    ax.legend(frameon=False, loc="center right")
    style(ax)
    fig.tight_layout()
    fig.savefig(run / "compare_fig09.png", dpi=150)
    plt.close(fig)

    # Fig 10: time-averaged densities
    dens = d["dens"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x_mm, dens[:, 1] / 1e15, color=C_E, lw=2, label="electrons")
    ax.plot(x_mm, dens[:, 2] / 1e15, color=C_I, lw=2, label="ions")
    ax.plot([12.5, 0, 25], [7.5, 0.3, 0.3], "o", color=C_REF, ms=7, label="paper (fig.)")
    ax.set(xlabel="x [mm]", ylabel="density [10$^{15}$ m$^{-3}$]",
           title="Time-averaged densities (cf. paper Fig. 10)", xlim=(0, 25))
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(run / "compare_fig10.png", dpi=150)
    plt.close(fig)

    # Fig 11: XT maps. Color limits from the paper values in table A where known.
    panels = [  # name, scale, unit label, (vmin, vmax), diverging
        ("pot", 1, "potential [V]", (-250, 250), True),
        ("efield", 1e-3, "E [kV m$^{-1}$]", (-60, 60), True),
        ("ne", 1e-15, "n$_e$ [10$^{15}$ m$^{-3}$]", (0, 8), False),
        ("ni", 1e-15, "n$_i$ [10$^{15}$ m$^{-3}$]", (0, 8), False),
        ("je", 1, "j$_e$ [A m$^{-2}$]", (-20, 20), True),
        ("ji", 1, "j$_i$ [A m$^{-2}$]", (-0.4, 0.4), True),
        ("powere", 1e-3, "P$_e$ [kW m$^{-3}$]", (-40, 60), True),
        ("poweri", 1e-3, "P$_i$ [kW m$^{-3}$]", (0, 25), False),
        ("meanee", 1, "<$\\epsilon_e$> [eV]", (0, 5), False),
        ("meanei", 1, "<$\\epsilon_i$> [eV]", (0, 20), False),
        ("ioniz", 1e-21, "ionization [10$^{21}$ m$^{-3}$ s$^{-1}$]", (0, 1), False),
    ]
    fig, axs = plt.subplots(4, 3, figsize=(13, 13), sharex=True, sharey=True)
    for ax, (n, sc, lab, (lo, hi), div) in zip(axs.flat, panels):
        if div:
            norm = matplotlib.colors.TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)
            im = ax.pcolormesh(t_ns, x_mm, xt[n] * sc, cmap="RdBu_r", norm=norm,
                               shading="nearest", rasterized=True)
        else:
            im = ax.pcolormesh(t_ns, x_mm, xt[n] * sc, cmap="Blues", vmin=lo, vmax=hi,
                               shading="nearest", rasterized=True)
        ax.plot(t_ns, res["s_p"] * 1e3, color="#7a7a7a", lw=1.2)
        ax.plot(t_ns, (d["L"] - res["s_g"]) * 1e3, color="#7a7a7a", lw=1.2)
        fig.colorbar(im, ax=ax).set_label(lab)
    axs.flat[-1].axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("x [mm]")
    for ax in axs[-1, :2]:
        ax.set_xlabel("t [ns]")
    axs[-2, 2].set_xlabel("t [ns]")
    axs[-2, 2].xaxis.set_tick_params(labelbottom=True)
    axs.flat[10].plot([20, 57], [8, 17], "x", color=C_REF, ms=9, mew=2)
    fig.suptitle("Spatio-temporal distributions (cf. paper Fig. 11); gray: sheath edges "
                 "(Brinkmann criterion); black x: paper ionization maxima")
    fig.tight_layout()
    fig.savefig(run / "compare_fig11.png", dpi=120)
    plt.close(fig)

    # Fig 12: EEPF at the centre
    eps, f = d["eepf"][:, 0], d["eepf"][:, 1]
    fig, ax = plt.subplots(figsize=(6, 4))
    pd = np.loadtxt(FIG12_CSV, delimiter=",")
    # empty bins left as gaps, not bridged by the line
    ax.semilogy(eps, np.where(f > 0, f, np.nan), color=C_E, lw=1.5, label="this run")
    ax.semilogy(pd[:, 0], 10 ** pd[:, 1], color=C_REF, lw=1, ls="--",
                label="paper Fig. 12 (digitized)")
    ax.set(xlabel="$\\epsilon$ [eV]", ylabel="EEPF [eV$^{-3/2}$]", xlim=(0, 60),
           title="EEPF at the centre (cf. paper Fig. 12)")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(run / "compare_fig12.png", dpi=150)
    plt.close(fig)

    # Fig 13: IFEDF at the electrodes
    ei, Fp, Fg = d["ifed"][:, 0], d["ifed"][:, 1], d["ifed"][:, 2]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ei, Fp, color=C_E, lw=1.5, label="powered")
    ax.plot(ei, Fg, color=C_I, lw=1.0, label="grounded")
    dig = np.loadtxt(FIG13_CSV, delimiter=",")
    ax.plot(dig[:, 0], dig[:, 1], color=C_REF, lw=1, ls="--", label="paper Fig. 13 (digitized, powered)")
    ax.set(xlabel="$\\epsilon$ [eV]", ylabel="IFEDF [eV$^{-1}$]", xlim=(0, 140),
           title="IFEDF (cf. paper Fig. 13)")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(run / "compare_fig13.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="run directory with eduPIC measurement output")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    d = load_run(args.run)
    A, res = table_a(d)
    B = table_b(d, res)
    head = (f"eduPIC reference comparison, run {args.run.resolve().name}: "
            f"{d['ncyc']} measured cycles, L = {d['L']} m, N_G = {d['N_G']}, "
            f"N_XT = {d['N_XT']}, f = {d['f']:.4g} Hz")
    nfail = sum(r[5] == "FAIL" for r in A.rows + B.rows)
    summary = (f"Summary: {sum(r[5] == 'PASS' for r in A.rows + B.rows)} PASS, {nfail} FAIL, "
               f"{sum(r[5] == 'INFO' for r in A.rows + B.rows)} INFO")
    report = "\n\n".join([head, A.render(), B.render(), summary]) + "\n"
    print(report)
    (args.run / "compare_results.txt").write_text(report)
    if not args.no_plots:
        plots(d, res, args.run)
        print(f"plots written to {args.run}/compare_fig*.png")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
