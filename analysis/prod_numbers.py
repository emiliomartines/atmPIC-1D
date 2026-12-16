#!/usr/bin/env python3
"""Numbers for the [prod] placeholders of paper 1 (sec:discharge, D2, D3(ii)) from a run (2026-11-09).

Usage (from the repository root):
  python3 analysis/prod_numbers.py RUN_DIR [--cycles A-B] [--accel A] [--meas MEAS_DIR] [--layer-frac F]

Part 1, per cycle, from the normal-mode logs of RUN_DIR (conv.dat, meta_log.dat, recomb_log.dat if present):
  - recombination events per cycle as a fraction of the ion inventory N_i (end of the cycle, conv.dat);
  - recombination share of the He* source = He* source of recomb_log.dat / prod of meta_log.dat (prod includes the
    recombination He*: it is deposited into the fluid source accumulator, kind 0; [P1]);
  - He2* loss frequency nu_2 = (conv_k3 - (inv_c - inv_{c-1})) / (<inv> A T_RF) [s^-1], <inv> the mean of the two end
    inventories; conv_k3 is the only He2* source of the fluid (recomb_frac_He2 = 0); A = meta_accel of the cycle
    (--accel, default from RUN_DIR/input.txt; the areal terms of meta_log.dat are integrated over the fluid time A T_RF).
    A cycle that follows a metastable jump (analysis/meta_steady.py writes new inventories between cycles) has no valid
    nu_2 (the inventory step is not a loss); it is flagged when loss/source is outside (0, 3). --accel must match the
    cycles chosen (e.g. 1 for the power run up to cycle 101, 4 for the hold and the recombination restart).
  Normal mode records neither the electrode fluxes nor the ionization, so the loss shares and the residence time need
  a measurement-mode cycle (part 2).
Part 2, with --meas MEAS_DIR (a measurement-mode run, meta_accel 1): info.txt, input.txt, ne_xt, ni_xt, meanee_xt,
  je_xt, efield_xt, ioniz_xt, recomb_xt (if recombination was on), recomb_log.dat, meta_log.dat, conv.dat.
  - Dense layers: contiguous ranges of x where the cycle-mean n_e >= F x its maximum (default F = 0.2); per layer the
    peak n_e [m^-3] and position [um], the n_e-weighted cycle-mean T_e [eV] (drift removed and floored at T_gas as in
    analysis/recomb_check.py and the code's recombination step), |n_i - n_e| / n_i at the peak.
  - Recombination R [m^-2 per period] = x-integral of the time mean of recomb_xt x T_RF (checked against recomb_log.dat);
    share of R inside the layers; effective alpha per layer = sum(recomb) / sum(n_e n_i) over the layer bins [cm^3/s].
  - Electrode ion loss [m^-2 per period] from info.txt (ion fluxes at both electrodes x T_RF; He2+ separately);
    share of the He2+ loss by recombination = R / (R + He2+ electrode loss).
  - Ion residence time = N_i / (electrode ion loss + R) [periods, us]; N_i = x-integral of the time-mean n_i.
  - E/N [Td] (N = p/(k_B T_gas)): quantiles 10/50/90 % of |E|/N weighted by the ground-state ionization ioniz_xt;
    peak over the period of |E|/N at each electrode; time-RMS |E|/N at each layer peak.
  - max over x of dx / lambda_D with the cycle-mean n_e and T_e (bins with >= NMIN electron superparticles).
Units: SI unless stated; areal densities [m^-2]; Td = 1e-21 V m^2. Prints a table; no files written.
"""
import re
import sys
from pathlib import Path

import numpy as np

me, e, kB, eps0 = 9.1093837e-31, 1.602176634e-19, 1.380649e-23, 8.8541878128e-12
NMIN = 5.0


def opt(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def key(path, k):
    for line in Path(path).read_text().splitlines():
        p = line.split("#")[0].split("=")
        if len(p) == 2 and p[0].strip() == k:
            return p[1].strip()
    return None


def table(path):
    """numeric rows of a whitespace log with '#' comments, as a dict cycle -> row"""
    a = np.loadtxt(path, comments="#", ndmin=2)
    return {int(r[0]): r for r in a}


run = Path(sys.argv[1])
meas = opt("--meas")
frac = float(opt("--layer-frac", "0.2"))
f = float(key(run / "input.txt", "frequency_Hz"))
T_RF = 1.0 / f
W, A_el = float(key(run / "input.txt", "weight")), float(key(run / "input.txt", "electrode_area_m2"))
sp = W / A_el                                              # m^-2 per superparticle
accel = float(opt("--accel", key(run / "input.txt", "meta_accel") or "1"))

conv, meta = table(run / "conv.dat"), table(run / "meta_log.dat")
rec = table(run / "recomb_log.dat") if (run / "recomb_log.dat").exists() else {}
cyc = sorted(c for c in meta if c - 1 in meta and c in conv)
if opt("--cycles"):
    a, b = map(int, opt("--cycles").split("-"))
    cyc = [c for c in cyc if a <= c <= b]

print(f"# {run}  (T_RF = {T_RF:.4e} s, {sp:.3e} m^-2 per superparticle, meta_accel A = {accel:g} for part 1)")
print("# cycle   N_e      N_i    R/N_i    He*_rec/prod  He2*_loss_freq[s^-1]  He2*_loss/source")
for c in cyc:
    m, mp = meta[c], meta[c - 1]
    inv2, inv2p, k3 = m[2], mp[2], m[4]
    loss2 = k3 - (inv2 - inv2p)
    nu2 = loss2 / (0.5 * (inv2 + inv2p) * accel * T_RF)
    Ni = conv[c][2] * sp
    if c in rec:
        rN = f"{rec[c][7] / Ni:7.4f}"
        hs = f"{rec[c][6] / m[3]:12.4f}"
    else:
        rN, hs = "    n/a", "         n/a"
    flag = "  <- jump or wrong A?" if not 0.0 < loss2 / k3 < 3.0 else ""
    print(f"{c:6d} {int(conv[c][1]):8d} {int(conv[c][2]):8d} {rN} {hs} {nu2:20.3e} {loss2 / k3:17.4f}{flag}")

if not meas:
    print("# part 2 (loss shares, residence time, layers, E/N) needs --meas MEAS_DIR (a measurement-mode cycle)")
    sys.exit(0)

M = Path(meas)
info = (M / "info.txt").read_text()


def num(label):
    mm = re.search(re.escape(label) + r"\s*=\s*([-+0-9.eE]+)", info)
    if not mm:
        raise SystemExit(f"'{label}' not in {M}/info.txt")
    return float(mm.group(1))


L, NG = num("Gap distance"), int(num("# of grid divisions"))
p_gas, T_gas = num("Pressure (He)"), num("Temperature")
assert abs(num("Frequency") - f) < 1e-6 * f, "frequency differs between RUN_DIR and MEAS_DIR"
W_m, A_m = num("Superparticle weight"), float(key(M / "input.txt", "electrode_area_m2"))
assert float(key(M / "input.txt", "meta_accel") or "1") == 1.0
dx = L / (NG - 1)
n0 = p_gas / (kB * T_gas)
ld = lambda n: np.loadtxt(M / n)
ne, ni, mee, je, E, ion = (ld(n) for n in ("ne_xt.dat", "ni_xt.dat", "meanee_xt.dat", "je_xt.dat", "efield_xt.dat",
                                            "ioniz_xt.dat"))
assert ne.shape[0] == NG, (ne.shape, NG)
rc = ld("recomb_xt.dat") if (M / "recomb_xt.dat").exists() else None
x = np.arange(NG) * dx
w = np.full(NG, dx)
w[0] = w[-1] = dx / 2                                      # trapezoidal weights
with np.errstate(divide="ignore", invalid="ignore"):
    ue = np.where(ne > 0, -je / (e * ne), 0.0)
Te = np.maximum((2.0 / 3.0) * (mee - 0.5 * me * ue ** 2 / e), kB * T_gas / e)   # eV, floored at T_gas
ok = ne * A_m * dx / W_m >= NMIN
nem, nim = ne.mean(axis=1), ni.mean(axis=1)
with np.errstate(divide="ignore", invalid="ignore"):
    Tem = np.where(ok, ne * Te, 0).sum(axis=1) / np.where(ok, ne, 0).sum(axis=1)   # n_e-weighted cycle mean [eV]
cyc_m = int(round(num("# of simulation cycles in this run")))
print(f"\n# measurement run {M} ({cyc_m} cycle(s), N = {n0:.4e} m^-3, dx = {dx * 1e6:.4f} um)")

# dense layers
mask = nem >= frac * nem.max()
edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
layers = list(zip(edges[::2], edges[1::2]))                # [i0, i1)
lay = np.zeros(NG, bool)
print(f"# dense layers (cycle-mean n_e >= {frac:g} x max = {frac * nem.max():.3e} m^-3)")
print("#  range [um]          peak n_e [m^-3] at [um]   T_e [eV] (n_e-weighted)   |n_i-n_e|/n_i at peak")
for i0, i1 in layers:
    lay[i0:i1] = True
    s = slice(i0, i1)
    ip = i0 + int(np.argmax(nem[s]))
    okl = ok[s]
    Tl = (ne[s] * Te[s])[okl].sum() / ne[s][okl].sum() if okl.any() else float("nan")
    print(f"   {x[i0] * 1e6:7.1f} - {x[i1 - 1] * 1e6:7.1f}   {nem[ip]:.3e} at {x[ip] * 1e6:6.1f}"
          f"        {Tl:.4f}                    {abs(nim[ip] - nem[ip]) / nim[ip]:.3f}")

# inventories and losses per period
Ni = float((nim * w).sum())
loss_i = (num("Ion flux at powered electrode") + num("Ion flux at grounded electrode")) * T_RF
loss_2 = (num("He2+ flux at powered electrode") + num("He2+ flux at grounded electrode")) * T_RF
P_ion = float((ion.mean(axis=1) * w).sum()) * T_RF
print(f"# N_i = {Ni:.4e} m^-2; electrode ion loss {loss_i:.4e}, of which He2+ {loss_2:.4e} m^-2 per period; "
      f"ground-state ionization {P_ion:.4e} m^-2 per period")
if rc is not None:
    R = float((rc.mean(axis=1) * w).sum()) * T_RF
    mrec = table(M / "recomb_log.dat")
    Rlog = mrec[max(mrec)][7] / cyc_m
    R_lay = float((rc.mean(axis=1) * w)[lay].sum()) * T_RF
    print(f"# recombination R = {R:.4e} m^-2 per period (recomb_log.dat: {Rlog:.4e}); inside the layers {R_lay / R:.3f}")
    print(f"[prod: share of the He2+ loss by recombination]  R / (R + He2+ electrode loss) = {R / (R + loss_2):.3f}")
    for i0, i1 in layers:
        s = slice(i0, i1)
        ae = (rc[s] * w[s, None]).sum() / (ne[s] * ni[s] * w[s, None]).sum() * 1e6     # cm^3/s
        print(f"[prod: alpha in the dense layers]  {x[i0] * 1e6:.0f}-{x[i1 - 1] * 1e6:.0f} um: {ae:.3e} cm^3/s")
    mm_ = table(M / "meta_log.dat")
    cm = max(mm_)
    print(f"[prod: recombination share of the He* source]  {mrec[cm][6] / mm_[cm][3]:.4f} (cycle {cm})")
else:
    R = 0.0
    print("# recomb_xt.dat absent: recombination off in this run; R = 0 in the residence time")
tres = Ni / (loss_i + R)
print(f"[prod: ion residence time]  N_i / (electrode loss + R) = {tres:.2f} periods = {tres * T_RF * 1e6:.2f} us")
print("[prod: peak n_e / T_e in the dense layers]  see the layer table above")

# E/N
EN = np.abs(E) / n0 * 1e21                                 # Td
wt = (ion * w[:, None]).ravel()
o = np.argsort(EN.ravel())
cw = np.cumsum(wt[o]) / wt.sum()
q = [EN.ravel()[o][np.searchsorted(cw, p)] for p in (0.1, 0.5, 0.9)]
print(f"[prod: E/N distribution of the ionization events]  10/50/90 %: {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} Td")
print(f"[prod: sheath E/N]  peak over the period: powered {EN[0].max():.0f} Td, grounded {EN[-1].max():.0f} Td")
for i0, i1 in layers:
    ip = i0 + int(np.argmax(nem[i0:i1]))
    print(f"   bulk E/N at the layer peak {x[ip] * 1e6:.0f} um: time-RMS {np.sqrt((EN[ip] ** 2).mean()):.2f} Td")

# resolution
lD = np.sqrt(eps0 * Tem / np.maximum(nem, 1e-30) / e)
okx = ok.mean(axis=1) >= 0.5
r = np.where(okx, dx / lD, 0)
ix = int(np.argmax(r))
print(f"[prod: final value] max dx/lambda_D (cycle means) = {r[ix]:.3f} at {x[ix] * 1e6:.0f} um "
      f"(n_e {nem[ix]:.3e} m^-3, T_e {Tem[ix]:.4f} eV)")
