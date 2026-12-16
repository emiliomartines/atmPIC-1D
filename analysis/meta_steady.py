#!/usr/bin/env python3
"""Steady-state metastable profiles (He*, He2*) for a frozen discharge, optional gas flow (2026-11-02).

Purpose: (1) jump-start of the stage E spin-up (He2* relaxes on ~200 RF cycles at meta_accel = 1, [P1]
Section 2.6); (2) size of the effect of the gas flow, which the code's fluid omits ([P1]). The discharge is frozen at one cycle C of a run: He* source S(x) and the profile means come
from meta_profile.dat (run means over the last invocation, which must have been cycle C alone), the
electron-impact sinks from meta_log.dat (cycle C) with the shape of n_e(x) from picdata_cycleC.bin.

Usage:
    python3 analysis/meta_steady.py RUN_DIR CYCLE [--cycles K] [--omega W] [--u 0.42] [--plot PREFIX]
                                    [--write-state OUT.bin] [--march-check] [--code-check BINARY]
Averaged sources (2026-11-06, choice; independent review: one cycle's He* source is noisy at the 20-cell scale):
--cycles K freezes the discharge averaged over cycles CYCLE-K+1 .. CYCLE, each weighted equally: S(x) and the profile
means from meta_profile_cycleN.dat (per-cycle copies made by run_one.sh), the e-impact losses of meta_log.dat summed,
the n_e shape the mean of the end-of-cycle snapshots picdata_cycleN.bin; start state and carries from CYCLE. For K > 1
the steady state of each cycle alone is also solved, and the spread of the inventories is printed (noise of the target).
meta_accel A: the meta_log.dat budgets are integrated over the fluid time A T per cycle, while S in meta_profile is a
rate per real second (src/atmPIC1D.cpp meta update, dtf = A META_DT). Each cycle's A is read from its run_cycleN.log
("accel A"; input.txt if the log is missing) and the logged budgets are divided by it, so all areal quantities printed
below are per real RF period. Pooling pair counts are per real cycle already (particle side uses META_DT).
--omega W writes n_end + W (n_steady - n_end) instead of the steady state (default 1: full jump).
n_e smoothing: running mean over a fixed width of 13.75 um (11 nodes at 801 points, 23 at 1601).
With K = 1 and A = 1 the output is that of the version before 2026-11-06 (checked on cycle 101 of the power run).
Equations (same finite volumes as src/atmPIC1D.cpp meta_update_serial / meta_solve: nodes i = 0..N-1, volume dx,
half cells at the grids, diffusion D/dx between nodes, kinetic wall flux h n with h = meta_wall_flux_factor * vbar):
    He*  : 0 = S - nu1 n1 - (k3 N^2 + beta11 n1 + beta12/2 n2) n1 + transport
    He2* : 0 = k3 N^2 n1 - nu2 n2 - (beta22 n2 + beta12/2 n1 + destr) n2 + transport
Pooling convention of the code: He*+He* removes 2 He* per event (rate beta11/2 n1^2 events), He*+He2* removes one
of each (beta12/2 n1 n2 events). nu_s(x) = c_s n_e(x): c_s fitted so that the gap integral matches the logged
e-impact loss of cycle C (He*: superelastic + stepwise; He2*: superelastic only, so c_2 should be close to
meta_superelastic_He2_m3s if the end-of-cycle n_e shape represents the cycle mean).
Gas flow (code key meta_gas_velocity_m_s, 2026-11-02, [P1]): plug flow u along +x (u > 0: the
powered grid at x = 0 is the gas inlet; u < 0 reverses), face flux by exponential fitting as in meta_solve,
F = (D/dx) [B(-P) n_i - B(P) n_{i+1}], P = u dx/D, B(z) = z/(e^z - 1); metastable-free gas at the inflow grid; at the
outflow grid the convective flux |u| n leaves in addition to h n. The run's u (input.txt) is always solved; --u adds a
second value for comparison.
Units: SI (m, m^-3, m^-3 s^-1, m^-2 s^-1, m/s). Areal quantities per RF cycle [m^-2] as in meta_log.dat.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.linalg import solve_banded

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import picdata  # noqa: E402

K_B = 1.38064852e-23          # as src/atmPIC1D.cpp K_BOLTZMANN [J/K]
AMU = 1.66053906660e-27       # as src/atmPIC1D.cpp [kg]
HE_MASS = 4.002602 * AMU
MAGIC = b"EDUPICm1"
# code defaults (src/atmPIC1D.cpp, stage E v1) and their input keys
# D N corrected 2026-11-02 (Deloche 1976 p0 = pressure reduced to 273 K; review finding 1); runs made with binaries
# before the fix used LEGACY_DN when the keys were absent (option --legacy-dn)
LEGACY_DN = {"meta_DN_He_m1s1": 1.384e21, "meta_DN_He2_m1s1": 1.005e21}
DEFAULTS = {"meta_DN_He_m1s1": 1.485e21, "meta_DN_He2_m1s1": 1.078e21, "meta_k3_m6s": 1.7e-46,
            "meta_beta11_m3s": 1.8e-15, "meta_beta12_m3s": 2.5e-15, "meta_beta22_m3s": 1.3e-16,
            "meta_he2_destruction_s": 0.0, "meta_superelastic_He2_m3s": 3.8e-15, "meta_wall_flux_factor": 0.25,
            "meta_accel": 1.0, "meta_gas_velocity_m_s": 0.0}


# keys of the code that do not enter the steady-state solve (the e-impact sinks are fitted to meta_log.dat; pooling
# products, SEE and energies act on the particles only): accepted and ignored
IGNORED = {"meta_update_steps", "meta_triplet_fraction", "meta_singlet_fraction", "meta_chi11", "meta_chi12", "meta_chi22",
           "meta_superelastic_He_m3s", "meta_stepwise", "meta_stepwise_scale", "meta_see_gamma.He", "meta_see_gamma.He2",
           "meta_he2_energy_eV"}


def keys(run):
    d = {}
    for line in (run / "input.txt").read_text().splitlines():
        m = re.match(r"\s*([A-Za-z0-9_.+]+)\s*=\s*([^\s#]+)", line)
        if m:
            d[m.group(1)] = m.group(2)
    return d


def load_state(path):
    b = path.read_bytes()
    if b[:8] != MAGIC:
        sys.exit(f"{path}: wrong format")
    ng, cd = np.frombuffer(b[8:16], dtype="<i4")
    off = 16
    n = np.frombuffer(b[off:off + 16 * ng], dtype="<f8").reshape(2, ng).copy(); off += 16 * ng
    pool = np.frombuffer(b[off:off + 48 * ng], dtype="<f8").copy(); off += 48 * ng
    see = np.frombuffer(b[off:off + 16], dtype="<f8").copy(); off += 16
    inv0 = np.frombuffer(b[off:off + 16], dtype="<f8").copy(); off += 16
    if off != len(b):
        sys.exit(f"{path}: {len(b) - off} unexpected bytes")
    return dict(ng=int(ng), cycle=int(cd), n=n, pool=pool, see=see, inv0=inv0)


def save_state(path, st, n, vol):
    if path.exists():
        sys.exit(f"{path} exists; refusing to overwrite")
    inv = (vol * n).sum(axis=1)                       # = meta_inventory(s), so the first budget residual is clean
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(np.array([st["ng"], st["cycle"]], dtype="<i4").tobytes())
        f.write(np.ascontiguousarray(n, dtype="<f8").tobytes())
        f.write(st["pool"].astype("<f8").tobytes())
        f.write(st["see"].astype("<f8").tobytes())
        f.write(inv.astype("<f8").tobytes())


def meta_log_row(run, cycle):
    lines = (run / "meta_log.dat").read_text().splitlines()
    cols = lines[1].lstrip("# ").split()
    rows = [l.split() for l in lines[2:] if l.strip()]
    last = int(rows[-1][0])
    row = next((r for r in rows if int(r[0]) == cycle), None)
    if row is None:
        sys.exit(f"cycle {cycle} not in meta_log.dat")
    return {c: float(v) for c, v in zip(cols, row)}, last


def ne_profile(path, N, dx, w_area):
    """Electron density on the nodes [m^-3] from a restart file: CIC weights, half volumes at the ends."""
    x = picdata.read(path)["electrons"][0]
    c = np.zeros(N)
    p = np.floor(x / dx).astype(int)
    p = np.clip(p, 0, N - 2)
    r = x / dx - p
    np.add.at(c, p, 1 - r)
    np.add.at(c, p + 1, r)
    vol = np.full(N, dx); vol[0] = vol[-1] = 0.5 * dx
    ne = c * w_area / vol
    k = int(round(13.75e-6 / dx)); k += 1 - k % 2      # running mean over ~13.75 um (odd node count; 11 at 801 points)
    pad = np.pad(ne, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def fit_coeffs(D, dx, u):
    """g B(P), g B(-P) of the exponential-fitting face flux, g = D/dx, P = u dx/D (u = 0: g, g exactly)."""
    g = D / dx
    if u == 0.0:
        return g, g
    P = u * dx / D
    gp = g * P / np.expm1(P)
    return gp, gp + g * P


def outflow_node(N, u):
    return N - 1 if u > 0 else 0


class Model:
    def __init__(self, P, N, dx, u):
        self.P, self.N, self.dx, self.u = P, N, dx, u
        self.vol = np.full(N, dx); self.vol[0] = self.vol[-1] = 0.5 * dx
        self.T = [self.transport(P["D"][s], P["h"][s], u) for s in range(2)]

    def transport(self, D, h, u):
        """Linear transport operator [m/s * m^-3 -> m^-2 s^-1]: net inflow into node i (exponential fitting)."""
        N = self.N
        gp, gm = fit_coeffs(D, self.dx, u)            # g B(P), g B(-P)
        main = np.full(N, -gp - gm); main[0] = -gm; main[-1] = -gp
        main[0] -= h; main[-1] -= h
        main[outflow_node(N, u)] -= abs(u)
        lower = np.full(N - 1, gm)                    # from node i-1 into i
        upper = np.full(N - 1, gp)                    # from node i+1 into i
        return sp.diags([lower, main, upper], [-1, 0, 1], format="csr")

    def residual(self, n1, n2, S, nu1, nu2):
        P, V = self.P, self.vol
        r1 = V * (S - (nu1 + P["k3N2"] + P["b11"] * n1 + 0.5 * P["b12"] * n2) * n1) + self.T[0] @ n1
        r2 = V * (P["k3N2"] * n1 - (nu2 + P["destr"] + P["b22"] * n2 + 0.5 * P["b12"] * n1) * n2) + self.T[1] @ n2
        return np.concatenate([r1, r2])

    def jacobian(self, n1, n2, nu1, nu2):
        P, V = self.P, self.vol
        J11 = self.T[0] + sp.diags(-V * (nu1 + P["k3N2"] + 2 * P["b11"] * n1 + 0.5 * P["b12"] * n2))
        J12 = sp.diags(-V * 0.5 * P["b12"] * n1)
        J21 = sp.diags(V * (P["k3N2"] - 0.5 * P["b12"] * n2))
        J22 = self.T[1] + sp.diags(-V * (nu2 + P["destr"] + 2 * P["b22"] * n2 + 0.5 * P["b12"] * n1))
        return sp.bmat([[J11, J12], [J21, J22]], format="csc")

    def steady(self, n1, n2, S, nu1, nu2, tol=1e-12, itmax=100, floor_tol=1e-9):
        z = np.concatenate([n1, n2]).astype(float)
        N = self.N
        scale = np.abs(self.vol * S).sum()
        prev = np.inf
        for it in range(itmax):
            F = self.residual(z[:N], z[N:], S, nu1, nu2)
            res = np.abs(F).sum() / scale
            if res < tol:
                return z[:N], z[N:], it
            # round-off floor (2026-11-07): residual normalized by the He* source, which fell relative to the He2*
            # terms during the hold (cycles 105-107 stalled at ~1.1e-12 after quadratic convergence); accept a
            # residual below floor_tol that no longer decreases
            if res < floor_tol and res > 0.5 * prev:
                print(f"  (Newton: residual {res:.2e} at the round-off floor after {it} iterations, accepted)")
                return z[:N], z[N:], it
            prev = res
            dz = spl.spsolve(self.jacobian(z[:N], z[N:], nu1, nu2), -F)
            lam = 1.0
            while np.any(z + lam * dz < 0) and lam > 1e-4:   # damping keeps the densities non-negative
                lam *= 0.5
            z = np.maximum(z + lam * dz, 0.0)
        sys.exit("Newton did not converge")

    def budget(self, n1, n2, S, nu1, nu2, Tc, tau):
        """Areal terms per RF cycle [m^-2], same names as meta_log.dat."""
        P, V = self.P, self.vol
        h1, h2 = P["h"]
        b = dict(prod=(V * S).sum() * Tc, conv=(V * P["k3N2"] * n1).sum() * Tc,
                 pool_He=(V * (P["b11"] * n1 + 0.5 * P["b12"] * n2) * n1).sum() * Tc,
                 pool_He2=(V * (P["b22"] * n2 + 0.5 * P["b12"] * n1) * n2).sum() * Tc,
                 emcc_He=(V * nu1 * n1).sum() * Tc, emcc_He2=(V * nu2 * n2).sum() * Tc,
                 destr=(V * P["destr"] * n2).sum() * Tc)
        for s, (h, n) in enumerate(((h1, n1), (h2, n2))):
            nm = "He" if s == 0 else "He2"
            b[f"hole_{nm}_pow"] = tau[0] * h * n[0] * Tc
            b[f"hole_{nm}_gnd"] = tau[1] * h * n[-1] * Tc
            b[f"wire_{nm}_pow"] = (1 - tau[0]) * h * n[0] * Tc
            b[f"wire_{nm}_gnd"] = (1 - tau[1]) * h * n[-1] * Tc
            b[f"flow_{nm}_out"] = abs(self.u) * n[outflow_node(self.N, self.u)] * Tc
        return b


def ratios(b):
    w1 = sum(b[k] for k in b if k.startswith(("hole_He_", "wire_He_", "flow_He_")))
    w2 = sum(b[k] for k in b if k.startswith(("hole_He2_", "wire_He2_", "flow_He2_")))
    l1 = b["conv"] + b["pool_He"] + b["emcc_He"] + w1
    l2 = b["pool_He2"] + b["emcc_He2"] + b["destr"] + w2
    return l1 / b["prod"], l2 / b["conv"]


def march(model, n1, n2, S, nu1, nu2, dt, nsteps):
    """The code's implicit update (meta_solve, meta_fluid_step): explicit e-impact sink, pooling linearized with the
    old densities, He* first, He2* with the new He*; gas flow model.u by exponential fitting."""
    P, V, N, dx, u = model.P, model.vol, model.N, model.dx, model.u
    def solve(n, src, lin, D, h):
        gp, gm = fit_coeffs(D, dx, u)
        ab = np.zeros((3, N))
        ab[0, 1:] = -gp; ab[2, :-1] = -gm
        b = V / dt + V * lin + gp + gm; b[0] -= gp; b[-1] -= gm; b[0] += h; b[-1] += h
        b[outflow_node(N, u)] += abs(u)
        ab[1] = b
        out = solve_banded((1, 1), ab, V / dt * n + V * src)
        return np.maximum(out, 0.0)
    for _ in range(nsteps):
        lin1 = P["k3N2"] + P["b11"] * n1 + 0.5 * P["b12"] * n2
        n1new = solve(n1, S - nu1 * n1, lin1, P["D"][0], P["h"][0])
        lin2 = P["b22"] * n2 + 0.5 * P["b12"] * n1new + P["destr"]
        n2 = solve(n2, P["k3N2"] * n1new - nu2 * n2, lin2, P["D"][1], P["h"][1])
        n1 = n1new
    return n1, n2


def code_check(binary, model, n1, n2, S, nu1, nu2, dt, nsteps):
    """Test T3: march the code's meta_fluid_step (./atmPIC1D metamarch) with the frozen sources; returns n1, n2."""
    import subprocess
    import tempfile
    P = model.P
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = Path(tmp) / "march_in.txt", Path(tmp) / "march_out.txt"
        head = [model.N, model.dx, P["D"][0], P["D"][1], P["h"][0], P["h"][1], model.u, P["k3N2"], P["b11"], P["b12"],
                P["b22"], P["destr"], dt, nsteps]
        with open(fin, "w") as f:
            f.write(" ".join(repr(float(v)) if not isinstance(v, int) else str(v) for v in head) + "\n")
            for row in zip(S, nu1, nu2, n1, n2):
                f.write(" ".join(repr(float(v)) for v in row) + "\n")
        subprocess.run([str(binary), "metamarch", str(fin), str(fout)], check=True, stdout=subprocess.DEVNULL)
        out = np.loadtxt(fout)
    return out[:, 0], out[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("cycle", type=int)
    ap.add_argument("--cycles", type=int, default=1, help="average the frozen discharge over the last K cycles")
    ap.add_argument("--omega", type=float, default=1.0, help="relaxation of the written state (1 = full jump)")
    ap.add_argument("--u", type=float, default=None, help="additional gas velocity along +x [m/s] for comparison")
    ap.add_argument("--plot", help="output prefix for PNG plots")
    ap.add_argument("--write-state", type=Path, help="write a steady state as a metastables.bin (new file)")
    ap.add_argument("--state-u", type=float, default=None,
                    help="gas velocity [m/s] of the state written by --write-state (default: the run's u)")
    ap.add_argument("--march-check", action="store_true", help="check the steady state against the code's scheme")
    ap.add_argument("--legacy-dn", action="store_true",
                    help="D N defaults of the binaries before 2026-11-02 (1.384e21, 1.005e21), for runs made with them")
    ap.add_argument("--code-check", type=Path, metavar="BINARY",
                    help="test T3: fixed point of the code's fluid step (BINARY metamarch) vs Newton, run's u and --u")
    a = ap.parse_args()
    run, C = a.run, a.cycle
    k = keys(run)
    defaults = {**DEFAULTS, **(LEGACY_DN if a.legacy_dn else {})}
    val = lambda name: float(k.get(name, defaults.get(name, "nan")))
    for name in k:
        if name.startswith("meta_") and name not in DEFAULTS and name not in IGNORED:
            sys.exit(f"input key {name} is not handled by this tool")
    Ngas = float(k["pressure_Pa"]) / (K_B * float(k["T_gas_K"]))
    N, gap = int(k["n_grid"]), float(k["gap_m"])
    dx = gap / (N - 1)
    T_rf = 1.0 / float(k["frequency_Hz"])
    tau = (float(k.get("transparency_pow", 0)), float(k.get("transparency_gnd", 0)))
    m_atom = float(k.get("atom_mass_kg", HE_MASS))     # as the code (gas.mass)
    vbar = [np.sqrt(8 * K_B * float(k["T_gas_K"]) / (np.pi * (s + 1) * m_atom)) for s in range(2)]
    P = dict(D=[val("meta_DN_He_m1s1") / Ngas, val("meta_DN_He2_m1s1") / Ngas],
             h=[val("meta_wall_flux_factor") * v for v in vbar], k3N2=val("meta_k3_m6s") * Ngas ** 2,
             b11=val("meta_beta11_m3s"), b12=val("meta_beta12_m3s"), b22=val("meta_beta22_m3s"),
             destr=val("meta_he2_destruction_s"))

    K = a.cycles
    cyc = list(range(C - K + 1, C + 1))

    def accel_of(c):
        f = run / f"run_cycle{c}.log"
        if f.exists():
            m = re.search(r"metastables: update every .*?accel ([0-9.eE+-]+)", f.read_text(errors="replace"))
            if m:
                return float(m.group(1))
        return val("meta_accel")

    def cycle_data(c):
        """Frozen discharge of one cycle: S, profile means, logged budgets per real period, n_e shape."""
        log, last = meta_log_row(run, c)
        pf = run / f"meta_profile_cycle{c}.dat"
        if not pf.exists():
            if K > 1 or last != c:
                sys.exit(f"{pf} missing (meta_profile.dat holds only the last invocation, cycle {last})")
            pf = run / "meta_profile.dat"
        nupd = int(re.search(r"means over the (\d+) updates", pf.read_text().splitlines()[0]).group(1))
        if nupd != int(log["updates"]):
            sys.exit(f"{pf.name} averages {nupd} updates, cycle {c} had {int(log['updates'])}: not one cycle")
        prof = np.loadtxt(pf)
        A = accel_of(c)
        per_real = {kk: (v if kk.startswith(("inv_", "pairs", "see_", "n_", "updates", "cycle", "clamp")) else v / A)
                    for kk, v in log.items()}
        ne_c = ne_profile(run / f"picdata_cycle{c}.bin", N, dx, w_area)
        return dict(S=prof[:, 3], n1m=prof[:, 1], n2m=prof[:, 2], log=per_real, A=A, ne=ne_c)

    w_area = float(k["weight"]) / float(k["electrode_area_m2"])
    data = [cycle_data(c) for c in cyc]
    S = np.mean([d["S"] for d in data], axis=0)
    n1m = np.mean([d["n1m"] for d in data], axis=0)
    n2m = np.mean([d["n2m"] for d in data], axis=0)
    ne = np.mean([d["ne"] for d in data], axis=0)
    log = {kk: float(np.mean([d["log"][kk] for d in data])) for kk in data[-1]["log"]}
    log["updates"] = data[-1]["log"]["updates"]
    accs = ", ".join(f"{d['A']:g}" for d in data)
    print(f"frozen discharge: cycles {cyc[0]}-{cyc[-1]} (K = {K}), meta_accel per cycle {accs};"
          f" logged budgets divided by A (per real RF period)")
    st = load_state(run / f"metastables_cycle{C}.bin")
    if st["cycle"] != C or st["ng"] != N:
        sys.exit("metastables state does not match the cycle or the grid")
    n1e, n2e = st["n"]
    Tc = T_rf                                          # real time per cycle (logged budgets already divided by A)
    u_run = val("meta_gas_velocity_m_s")
    model = Model(P, N, dx, u_run)
    V = model.vol
    c1 = log["emcc_He"] / ((V * ne * n1m).sum() * Tc)
    c2 = log["emcc_He2"] / ((V * ne * n2m).sum() * Tc)
    nu1, nu2 = c1 * ne, c2 * ne

    print(f"run {run}, cycle {C}: N = {Ngas:.4e} m^-3, D = {P['D'][0]:.3e} / {P['D'][1]:.3e} m^2/s, "
          f"h = {P['h'][0]:.1f} / {P['h'][1]:.1f} m/s, k3 N^2 = {P['k3N2']:.3e} 1/s")
    print(f"e-impact coefficients fitted to meta_log: c1 = {c1:.3e}, c2 = {c2:.3e} m^3/s "
          f"(He2*: superelastic only, code k = {val('meta_superelastic_He2_m3s'):.2e}; ratio {c2 / val('meta_superelastic_He2_m3s'):.3f})")

    # check 1: the cycle-C budget recomputed from the profile means against meta_log.dat
    b0 = model.budget(n1m, n2m, S, nu1, nu2, Tc, tau)
    print("\ncheck 1: cycle budget from the profile means vs meta_log.dat [m^-2 per cycle]")
    for name in ("prod", "conv", "pool_He", "pool_He2", "hole_He_pow", "hole_He_gnd", "hole_He2_pow", "hole_He2_gnd"):
        ln = "conv_k3" if name == "conv" else name
        print(f"  {name:13s} {b0[name]:11.4e}  log {log[ln]:11.4e}  ratio {b0[name] / log[ln]:.4f}")
    r = ratios(b0)
    print(f"  loss/source from the means: He* {r[0]:.3f}, He2* {r[1]:.3f}")

    sols = {}
    us = sorted({u_run, 0.0} | ({a.u} if a.u is not None else set()) | ({a.state_u} if a.state_u is not None else set()))
    print(f"\ngas velocity of the run (meta_gas_velocity_m_s): {u_run:g} m/s")
    for u in us:
        m = Model(P, N, dx, u)
        n1s, n2s, it = m.steady(n1e, n2e, S, nu1, nu2)
        b = m.budget(n1s, n2s, S, nu1, nu2, Tc, tau)
        sols[u] = (n1s, n2s, b)
        r = ratios(b)
        print(f"\nsteady state, u = {u:g} m/s (Newton, {it} iterations): loss/source He* {r[0]:.6f}, He2* {r[1]:.6f}")
        inv1, inv2 = (V * n1s).sum(), (V * n2s).sum()
        print(f"  inventories {inv1:.4e} / {inv2:.4e} m^-2 (cycle {C} end: {(V * n1e).sum():.4e} / {(V * n2e).sum():.4e};"
              f" ratio {inv1 / (V * n1e).sum():.4f} / {inv2 / (V * n2e).sum():.4f})")
        print(f"  peaks He* {n1s.max():.3e}, He2* {n2s.max():.3e} m^-3; centre (x = L/2) {n1s[N // 2]:.3e} / {n2s[N // 2]:.3e}")
        og = "gnd" if u >= 0 else "pow"
        for s, nm in enumerate(("He", "He2")):
            hp, hg, fo = b[f"hole_{nm}_pow"] / Tc, b[f"hole_{nm}_gnd"] / Tc, b[f"flow_{nm}_out"] / Tc
            print(f"  {nm}*: hole flux pow {hp:.3e}, gnd {hg:.3e}, convective at the outflow grid ({og}) {fo:.3e}, "
                  f"leaving through the {og} holes (kinetic + convective) {b[f'hole_{nm}_{og}'] / Tc + fo:.3e} m^-2 s^-1")
        pairs = (V * (0.5 * P["b11"] * n1s ** 2 + 0.5 * P["b12"] * n1s * n2s + 0.5 * P["b22"] * n2s ** 2)).sum() * Tc
        print(f"  pooling pairs {pairs * float(k['electrode_area_m2']) / float(k['weight']):.0f} superparticles per cycle"
              f" (cycle {C} log: {log['pairs_He+'] + log['pairs_He2+']:.0f})")

    if K > 1:
        print(f"\nnoise check: steady state of each cycle alone (u = {u_run:g} m/s) [inventories m^-2]")
        inv = []
        for c, d in zip(cyc, data):
            a1 = d["log"]["emcc_He"] / ((V * d["ne"] * d["n1m"]).sum() * Tc)
            a2 = d["log"]["emcc_He2"] / ((V * d["ne"] * d["n2m"]).sum() * Tc)
            m1, m2, _ = model.steady(n1e, n2e, d["S"], a1 * d["ne"], a2 * d["ne"])
            inv.append(((V * m1).sum(), (V * m2).sum()))
            print(f"  cycle {c} (A = {d['A']:g}): {inv[-1][0]:.4e} / {inv[-1][1]:.4e}")
        inv = np.array(inv)
        n1s, n2s, _ = sols[u_run]
        print(f"  spread (std/mean) He* {inv[:, 0].std() / inv[:, 0].mean():.2%}, He2* {inv[:, 1].std() / inv[:, 1].mean():.2%};"
              f" averaged solution {(V * n1s).sum():.4e} / {(V * n2s).sum():.4e}"
              f" (range {inv[:, 0].min():.4e}-{inv[:, 0].max():.4e} / {inv[:, 1].min():.4e}-{inv[:, 1].max():.4e})")

    if a.march_check:
        n1s, n2s, _ = sols[u_run]
        dt0 = int(k["meta_update_steps"]) / (float(k["frequency_Hz"]) * int(k["steps_per_cycle"]))
        nupd_c = int(log["updates"])
        n1a, n2a = march(model, n1e, n2e, S, nu1, nu2, dt0, nupd_c)
        print(f"\ncheck 2: one cycle of the code's scheme (dt = {dt0:.3e} s, {nupd_c} updates, frozen sources) from the "
              f"cycle-{C} state: inventory change He* {(V * n1a).sum() / (V * n1e).sum() - 1:+.4%}, "
              f"He2* {(V * n2a).sum() / (V * n2e).sum() - 1:+.4%} per cycle")
        n1b, n2b = march(model, n1e, n2e, S, nu1, nu2, 1e3 * dt0, 4000)
        print(f"check 3: code's scheme marched to its fixed point (dt = {1e3 * dt0:.1e} s, 4000 steps) vs Newton (u = {u_run:g}): "
              f"max rel. difference He* {np.abs(n1b - n1s).max() / n1s.max():.2e}, He2* {np.abs(n2b - n2s).max() / n2s.max():.2e}")

    if a.code_check:
        dt0 = int(k["meta_update_steps"]) / (float(k["frequency_Hz"]) * int(k["steps_per_cycle"]))
        print("\ntest T3: fixed point of the code's fluid step (metamarch, dt = 1e3 x update interval, 4000 steps, from the"
              " Newton solution x 0.5) vs Newton")
        for u in us:
            n1s, n2s, _ = sols[u]
            mu = Model(P, N, dx, u)
            c1_, c2_ = code_check(a.code_check, mu, 0.5 * n1s, 0.5 * n2s, S, nu1, nu2, 1e3 * dt0, 4000)
            p1_, p2_ = march(mu, 0.5 * n1s, 0.5 * n2s, S, nu1, nu2, 1e3 * dt0, 4000)
            print(f"  u = {u:g} m/s: code vs Newton, max rel. difference He* {np.abs(c1_ - n1s).max() / n1s.max():.2e},"
                  f" He2* {np.abs(c2_ - n2s).max() / n2s.max():.2e}; code vs Python march (same steps) "
                  f"{np.abs(c1_ - p1_).max() / n1s.max():.2e} / {np.abs(c2_ - p2_).max() / n2s.max():.2e}")

    if a.write_state:
        uw = u_run if a.state_u is None else a.state_u
        n1s, n2s, _ = sols[uw]
        if a.omega != 1.0:
            n1s = np.maximum(n1e + a.omega * (n1s - n1e), 0.0)
            n2s = np.maximum(n2e + a.omega * (n2s - n2e), 0.0)
            print(f"\nomega = {a.omega:g}: written state n_end + omega (n_steady - n_end), inventories "
                  f"{(V * n1s).sum():.4e} / {(V * n2s).sum():.4e} m^-2")
        save_state(a.write_state, st, np.vstack([n1s, n2s]), V)
        print(f"\nwrote {a.write_state} (u = {uw:g} m/s steady state; D N = {val('meta_DN_He_m1s1'):.4g} / "
              f"{val('meta_DN_He2_m1s1'):.4g}; carries of cycle {C} kept; inv0 = new inventories)")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = np.arange(N) * dx * 1e3
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for s, (nm, ne_, col) in enumerate((("He*", n1e, "#2a78d6"), ("He2*", n2e, "#eb6834"))):
            q = ax[s]
            q.plot(x, ne_, color=col, lw=1.5, alpha=0.45, label=f"end of cycle {C}")
            for j, u in enumerate(us):
                sty = dict(color=col, lw=2) if u == u_run else dict(color="#0b0b0b", lw=1.5, ls=("--", ":", "-.")[j % 3])
                q.plot(x, sols[u][s], label=f"steady state, u = {u:g} m/s" + (" (run)" if u == u_run else ""), **sty)
            q.set_xlabel("x [mm] (powered grid and gas inlet at 0)")
            q.set_ylabel(f"n({nm}) [m$^{{-3}}$]")
            q.set_title(f"({'ab'[s]}) {nm}, frozen discharge of cycle {C}", loc="left", fontsize=10)
            q.grid(True, color="#e0e0e0", lw=0.6)
            q.legend(frameon=False, fontsize=8)
        fig.savefig(f"{a.plot}_profiles.png", dpi=120)
        print(f"wrote {a.plot}_profiles.png")


if __name__ == "__main__":
    main()
