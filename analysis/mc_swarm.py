#!/usr/bin/env python3
"""Independent Monte Carlo electron swarm in a uniform DC field (reference for the PIC swarm test).

Purpose: a second reference for the PIC swarm grid ([P1])
that has neither the PIC time-step error nor the two-term approximation of BOLSIG+. Where
PIC (dt -> 0) and BOLSIG+ disagree, this code tells a two-term error of BOLSIG+ from an
error of the PIC electron kinetics. It shares no code with eduPIC: the cross sections are
read from the LXCat file and interpolated here, and the collision step is written anew.

Method: exact null-collision free flights (Skullerud H R 1968, J. Phys. D 1, 1567,
doi:10.1088/0022-3727/1/11/423). Free times are drawn
from a constant trial frequency nu' >= max nu(eps); a trial event is a real collision with
probability nu(eps)/nu'. Between events the electron moves on an exact parabola in the
uniform field. No time step, no limit on the number of collisions per unit time.
All electrons are advanced together from one snapshot time to the next: a flight that
would cross the snapshot time is cut there (exact, because the exponential distribution
is memoryless), so ensemble operations (population control, EEPF) happen at fixed times.

Snapshot interval (adaptive since 2026-10-24): population control acts only at snapshots, so
the growth between two of them must stay small, nu_iz * ds <~ 0.1 (with a fixed interval the
population exploded at 300 Td, [P1]). After each
interval nu_iz is measured from that interval (ionizations / int N_e dt) and the next interval
is ds = min(snap_trials / nu', snap_iz / nu_iz, 2 ds_previous); the run starts at ds = 1/nu'
(the swarm heats within a few trial times at high E/N), and intervals shorter than half the
current ds (the cut at a block end) do not update it. Relaxation and blocks have exact
physical lengths (the last interval is cut at the end). The EEPF snapshots are weighted by
the interval that precedes them. All estimators are time integrals, so variable intervals
cost no accuracy. --snap-iz 0: fixed interval snap_trials / nu' (the behaviour before
2026-10-24; results identical to it).

Physics (the model of the PIC code and of the BOLSIG+ reference, [P1]):
  - gas atoms at rest (0 K), density N; field E = (E/N) N along +x, electrons drift to -x;
  - or, with --target-T T (2026-10-24, as electron_targets = thermal in the PIC): at every
    trial event a target atom velocity V is drawn from the Maxwellian at T; the frequencies
    use the relative velocity g = v - V (energy 1/2 m g^2), so the sampled rate is the exact
    <sigma(g) g> (Skullerud's method with moving targets); w = F1 v + F2 V, and the formulas
    below hold with g = v - V; the gas density N stays the 1 atm, 300 K value;
  - isotropic scattering in the centre-of-mass frame, for all processes. Target at rest:
    w = F1 v (CM velocity), g = v (relative velocity), F1 = m/(m+M), F2 = M/(m+M);
    after the collision v' = w + F2 g' with g' isotropic;
  - elastic: |g'| = |g|; excitation: (1/2) m |g'|^2 = (1/2) m |g|^2 - threshold;
  - ionization, equal sharing (`equal_isotropic`): the residual (1/2) m |g|^2 - threshold
    is split exactly equally; both electrons get w + F2 g_i' with independent isotropic g_i'
    (as in eduPIC; the extra w of the second electron is an O(m/M) effect, same in the PIC);
  - temporal growth: ionization adds electrons; when N_e > 2 N_target at a snapshot,
    electrons are deleted at random down to N_target (unbiased: every quantity is per
    electron and the swarm is homogeneous).
  - cross sections: linear interpolation in energy of the LXCat table; below the first
    point the first value, beyond the last point the last value (Turner 2013 rule, as in
    the PIC code and in the BOLSIG+ reference, "Extrapolate: 0").

Estimators (per measurement block; all exact time integrals, no time-step bias):
  mean energy    int eps dt / int N_e dt      (eps(t) is quadratic in t on a parabola)
  W              -int v_x dt / int N_e dt     (flux drift velocity, magnitude)
  k counted      real collisions of process j / (N int N_e dt)
  k expected     sum over trial events of nu_j(eps)/nu' / (N int N_e dt)
                 (trial events are a Poisson process of rate nu', independent of the state,
                 so this is an unbiased estimate of int nu_j dt)
  power balance  (P_field - P_coll - nu_iz <eps>) / P_field, which must vanish in a steady
                 state with temporal growth (P_coll: energy before minus energy after,
                 summed over the collision products)
Standard errors from the scatter of independent workers (see Usage).

Relaxation check (2026-10-24): for every quantity, block 1 minus the mean of the other blocks
of the same worker, averaged over the workers, with z from the scatter of the workers
(independent). A residual transient shows as a large |z|; |z| > RELAX_Z_WARN is flagged in
mc_results.txt and on stderr. (The 2026-10-22 runs at 3-5 Td show the power-balance
residual of block 1 at z = -2.2 / -2.6; [P1].)

Test model (`--const NU_EL NU_IZ`): constant collision frequencies, elastic and a
zero-threshold ionization. Exact steady state (derivation: [P1];
analytic_const below), with target temperature T (0 for cold targets):
  W = e E / (m F2 (nu_el + 2 nu_iz)),
  <eps> = (e E W + F1 F2 k T (3 nu_el + 4.5 nu_iz)) / (2 F1 F2 nu_el + (2 - 2 F1^2 - F2^2) nu_iz)

Usage:
  python3 analysis/mc_swarm.py OUTDIR --EN 20 --relax 2e-9 --measure 5e-8 [--n-e 10000]
                               [--workers 16] [--blocks 10] [--seed 1] [--xs FILE] [--snap-trials 200]
                               [--snap-iz 0.1] [--target-T 300]
  python3 analysis/mc_swarm.py OUTDIR --EN 3 --const 1e12 0 ...
--relax and --measure are physical times [s] per worker. Each worker is an independent
swarm (own relaxation, random stream from SeedSequence([seed, worker])) in its own process;
the quoted SE is the scatter of the worker means. Throughput ~3e6 trial events per second
per worker (numpy). OUTDIR must not exist yet. Output: mc_results.txt, mc_blocks.dat,
mc_eepf.dat.

Units: SI (m, s, kg, m/s, m^3/s), energies in eV, E/N in Td (1 Td = 1e-21 V m^2). Physical
constants are those of src/atmPIC1D.cpp, so that m/M is the same as in the PIC and BOLSIG+.
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XS_DEFAULT = ROOT / "data" / "turner_benchmark_he_electron_table.dat"

E_CHARGE = 1.60217662e-19          # [C], as src/atmPIC1D.cpp
E_MASS = 9.10938356e-31            # [kg]
AMU = 1.66053906660e-27            # [kg]
HE_MASS = 4.002602 * AMU           # [kg]
K_BOLTZMANN = 1.38064852e-23       # [J/K]
TD = 1e-21                         # [V m^2]
N_GAS = 101325.0 / (K_BOLTZMANN * 300.0)   # [m^-3], 1 atm, 300 K, as the PIC decks
E_CAP_EV = 3000.0                  # nu' is a bound up to this energy; beyond it the run stops
DE_EEPF = 0.05                     # [eV], as the PIC swarm_eepf.dat
RELAX_Z_WARN = 3.0                 # relaxation check: |z| of block 1 vs the others above which a warning is given


def fatal(msg):
    print(f"mc_swarm: {msg}", file=sys.stderr)
    sys.exit(2)


# ----------------------------------------------------------------------------
# Processes
# ----------------------------------------------------------------------------

class TableProcess:
    """One LXCat process: kind ('elastic', 'excitation', 'ionization'), threshold [eV], table."""

    def __init__(self, kind, threshold, label, e, s):
        self.kind, self.threshold, self.label = kind, threshold, label
        self.e, self.s = np.asarray(e), np.asarray(s)

    def nu(self, eps_ev, speed):
        """Collision frequency [1/s] at energy eps [eV] and speed [m/s]."""
        return N_GAS * np.interp(eps_ev, self.e, self.s) * speed


class ConstProcess:
    def __init__(self, kind, nu0, label):
        self.kind, self.threshold, self.label, self.nu0 = kind, 0.0, label, nu0

    def nu(self, eps_ev, speed):
        return np.full(np.shape(eps_ev), self.nu0)


def read_lxcat(path):
    """ELASTIC / EXCITATION / IONIZATION blocks of an LXCat file. Returns (processes, m/M of the file)."""
    lines = Path(path).read_text().splitlines()
    procs, mass_ratio, i = [], None, 0
    while i < len(lines):
        key = lines[i].strip()
        if key in ("EFFECTIVE", "ATTACHMENT"):
            fatal(f"{path}: {key} block not supported")
        if key in ("ELASTIC", "EXCITATION", "IONIZATION"):
            par = float(lines[i + 2].split()[0])
            j = i + 3
            while not lines[j].startswith("-----"):
                j += 1
            k, rows = j + 1, []
            while not lines[k].startswith("-----"):
                rows.append([float(x) for x in lines[k].split()])
                k += 1
            t = np.array(rows)
            if np.any(np.diff(t[:, 0]) <= 0):
                fatal(f"{path}: energies of block at line {i + 1} not increasing")
            kind = key.lower()
            if kind == "elastic":
                mass_ratio, thr = par, 0.0
            else:
                thr = par
            procs.append(TableProcess(kind, thr, f"{kind} {thr:g} eV" if thr else kind, t[:, 0], t[:, 1]))
            i = k
        i += 1
    return procs, mass_ratio


def trial_frequency(procs):
    """max over 0 <= eps <= E_CAP_EV of sum_j nu_j(eps), on a grid that contains every table node
    plus 2000 points between nodes (sigma linear between nodes, so sigma*sqrt(eps) peaks inside
    an interval at most slightly above the grid); 0.1 % margin."""
    nodes = np.unique(np.concatenate([p.e for p in procs if hasattr(p, "e")] + [[0.0, E_CAP_EV]]))
    nodes = nodes[nodes <= E_CAP_EV]
    grid = np.unique(np.concatenate([np.linspace(a, b, 2001) for a, b in zip(nodes[:-1], nodes[1:])]))
    speed = np.sqrt(2 * grid * E_CHARGE / E_MASS)
    return 1.001 * float(np.max(sum(p.nu(grid, speed) for p in procs)))


# ----------------------------------------------------------------------------
# Swarm
# ----------------------------------------------------------------------------

class Swarm:
    def __init__(self, procs, nu_p, en_td, n_target, atom_mass, rng, init_te_ev=1.0, target_t=0.0):
        self.procs, self.nu_p, self.rng, self.n_target = procs, nu_p, rng, n_target
        self.E = en_td * TD * N_GAS                         # [V/m]
        self.a = -E_CHARGE * self.E / E_MASS                # acceleration along x [m/s^2]
        self.F1 = E_MASS / (E_MASS + atom_mass)
        self.F2 = atom_mass / (E_MASS + atom_mass)
        self.vt = np.sqrt(K_BOLTZMANN * target_t / atom_mass)  # target velocity spread per component [m/s]; 0 = cold
        sd = np.sqrt(init_te_ev * E_CHARGE / E_MASS)        # Maxwellian start, as init_Te_K in the PIC decks
        self.v = rng.normal(0.0, sd, (n_target, 3))
        self.thr_j = np.array([p.threshold * E_CHARGE for p in procs])
        self.iz_j = np.array([p.kind == "ionization" for p in procs])
        self.n_iz = 0                                       # ionizations since the start (snapshot control)
        self.reset_acc()

    def reset_acc(self):
        nj = len(self.procs)
        self.acc = dict(Te=0.0, Sx=0.0, Se=0.0, loss=0.0, count=np.zeros(nj), expct=np.zeros(nj), trials=0)

    def unit(self, n):
        c = 1.0 - 2.0 * self.rng.random(n)
        s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
        phi = 2.0 * np.pi * self.rng.random(n)
        return np.column_stack([c, s * np.cos(phi), s * np.sin(phi)])

    def advance(self, dt_snap):
        """Advance every electron by dt_snap [s] with exact free flights; accumulate the integrals."""
        acc, a, rng = self.acc, self.a, self.rng
        r = np.full(len(self.v), dt_snap)          # remaining time of each electron
        act = np.arange(len(self.v))
        while act.size:
            tau = rng.exponential(1.0 / self.nu_p, act.size)
            rem = r[act]
            coll = tau < rem
            f = np.where(coll, tau, rem)
            v = self.v[act]
            vx = v[:, 0]
            v2 = np.einsum("ij,ij->i", v, v)
            acc["Te"] += f.sum()
            acc["Sx"] += np.sum(vx * f + 0.5 * a * f * f)
            acc["Se"] += 0.5 * E_MASS * np.sum(v2 * f + vx * a * f * f + a * a * f ** 3 / 3.0)
            v[:, 0] = vx + a * f
            self.v[act] = v
            r[act] = np.where(coll, rem - f, 0.0)
            act = act[coll]
            if act.size:
                new = self.collide(act)
                if new is not None:
                    nv, parents = new
                    first = len(self.v)
                    self.v = np.concatenate([self.v, nv])
                    r = np.concatenate([r, r[parents]])
                    act = np.concatenate([act, np.arange(first, first + len(nv))])

    def collide(self, idx):
        """Trial events of electrons idx: null or real; returns (velocities, parent indices) of new electrons."""
        acc, rng = self.acc, self.rng
        v = self.v[idx]
        if self.vt > 0:                                               # thermal targets: relative velocity
            V = rng.normal(0.0, self.vt, v.shape)
            gv = v - V
        else:
            V, gv = None, v
        v2 = np.einsum("ij,ij->i", gv, gv)                            # |g|^2 (= |v|^2 for cold targets)
        speed = np.sqrt(v2)
        eps_ev = 0.5 * E_MASS * v2 / E_CHARGE
        if np.any(eps_ev > E_CAP_EV):
            fatal(f"electron energy {eps_ev.max():.1f} eV above E_CAP_EV = {E_CAP_EV} eV (nu' not a bound)")
        acc["trials"] += idx.size
        nus = np.array([p.nu(eps_ev, speed) for p in self.procs])      # (n_proc, n)
        cum = np.cumsum(nus, axis=0)
        if np.any(cum[-1] > self.nu_p):
            fatal("nu(eps) > nu' (trial frequency not a bound)")
        acc["expct"] += nus.sum(axis=1) / self.nu_p
        u = rng.random(idx.size) * self.nu_p
        real = u < cum[-1]
        if not real.any():
            return None
        j = np.argmax(u[real][None, :] < cum[:, real], axis=0)        # selected process
        ir, vr, v2r = idx[real], v[real], v2[real]                    # v2r = |g|^2
        acc["count"] += np.bincount(j, minlength=len(self.procs))
        w = self.F1 * vr if V is None else self.F1 * vr + self.F2 * V[real]   # CM velocity
        g2 = v2r - 2.0 * self.thr_j[j] / E_MASS                       # |g'|^2 after the energy loss
        if np.any(g2 < 0):
            fatal("inelastic collision below threshold")
        iz = self.iz_j[j]
        g2 = np.where(iz, 0.5 * g2, g2)                               # equal sharing
        vn = w + self.F2 * np.sqrt(g2)[:, None] * self.unit(len(ir))
        self.v[ir] = vn
        e_before = 0.5 * E_MASS * np.einsum("ij,ij->i", vr, vr).sum()  # electron energies (lab)
        e_after = 0.5 * E_MASS * np.einsum("ij,ij->i", vn, vn).sum()
        out = None
        if iz.any():
            nv = w[iz] + self.F2 * np.sqrt(g2[iz])[:, None] * self.unit(int(iz.sum()))
            e_after += 0.5 * E_MASS * np.einsum("ij,ij->i", nv, nv).sum()
            out = (nv, ir[iz])
            self.n_iz += int(iz.sum())
        acc["loss"] += e_before - e_after
        return out

    def control(self):
        n = len(self.v)
        if n > 3 * self.n_target:
            fatal(f"population {n} > 3 x target between snapshots: shorten the snapshot interval")
        if n > 2 * self.n_target:
            self.v = self.v[self.rng.choice(n, self.n_target, replace=False)]


# ----------------------------------------------------------------------------
# Statistics and output
# ----------------------------------------------------------------------------

def lag1(x):
    x = np.asarray(x) - np.mean(x)
    d = np.dot(x, x)
    return float(np.dot(x[:-1], x[1:]) / d) if d > 0 else 0.0


def block_stats(x):
    """mean, SE corrected for AR(1) (r clipped to [0, 0.9], as swarm_compare.py), nominal SE, r."""
    x = np.asarray(x, dtype=float)
    se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    r = min(max(lag1(x), 0.0), 0.9)
    return float(np.mean(x)), se * np.sqrt((1 + r) / (1 - r)), se, r


def block_values(acc, sw):
    """Quantities of one block from its accumulators (names and units as in mc_results.txt)."""
    Te = acc["Te"]
    eps = acc["Se"] / Te / E_CHARGE
    W = -acc["Sx"] / Te
    q = {"mean_energy_eV": eps, "W_m_s": W}
    for k, p in enumerate(sw.procs):
        q[f"k_count.C{k + 1}"] = acc["count"][k] / (N_GAS * Te)
        q[f"k_expected.C{k + 1}"] = acc["expct"][k] / (N_GAS * Te)
    p_field = E_CHARGE * sw.E * W                                     # [W] per electron
    p_coll = acc["loss"] / Te
    nu_iz = sum(acc["count"][k] for k, p in enumerate(sw.procs) if p.kind == "ionization") / Te
    q["power_field_per_N"] = p_field / E_CHARGE / N_GAS               # [eV m^3/s], as BOLSIG+
    q["power_balance_residual"] = (p_field - p_coll - nu_iz * eps * E_CHARGE) / p_field
    return q


def analytic_const(E, nu_el, nu_iz, target_t=0.0):
    """Exact steady state of the constant-frequency test model at field E [V/m], targets at target_t [K]
    (module docstring)."""
    F1, F2 = E_MASS / (E_MASS + HE_MASS), HE_MASS / (E_MASS + HE_MASS)
    W = E_CHARGE * E / (E_MASS * F2 * (nu_el + 2 * nu_iz))
    kt = K_BOLTZMANN * target_t
    eps = ((E_CHARGE * E * W + F1 * F2 * kt * (3 * nu_el + 4.5 * nu_iz))
           / (2 * F1 * F2 * nu_el + (2 - 2 * F1 ** 2 - F2 ** 2) * nu_iz) / E_CHARGE)
    return dict(mean_energy_eV=eps, W_m_s=W)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_processes(args):
    """(processes, trial frequency nu' [1/s], description) for the run."""
    if args.const:
        procs = [ConstProcess("elastic", args.const[0], "elastic (const)")]
        if args.const[1] > 0:
            procs.append(ConstProcess("ionization", args.const[1], "ionization 0 eV (const)"))
        nu_p = 1.25 * sum(p.nu0 for p in procs)                       # 20 % null events, to exercise them
        return procs, nu_p, (f"constant-frequency test model, nu_el = {args.const[0]:g} 1/s, "
                             f"nu_iz = {args.const[1]:g} 1/s")
    procs, mr = read_lxcat(args.xs)
    return procs, trial_frequency(procs), f"{args.xs} (sha256 {sha256(args.xs)[:16]}), file m/M = {mr:g} (not used)"


class Snapshots:
    """Snapshot interval control (module docstring): fixed (snap_iz = 0) or adaptive to nu_iz."""

    def __init__(self, nu_p, snap_trials, snap_iz):
        self.ds_max, self.snap_iz = snap_trials / nu_p, snap_iz
        self.ds = self.ds_max if snap_iz == 0 else min(self.ds_max, 1.0 / nu_p)
        self.n, self.ds_min_used, self.x_max = 0, np.inf, 0.0     # x = nu_iz * ds of an interval

    def run(self, sw, t_len, after=None):
        """Advance sw by the physical time t_len [s] in snapshot intervals; after(sw, ds) at each snapshot.
        Returns the time advanced (fixed mode: ceil(t_len/ds) full intervals, as before 2026-10-24)."""
        if self.snap_iz == 0:
            n = int(np.ceil(t_len / self.ds))
            for _ in range(n):
                self.step(sw, self.ds, after)
            return n * self.ds
        t = 0.0
        while t_len - t > 1e-9 * self.ds:
            ds = min(self.ds, t_len - t)
            nu_iz = self.step(sw, ds, after)
            t += ds
            if ds >= 0.5 * self.ds:
                cap = self.snap_iz / nu_iz if nu_iz > 0 else np.inf
                self.ds = min(self.ds_max, 2.0 * self.ds, cap)
        return t

    def step(self, sw, ds, after):
        """One snapshot interval; returns nu_iz [1/s] measured over it."""
        te0, iz0 = sw.acc["Te"], sw.n_iz
        sw.advance(ds)
        te = sw.acc["Te"] - te0                                # int N_e dt over the interval [s]
        nu_iz = (sw.n_iz - iz0) / te if te > 0 else 0.0
        self.n += 1
        self.ds_min_used = min(self.ds_min_used, ds)
        self.x_max = max(self.x_max, nu_iz * ds)
        if after:
            after(sw, ds)
        sw.control()
        return nu_iz


def run_worker(args, k):
    """One independent swarm (own relaxation, own random stream); returns its block values and EEPF histogram."""
    procs, nu_p, _ = make_processes(args)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, k]))
    sw = Swarm(procs, nu_p, args.EN, args.n_e, HE_MASS, rng, target_t=args.target_T)
    snap = Snapshots(nu_p, args.snap_trials, args.snap_iz)
    t0 = time.time()
    t_relax = snap.run(sw, args.relax)
    nbins = int(np.ceil(E_CAP_EV / DE_EEPF))
    blocks, hist, trials, t_meas = [], np.zeros(nbins), 0, 0.0

    def sample(sw, ds):
        eps = 0.5 * E_MASS * np.einsum("ij,ij->i", sw.v, sw.v) / E_CHARGE
        hist[:] += ds * np.bincount(np.minimum((eps / DE_EEPF).astype(int), nbins - 1), minlength=nbins)

    for b in range(args.blocks):
        sw.reset_acc()
        t_meas += snap.run(sw, args.measure / args.blocks, sample)
        trials += sw.acc["trials"]
        blocks.append(block_values(sw.acc, sw))
        if k == 0:
            print(f"worker 0, block {b + 1}/{args.blocks}: <eps> = {blocks[-1]['mean_energy_eV']:.5f} eV, "
                  f"W = {blocks[-1]['W_m_s']:.5e} m/s, N_e = {len(sw.v)}, snapshot {snap.ds:.3e} s, "
                  f"{time.time() - t0:.0f} s", flush=True)
    return dict(blocks=blocks, hist=hist, trials=trials, t_relax=t_relax, t_meas=t_meas, E=sw.E,
                n_snap=snap.n, ds_min=snap.ds_min_used, ds_end=snap.ds, x_max=snap.x_max)


def relax_check(res, names):
    """Per quantity: (block 1 - mean of the other blocks, averaged over workers, its z), module docstring."""
    out = {}
    for n in names:
        per = np.array([[q[n] for q in r["blocks"]] for r in res])          # (workers, blocks)
        d = per[:, 0] - per[:, 1:].mean(axis=1)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        out[n] = (float(d.mean()), float(d.mean() / se) if se > 0 else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--EN", type=float, required=True, help="E/N [Td]")
    ap.add_argument("--n-e", type=int, default=10000, help="target number of electrons per worker")
    ap.add_argument("--relax", type=float, required=True, help="relaxation time [s]")
    ap.add_argument("--measure", type=float, required=True, help="measurement time [s]")
    ap.add_argument("--blocks", type=int, default=10, help="blocks per worker")
    ap.add_argument("--workers", type=int, default=1, help="independent swarms, one process each")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--xs", type=Path, default=XS_DEFAULT, help="LXCat cross-section file")
    ap.add_argument("--snap-trials", type=float, default=200.0,
                    help="largest snapshot interval, in mean trial times 1/nu'")
    ap.add_argument("--snap-iz", type=float, default=0.1,
                    help="adaptive snapshot interval: nu_iz * ds <= this; 0 = fixed interval snap-trials/nu'")
    ap.add_argument("--target-T", dest="target_T", type=float, default=0.0,
                    help="target atom temperature [K] for thermal targets (0 = atoms at rest)")
    ap.add_argument("--const", type=float, nargs=2, metavar=("NU_EL", "NU_IZ"),
                    help="test model: constant elastic and zero-threshold ionization frequencies [1/s]")
    args = ap.parse_args()
    if args.target_T < 0:
        fatal("--target-T must be >= 0")
    if args.snap_iz < 0 or args.snap_trials <= 0:
        fatal("--snap-iz must be >= 0 and --snap-trials > 0")
    if args.out.exists():
        fatal(f"{args.out} exists; choose a new output directory")
    procs, nu_p, xs_info = make_processes(args)

    t0 = time.time()
    if args.workers == 1:
        res = [run_worker(args, 0)]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = pool.starmap(run_worker, [(args, k) for k in range(args.workers)])
    run_time = time.time() - t0

    args.out.mkdir(parents=True)
    names = list(res[0]["blocks"][0])
    with open(args.out / "mc_blocks.dat", "w") as fh:
        fh.write("# worker block " + " ".join(names) + "\n")
        for k, r in enumerate(res):
            for b, q in enumerate(r["blocks"]):
                fh.write(f"{k} {b + 1} " + " ".join(f"{q[n]:.10e}" for n in names) + "\n")
    hist = sum(r["hist"] for r in res)                                # weighted by snapshot interval [s]
    centres = (np.arange(len(hist)) + 0.5) * DE_EEPF
    f = hist / (hist.sum() * DE_EEPF * np.sqrt(centres))             # int f sqrt(eps) d eps = 1 [eV^-3/2]
    last = int(np.max(np.nonzero(hist))) + 1
    np.savetxt(args.out / "mc_eepf.dat", np.column_stack([centres, f])[:last],
               header="energy_eV  eepf_eV^-3/2 (snapshots during the measurement, int f sqrt(eps) d eps = 1)")

    # Statistics. Primary: the workers are independent, so SE = std(worker means)/sqrt(K).
    # Check: the worker-averaged block series with the AR(1)-corrected SE (a large lag-1 r
    # there means drift, i.e. relaxation too short).
    r0 = res[0]
    stats = {}
    for n in names:
        per = np.array([[q[n] for q in r["blocks"]] for r in res])          # (workers, blocks)
        wm = per.mean(axis=1)
        se_w = float(np.std(wm, ddof=1) / np.sqrt(len(wm))) if len(wm) > 1 else float("nan")
        m, se_b, _, rb = block_stats(per.mean(axis=0))
        stats[n] = (float(per.mean()), se_w, se_b, rb)
    L = ["# Monte Carlo swarm (analysis/mc_swarm.py), exact null-collision free flights",
         f"# script sha256 {sha256(__file__)[:16]}",
         f"# cross sections: {xs_info}"]
    for k, p in enumerate(procs):
        L.append(f"# C{k + 1} = {p.label}, {p.kind}, threshold {p.threshold:g} eV")
    L += [f"E_N_Td = {args.EN:g}", f"N_gas_m3 = {N_GAS:.6e}", f"m_over_M = {E_MASS / HE_MASS:.7e}",
          f"nu_trial_s = {nu_p:.9e}", f"workers = {args.workers}", f"n_e_target_per_worker = {args.n_e}",
          f"electron_targets = {'thermal' if args.target_T > 0 else 'cold'}", f"target_T_K = {args.target_T:g}",
          f"seed = {args.seed}", f"relax_s = {r0['t_relax']:.6e}", f"measure_s = {r0['t_meas']:.6e}",
          f"snapshot_mode = {'adaptive, nu_iz*ds <= %g' % args.snap_iz if args.snap_iz else 'fixed'}",
          f"snapshot_max_s = {args.snap_trials / nu_p:.6e}",
          f"snapshot_min_s = {min(r['ds_min'] for r in res):.6e}",
          f"snapshot_end_s = {np.median([r['ds_end'] for r in res]):.6e}",
          f"snapshots_per_worker = {int(np.median([r['n_snap'] for r in res]))}",
          f"nu_iz_ds_max = {max(r['x_max'] for r in res):.4f}", f"blocks_per_worker = {args.blocks}",
          f"trials = {sum(r['trials'] for r in res)}", f"run_time_s = {run_time:.0f}",
          "# quantity  mean  SE(workers)  SE(blocks, AR(1))  r(lag-1 of blocks)"]
    for n in names:
        m, se_w, se_b, rb = stats[n]
        L.append(f"{n} {m:.9e} {se_w:.4e} {se_b:.4e} {rb:+.3f}")
    if args.workers > 1:
        rc = relax_check(res, names)
        bad = [n for n, (d, z) in rc.items() if abs(z) > RELAX_Z_WARN]
        L.append(f"# relaxation check: block 1 - mean(blocks 2..{args.blocks}) per worker, mean over workers, "
                 f"z from the worker scatter; |z| > {RELAX_Z_WARN:g} flagged")
        for n, (d, z) in rc.items():
            if np.isfinite(z):
                L.append(f"# relax {n:24s} {d:+.4e}  z = {z:+.2f}{'  <-- transient?' if n in bad else ''}")
        if bad:
            print(f"mc_swarm: WARNING relaxation check |z| > {RELAX_Z_WARN:g} for {', '.join(bad)}: "
                  "relaxation probably too short", file=sys.stderr)
    if args.const:
        L.append("# analytic steady state of the test model; rel = MC/analytic - 1, z with SE(workers)")
        exact = analytic_const(r0["E"], *args.const, args.target_T)
        exact.update({f"k_{est}.C{k + 1}": p.nu0 / N_GAS for k, p in enumerate(procs)
                      for est in ("count", "expected")})
        for n, v in exact.items():
            m, se_w = stats[n][0], stats[n][1]
            L.append(f"# analytic {n} = {v:.9e}   rel = {m / v - 1:+.3e}   z = {(m - v) / se_w:+.2f}")
    (args.out / "mc_results.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
