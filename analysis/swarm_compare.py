#!/usr/bin/env python3
"""Compare PIC swarm runs (eduPIC `mode = swarm`) with the exact Monte Carlo and BOLSIG+ references.

Implements step 3 of the swarm run plan in [P1] ("PIC swarm mode"):
PIC vs the references with error bars, and the convergence in the time step (collision
probability P per step) for each collision scheme. The acceptance reference is the exact
Monte Carlo swarm (analysis/mc_swarm.py); BOLSIG+ (two-term) is INFO only (2026-10-23, [P1]).

Usage:
    python3 analysis/swarm_compare.py RUN [RUN ...] --mc MC_RUN [MC_RUN ...] [--bolsig DIR]
                                      [--out DIR] [--no-plots] [--no-pool]

RUN: swarm run directories (swarm_results.txt, swarm_blocks.dat, swarm_eepf.dat).
--mc: Monte Carlo runs (mc_results.txt), one per E/N; matched to the PIC groups by E/N.
A group without an MC run at its E/N gets the verdict "no MC" (not a PASS).
--bolsig: BOLSIG+ reference run (default runs/2026-10-19_bolsig_he_1atm; ref_EN.dat and
ref_runs.dat, written by analysis/bolsig_run.py; for runs with electron_targets = thermal the
300 K series tg300_EN.dat of the same run, and the 0 K EEDF in the EEPF plot, as a guide).

Thermal targets (2026-10-24): a run with electron_targets = thermal is labelled
"<scheme>+thermal" (its own fit group) and is compared only with an MC run with thermal
targets at the same temperature (mc_results.txt: electron_targets, target_T_K). --out: where the report and plots go
(default: the run directory if there is one run; required for several). Output is
never committed.

What is compared (PIC quantity -> MC quantity; -> BOLSIG+ quantity):
  mean_energy_eV               -> mean_energy_eV;     Mean energy (eV)
  W_disp_m_s, W_cent_m_s       -> W_m_s (both);       W = (mobility*N) (E/N), the flux drift velocity
  k_count.Cj, k_expected.Cj    -> k_count.Ck, k_expected.Ck (both MC estimators are exact);
                                  rate coefficient of the same process (processes matched by
                                  type and threshold, not by index)
  power_field_per_N            -> power_field_per_N;  Power /N (eV m^3/s)
  power_balance_residual       -> 0 (energy conservation of the PIC run itself)
Ionization rates below 8 Td are not compared with BOLSIG+ (EEDF truncated near threshold,
[P1]). MC values that are zero (no events) are
treated as missing.

BOLSIG+ at the PIC E/N: exact if the E/N is one of the reference points (relative
difference < 1e-4); otherwise a cubic spline in (ln E/N, ln q) through the 41 points.
The interpolation error is estimated as |spline(all points) - spline(every 2nd point)|/15
(cubic spline error ~ h^4, so halving the spacing divides it by 16) and added in
quadrature to the PIC error. The EEDF is never interpolated in this way: at a non-grid
E/N the plot shows the two bracketing BOLSIG+ EEDFs and their log-linear interpolation
in ln E/N, which is only a guide.

Errors: the PIC files give block standard errors (SE). Correlated blocks make that SE too
small (pilot: lag-1 r = 0.52 for the mean energy). Here every SE is multiplied by
sqrt((1 + r)/(1 - r)), r = lag-1 autocorrelation of the block values clipped to [0, 0.9]
(AR(1) correction; with 10 blocks r itself is uncertain by ~0.3, so this is conservative
rather than exact). Both SEs and r are printed.

Pooled SE in the dt fits (2026-10-24; [P1]): the runs of one (E/N, scheme) group have the same electrons and the same measured
physical time, so the true scatter of their block values is the same up to the small
change of the steady state with dt. A 10-block SE is itself uncertain by ~24 %, and an
underestimated one gives a run too much weight in the fit. So, per group and quantity, the
block variance s^2 = sum (x - run mean)^2 / sum (n_blocks - 1) and the lag-1 r (from the
same pooled sums) are taken over all runs, and every run gets SE = s/sqrt(n_blocks) x the
AR(1) factor of the pooled r (clipped as above). Preconditions: equal number of blocks,
of electrons and of measured physical time (dt x measure_steps, relative 1e-6); otherwise
the group keeps per-run SEs and the report says why. Safeguard: each run's block variance
is F-tested against the pooled variance of the others; if one is larger at one-sided
p < POOL_P, that quantity keeps per-run SEs (flagged "own"). The smallest p for a run being
less noisy than the others is printed as INFO (that is the case pooling corrects). The
per-run tables keep their own SEs. --no-pool restores per-run SEs everywhere.

Convergence in the time step: runs with the same E/N and scheme and at least two
different dt are fitted with q(dt) = q0 + a dt (weighted least squares; with pooled SEs and
equal block counts all weights are equal). q0 is the dt -> 0 extrapolation; chi^2/dof (3+
points) tests whether the dependence is linear.

Acceptance criterion (agreed 2026-10-22, revised 2026-10-22 and 2026-10-23; [P1],
"Acceptance criterion for the grid"), applied to every (E/N, scheme) group with 3+ time steps:
  PASS/FAIL  |z| <= 2 or |rel| <= 0.1 % (systematic floor) for the dt -> 0 extrapolation q0
             vs the MC (z with se(q0) of the fit, pooled SEs, and the SE of the MC):
             mean energy, W_disp, W_cent and the elastic rate (counted, expected) at all
             E/N; excitation and ionization from 10 Td. The floor covers effects that the
             statistical error does not: curvature of the dt dependence (counted rates go
             as (1 - exp(-x))/x, which biases the linear q0 by -0.05 %) and the 1 meV table
             bins of the PIC (the MC interpolates the cross sections directly)
  INFO       excitation at 5 Td; field power and power-balance residual; every comparison
             with BOLSIG+ (two-term: off by up to 9 % in ionization, [P1],
             "Monte Carlo swarm reference"). The two-term allowance of 2026-10-22 is dropped.
  no MC      no MC run at the group's E/N (counted separately; not a PASS)
  n/a        excitation below 5 Td, ionization below 8 Td, or no MC events
  scheme cross-check: where both schemes have a group at the same E/N, q0 must agree
             within 2 sigma or within the same floor relative to the mean q0 (PASS/FAIL);
             the slopes differ by construction (null loses nu_max dt / 2 of the collisions,
             per_particle nu(eps) dt / 2), so z(a) is printed as INFO only
  Delta-t error quoted (no verdict): a dt/q0 at nu_max*dt = 0.05 (production) and 0.1
             (fallback), nu_max = nu_max_s from swarm_results.txt.
Groups with only 2 time steps get the verdict columns too, but chi^2 is then undefined.
Exit code 1 if any FAIL, 2 if a run cannot be read.

Units: SI (m/s, m^3/s), energies in eV, E/N in Td (1 Td = 1e-21 V m^2), powers per
electron divided by N in eV m^3/s, as in BOLSIG+ and swarm_results.txt.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.stats import f as f_dist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bolsig_run import parse_en_table  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BOLSIG_DEFAULT = ROOT / "runs" / "2026-10-19_bolsig_he_1atm"
TD = 1e-21                 # [V m^2]
IZ_MIN_TD = 8.0            # ionization not compared below this E/N
EXC_MIN_TD = 5.0           # excitation not compared below this E/N (INFO below EXC_TEST_TD)
EXC_TEST_TD = 10.0         # excitation and ionization PASS/FAIL from this E/N
Z_MAX = 2.0                # acceptance: |z| <= 2 ...
REL_FLOOR = 1e-3           # ... or |rel| <= 0.1 % (systematic floor)
X_QUOTE = (0.05, 0.1)      # nu_max*dt at which the dt error is quoted (production, fallback)
NOISY_PP = 5.0             # [percentage points] in the vs-E/N plots, points with a larger SE do not set the y range
GRID_TOL = 1e-4            # relative E/N tolerance for "on the BOLSIG+ grid"
POOL_P = 0.01              # a run noisier than the others at one-sided p < POOL_P keeps its own SE

# Colors as in edupic_ref_compare.py / turner_compare.py (categorical slots 1-2): one per
# collision scheme; BOLSIG+ in ink
# slots 3-5 (2026-10-24) in the reference palette's fixed order; not re-run through the validator here
# (node not installed on the development workstation)
C_SCHEME = {"null": "#2a78d6", "per_particle": "#eb6834", "per_particle_screened": "#1baf7a",
            "null+thermal": "#eda100", "per_particle_screened+thermal": "#e87ba4"}
C_REF = "#0b0b0b"


def die(msg):
    print(f"cannot evaluate: {msg}", file=sys.stderr)
    sys.exit(2)


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

def read_run(run):
    """swarm_results.txt (header, processes, means and SEs), swarm_blocks.dat, swarm_eepf.dat."""
    f = run / "swarm_results.txt"
    if not f.exists():
        die(f"{f} not found (run not finished?)")
    hdr, procs, q = {}, {}, {}
    for line in f.read_text().splitlines():
        m = re.match(r"# (C\d+) = (.*), (elastic|excitation|ionization), threshold ([\d.eE+-]+) eV", line)
        if m:
            procs[m.group(1)] = dict(label=m.group(2), type=m.group(3), threshold=float(m.group(4)))
        elif line.startswith("#"):
            continue
        elif "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            hdr[k] = v
        elif line.strip():
            p = line.split()
            q[p[0]] = (float(p[1]), float(p[2]))
    for k in ("E_N_Td", "dt_s", "P_max", "collision_scheme", "blocks"):
        if k not in hdr:
            die(f"{f}: header key {k} missing")
    blk = run / "swarm_blocks.dat"
    names = blk.read_text().splitlines()[0].lstrip("#").split()[1:]
    vals = np.loadtxt(blk, ndmin=2)[:, 1:]
    if vals.shape[0] != int(hdr["blocks"]) or len(names) != vals.shape[1]:
        die(f"{blk}: expected {hdr['blocks']} blocks x {len(names)} columns, got {vals.shape}")
    blocks = dict(zip(names, vals.T))
    eepf = np.loadtxt(run / "swarm_eepf.dat", ndmin=2)
    targets = hdr.get("electron_targets", "cold")
    scheme = hdr["collision_scheme"] + ("+thermal" if targets == "thermal" else "")
    return dict(run=run, name=run.resolve().name, hdr=hdr, procs=procs, q=q, blocks=blocks,
                eepf=eepf, EN=float(hdr["E_N_Td"]), dt=float(hdr["dt_s"]),
                P=float(hdr["P_max"]), scheme=scheme, targets=targets,
                T=float(hdr.get("T_gas_K", "0")) if targets == "thermal" else 0.0)


def read_mc(d):
    """mc_results.txt of analysis/mc_swarm.py: header, processes, (mean, SE over workers)."""
    f = d / "mc_results.txt"
    if not f.exists():
        die(f"{f} not found")
    hdr, procs, q = {}, {}, {}
    for line in f.read_text().splitlines():
        if line.startswith("# C"):
            c, rest = line[2:].split(" = ", 1)
            label, kind, thr = rest.rsplit(", ", 2)
            procs[c] = dict(type=kind, threshold=float(thr.split()[1]))
        elif line.startswith("#") or not line.strip():
            continue
        elif " = " in line:
            k, v = line.split(" = ", 1)
            hdr[k.strip()] = v.strip()
        else:
            p = line.split()
            q[p[0]] = (float(p[1]), float(p[2]))
    return dict(name=d.resolve().name, EN=float(hdr["E_N_Td"]), procs=procs, q=q, hdr=hdr,
                targets=hdr.get("electron_targets", "cold"), T=float(hdr.get("target_T_K", "0")))


def mc_key_map(pic_procs, mc_procs):
    """PIC quantity key -> MC quantity key (processes matched by type and threshold)."""
    m = {"mean_energy_eV": "mean_energy_eV", "W_disp_m_s": "W_m_s", "W_cent_m_s": "W_m_s",
         "power_field_per_N_eV_m3_s": "power_field_per_N"}
    for c, p in pic_procs.items():
        hits = [cm for cm, pm in mc_procs.items()
                if pm["type"] == p["type"] and abs(pm["threshold"] - p["threshold"]) < 1e-3]
        if len(hits) != 1:
            die(f"process {c} ({p}) not matched in the MC run")
        for est in ("count", "expected"):
            m[f"k_{est}.{c}_m3_s"] = f"k_{est}.{hits[0]}"
    return m


def lag1(x):
    x = np.asarray(x) - np.mean(x)
    d = np.dot(x, x)
    return float(np.dot(x[:-1], x[1:]) / d) if d > 0 else 0.0


def ar1_factor(r):
    rc = min(max(r, 0.0), 0.9)
    return np.sqrt((1 + rc) / (1 - rc))


def corrected_se(se, blocks):
    r = lag1(blocks)
    return se * ar1_factor(r), r


def pool_check(g):
    """None if the runs of a group can share a pooled block variance, else the reason."""
    for k, what in (("blocks", "number of blocks"), ("n_e_target", "number of electrons")):
        if len({r["hdr"].get(k) for r in g}) > 1:
            return f"different {what}"
    t = [r["dt"] * float(r["hdr"].get("measure_steps", "nan")) for r in g]
    if not np.all(np.isfinite(t)) or max(t) - min(t) > 1e-6 * max(t):
        return "different measured physical time"
    return None


def pooled_se(g, key):
    """Pooled SE of the run means for one quantity (module doc), or None if a run is noisier than
    the others at p < POOL_P. Returns (SE, pooled r, min p_low, min p_high)."""
    devs = [np.asarray(r["blocks"][key]) - np.mean(r["blocks"][key]) for r in g]
    ss = np.array([np.dot(d, d) for d in devs])
    dof = np.array([len(d) - 1 for d in devs])
    if ss.sum() == 0:
        return 0.0, float("nan"), float("nan"), float("nan")
    r_pool = sum(np.dot(d[:-1], d[1:]) for d in devs) / ss.sum()
    p_lo, p_hi = [], []
    for i in range(len(g)):
        so, do = ss.sum() - ss[i], dof.sum() - dof[i]
        if so > 0:
            F = (ss[i] / dof[i]) / (so / do)
            p_lo.append(f_dist.cdf(F, dof[i], do))
            p_hi.append(f_dist.sf(F, dof[i], do))
    p_lo = min(p_lo, default=float("nan"))
    p_hi = min(p_hi, default=float("nan"))
    if p_hi < POOL_P:
        return None, r_pool, p_lo, p_hi
    s2 = ss.sum() / dof.sum()
    return np.sqrt(s2 / len(devs[0])) * ar1_factor(r_pool), r_pool, p_lo, p_hi


def read_bolsig(d):
    """E/N tables (title -> array[n, 2]) and the EEDF of each run (list of (E/N, array[n, 2]))."""
    tables = {t: a for t, a in parse_en_table(d / "ref_EN.dat")}
    eedf, en, rows, state = [], None, [], None
    for line in (d / "ref_runs.dat").read_text(errors="replace").splitlines():
        if line.startswith("Electric field / N (Td)"):
            if en is not None and rows:
                eedf.append((en, np.array(rows)))
            en, rows, state = float(line.split()[-1]), [], None
        elif line.startswith("Energy (eV) EEDF"):
            state = "eedf"
        elif state == "eedf":
            p = line.split()
            try:
                rows.append([float(p[0]), float(p[1])])
            except (ValueError, IndexError):
                state = None
    if en is not None and rows:
        eedf.append((en, np.array(rows)))
    return tables, eedf


def bolsig_process_title(tables, proc):
    """Rate-coefficient table of the BOLSIG+ process matching a PIC process (type, threshold)."""
    hits = []
    for t in tables:
        m = re.match(r"(C\d+) \S+ (Elastic|Excitation|Ionization)\s*([\d.]*)\s*(eV)?: Rate coefficient", t)
        if not m or m.group(2).lower() != proc["type"]:
            continue
        thr = float(m.group(3)) if m.group(3) else 0.0
        if abs(thr - proc["threshold"]) < 0.01:
            hits.append(t)
    if len(hits) != 1:
        die(f"BOLSIG+ process for {proc['label']} ({proc['type']}, {proc['threshold']} eV): {len(hits)} matches")
    return hits[0]


def bolsig_at(table, en):
    """Value at E/N and its interpolation-error estimate (0 on the grid; see module doc)."""
    x, y = table[:, 0], table[:, 1]
    j = np.argmin(np.abs(x / en - 1))
    if abs(x[j] / en - 1) < GRID_TOL:
        return float(y[j]), 0.0
    if not (x[0] < en < x[-1]):
        die(f"E/N = {en} Td outside the BOLSIG+ range {x[0]}-{x[-1]} Td")
    # spline only through the positive part (ionization is 0 at low E/N)
    ok = y > 0
    lx, ly = np.log(x[ok]), np.log(y[ok])
    if np.log(en) < lx[0] + 2 * (lx[1] - lx[0]):
        return float("nan"), float("nan")
    full = float(np.exp(CubicSpline(lx, ly)(np.log(en))))
    half = float(np.exp(CubicSpline(lx[::2], ly[::2])(np.log(en))))
    return full, abs(full - half) / 15


def bolsig_eedf_at(eedf, en):
    """(curves to plot, label of the interpolated one or None). Exact run if on the grid."""
    ens = np.array([e for e, _ in eedf])
    j = np.argmin(np.abs(ens / en - 1))
    if abs(ens[j] / en - 1) < GRID_TOL:
        return [(f"BOLSIG+ {ens[j]:.4g} Td", eedf[j][1], "-")], None
    i = np.searchsorted(ens, en)
    (e0, a0), (e1, a1) = eedf[i - 1], eedf[i]
    eg = a0[:, 0]
    f1 = np.interp(eg, a1[:, 0], a1[:, 1], right=0.0)
    w = (np.log(en) - np.log(e0)) / (np.log(e1) - np.log(e0))
    with np.errstate(divide="ignore"):
        lf = (1 - w) * np.log(a0[:, 1]) + w * np.log(f1)
    fi = np.where((a0[:, 1] > 0) & (f1 > 0), np.exp(lf), np.nan)
    return [(f"BOLSIG+ {e0:.4g} Td", a0, ":"), (f"BOLSIG+ {e1:.4g} Td", a1, ":"),
            (f"BOLSIG+ interpolated to {en:g} Td (guide only)", np.column_stack([eg, fi]), "-")], True


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

def quantities(run, tables):
    """List of (key, label, PIC value, PIC SE corrected, SE nominal, r, BOLSIG+ value, interp err)."""
    en = run["EN"]
    mu_n = bolsig_at(tables["Mobility *N (1/m/V/s)"], en)
    refs = {
        "mean_energy_eV": ("mean energy [eV]", bolsig_at(tables["Mean energy (eV)"], en)),
        "W_disp_m_s": ("W_disp [m/s]", (mu_n[0] * en * TD, mu_n[1] * en * TD)),
        "W_cent_m_s": ("W_cent [m/s]", (mu_n[0] * en * TD, mu_n[1] * en * TD)),
        "power_field_per_N_eV_m3_s": ("field power/N [eV m^3/s]", bolsig_at(tables["Power /N (eV m3/s)"], en)),
    }
    for c, p in run["procs"].items():
        ref = bolsig_at(tables[bolsig_process_title(tables, p)], en)
        if p["type"] == "ionization" and en < IZ_MIN_TD:
            ref = (float("nan"), float("nan"))
        if p["type"] == "excitation" and en < EXC_MIN_TD:
            ref = (float("nan"), float("nan"))
        short = {"elastic": "elastic", "ionization": "ionization"}.get(p["type"], f"exc {p['threshold']:g} eV")
        refs[f"k_count.{c}_m3_s"] = (f"k {short}, counted [m^3/s]", ref)
        refs[f"k_expected.{c}_m3_s"] = (f"k {short}, expected [m^3/s]", ref)
    out = []
    for key, (label, (b, berr)) in refs.items():
        if key not in run["q"]:
            die(f"{run['name']}: {key} missing in swarm_results.txt")
        v, se = run["q"][key]
        sec, r = corrected_se(se, run["blocks"][key])
        out.append(dict(key=key, label=label, v=v, se=sec, se_nom=se, r=r, ref=b, ref_err=berr))
    v, se = run["q"]["power_balance_residual"]
    sec, r = corrected_se(se, run["blocks"]["power_balance_residual"])
    out.append(dict(key="power_balance_residual", label="power balance residual [-]", v=v, se=sec,
                    se_nom=se, r=r, ref=0.0, ref_err=0.0))
    return out


def rel_z(q):
    if not np.isfinite(q["ref"]):
        return float("nan"), float("nan")
    s = np.hypot(q["se"], q["ref_err"])
    rel = (q["v"] - q["ref"]) / q["ref"] if q["ref"] != 0 else float("nan")
    return rel, ((q["v"] - q["ref"]) / s if s > 0 else float("nan"))


def fit_dt(dts, vals, ses):
    """Weighted fit q = q0 + a dt; returns q0, se(q0), a, se(a), chi2, dof."""
    dts, vals, ses = map(np.asarray, (dts, vals, ses))
    w = 1 / ses**2
    A = np.column_stack([np.ones_like(dts), dts])
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    q0, a = cov @ (A.T @ (w * vals))
    chi2 = float(np.sum(w * (vals - q0 - a * dts) ** 2))
    return float(q0), float(np.sqrt(cov[0, 0])), float(a), float(np.sqrt(cov[1, 1])), chi2, len(dts) - 2


def convergence(runs, comp, pool=True):
    """Per (E/N, scheme) group with >= 2 distinct dt: fit of every quantity (pooled SEs, module doc)."""
    groups = {}
    for r in runs:
        groups.setdefault((r["EN"], r["scheme"]), []).append(r)
    res = {}
    for key, g in sorted(groups.items()):
        g = sorted(g, key=lambda r: r["dt"])
        if len({r["dt"] for r in g}) < 2:
            continue
        why = pool_check(g) if pool else "--no-pool"
        fits = []
        for i, q in enumerate(comp[g[0]["name"]]):
            qs = [comp[r["name"]][i] for r in g]
            ses, mode, r_pool, p_lo, p_hi = [x["se"] for x in qs], "own", float("nan"), float("nan"), float("nan")
            if why is None:
                sp, r_pool, p_lo, p_hi = pooled_se(g, q["key"])
                if sp is not None:
                    ses, mode = [sp] * len(g), "pooled"
            q0, se0, a, sea, chi2, dof = fit_dt([r["dt"] for r in g], [x["v"] for x in qs], ses)
            fits.append(dict(key=q["key"], label=q["label"], q0=q0, se=se0, a=a, se_a=sea, chi2=chi2,
                             dof=dof, ref=q["ref"], ref_err=q["ref_err"], se_mode=mode, r_pool=r_pool,
                             p_lo=p_lo, p_hi=p_hi, se_by_run={r["name"]: s for r, s in zip(g, ses)}))
        nu = float(g[0]["hdr"].get("nu_max_s", "nan"))
        res[key] = dict(runs=g, fits=fits, nu_max=nu, pool_why=why)
    return res


def mc_hits(mcs, run):
    """MC runs matching a PIC run: same E/N and the same electron targets (and temperature)."""
    hits = [m for m in mcs if abs(m["EN"] / run["EN"] - 1) < GRID_TOL and m["targets"] == run["targets"]]
    for m in hits:
        if run["targets"] == "thermal" and abs(m["T"] / run["T"] - 1) > 1e-6:
            die(f"{m['name']}: target_T_K = {m['T']:g} K, but {run['name']} has T_gas_K = {run['T']:g} K")
    return hits


def attach_mc(conv, mcs):
    """Add the MC value (mc, mc_err; nan if missing or zero) to every fit; c['mc'] = MC run name."""
    for (en, scheme), c in conv.items():
        hits = mc_hits(mcs, c["runs"][0])
        if len(hits) > 1:
            die(f"{len(hits)} MC runs at {en:g} Td")
        mc = hits[0] if hits else None
        kmap = mc_key_map(c["runs"][0]["procs"], mc["procs"]) if mc else {}
        c["mc"] = mc["name"] if mc else None
        for f in c["fits"]:
            v, e = mc["q"].get(kmap.get(f["key"]), (np.nan, np.nan)) if mc else (np.nan, np.nan)
            if v == 0:
                v, e = np.nan, np.nan
            if f["key"] == "power_balance_residual" and mc:
                v, e = 0.0, 0.0      # the PIC run's own energy balance (INFO)
            f["mc"], f["mc_err"] = v, e


def mc_refs(runs, mcs):
    """(E/N, targets, PIC key) -> (MC value, SE) for the plots; zero values left out."""
    out = {}
    for en, tg in {(r["EN"], r["targets"]) for r in runs}:
        r = next(r for r in runs if r["EN"] == en and r["targets"] == tg)
        hits = mc_hits(mcs, r)
        if not hits:
            continue
        for k, mk in mc_key_map(r["procs"], hits[0]["procs"]).items():
            v, e = hits[0]["q"][mk]
            if v != 0:
                out[(en, tg, k)] = (v, e)
    return out


def plot_ref(q, run, mcref):
    """Reference for a plotted PIC quantity: the MC if available, else BOLSIG+ (value, SE, name)."""
    key = (run["EN"], run["targets"], q["key"])
    if key in mcref:
        return (*mcref[key], "MC")
    return q["ref"], q["ref_err"], "BOLSIG+"


# ----------------------------------------------------------------------------
# Acceptance criterion ([P1])
# ----------------------------------------------------------------------------

def category(f, en):
    """'test', 'info' or 'n/a' for a quantity (fit dict with key and label) at a given E/N."""
    if f["key"].startswith("power"):
        return "info"
    if f["key"].startswith("k_") and not f["label"].startswith("k elastic"):   # inelastic processes
        if en < EXC_MIN_TD:
            return "n/a"
        return "test" if en >= EXC_TEST_TD else "info"
    return "test"


def verdicts(conv):
    """Per group and quantity: dict(en, scheme, fit, rel, z (vs MC), rel_b, z_b (vs BOLSIG+), verdict)."""
    rows = []
    for (en, scheme), c in conv.items():
        for f in c["fits"]:
            rel, z = rel_z(dict(v=f["q0"], se=f["se"], ref=f["mc"], ref_err=f["mc_err"]))
            rel_b, z_b = rel_z(dict(v=f["q0"], se=f["se"], ref=f["ref"], ref_err=f["ref_err"]))
            cat = category(f, en)
            if cat == "n/a":
                v = "n/a"
            elif c["mc"] is None:
                v = "no MC"
            elif not np.isfinite(z):
                v = "n/a"
            elif cat == "info":
                v = "INFO"
            elif abs(z) <= Z_MAX or abs(rel) <= REL_FLOOR:
                v = "PASS"
            else:
                v = "FAIL"
            rows.append(dict(en=en, scheme=scheme, fit=f, rel=rel, z=z, rel_b=rel_b, z_b=z_b, verdict=v,
                             nu=c["nu_max"]))
    return rows


def scheme_check(conv):
    """null vs per_particle at the same E/N: verdict on q0 (z or floor); z of the slope a is INFO."""
    rows = []
    for (en, scheme), c in conv.items():
        if scheme != "null" or (en, "per_particle") not in conv:
            continue
        other = {f["key"]: f for f in conv[(en, "per_particle")]["fits"]}
        for f in c["fits"]:
            g = other[f["key"]]
            if category(f, en) != "test" or not (np.isfinite(f["mc"]) or np.isfinite(f["ref"])):
                continue
            z0 = (f["q0"] - g["q0"]) / np.hypot(f["se"], g["se"])
            za = (f["a"] - g["a"]) / np.hypot(f["se_a"], g["se_a"])
            rel0 = (f["q0"] - g["q0"]) / (0.5 * (f["q0"] + g["q0"]))
            ok = abs(z0) <= Z_MAX or abs(rel0) <= REL_FLOOR
            rows.append(dict(en=en, f=f, g=g, z0=z0, rel0=rel0, za=za, verdict="PASS" if ok else "FAIL"))
    return rows


def dt_error(row, x):
    """(a dt/q0, its SE) in % at nu_max*dt = x."""
    f, dt = row["fit"], x / row["nu"]
    if f["q0"] == 0 or not np.isfinite(dt):
        return float("nan"), float("nan")
    return 100 * f["a"] * dt / f["q0"], 100 * f["se_a"] * dt / abs(f["q0"])


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def fmt(x):
    return "      n/a" if not np.isfinite(x) else f"{x:+9.3f}"


def report(runs, comp, conv, bolsig_dir):
    L = [f"PIC swarm vs the exact MC (acceptance) and BOLSIG+ ({bolsig_dir.resolve().name}; INFO); per-run "
         "tables are INFO (vs BOLSIG+), the criterion applies to the dt -> 0 fits vs the MC (summary at the end)",
         "rel = (PIC - ref)/ref in %; z = (PIC - BOLSIG+)/sqrt(SE_corr^2 + interp^2), (q0 - MC)/sqrt(se(q0)^2 + SE_MC^2)",
         "SE_corr = block SE x sqrt((1+r)/(1-r)), r = lag-1 autocorrelation of the blocks (clipped to [0, 0.9])",
         ""]
    for r in sorted(runs, key=lambda r: (r["EN"], r["scheme"], -r["dt"])):
        h = r["hdr"]
        L.append(f"== {r['name']}: E/N = {r['EN']:g} Td, {r['scheme']}, dt = {r['dt']:.4e} s, P = {r['P']:.4f}, "
                 f"{h.get('n_e_target', '?')} e, {h.get('relax_steps', '?')} + {h.get('measure_steps', '?')} steps, "
                 f"{h['blocks']} blocks, {h.get('run_time_s', '?')} s")
        if int(h.get("electrons_deleted", 0)) or float(h.get("eepf_fraction_above_range", 0)):
            L.append(f"   electrons_deleted = {h.get('electrons_deleted')}, "
                     f"eepf_fraction_above_range = {h.get('eepf_fraction_above_range')}")
        L.append(f"   {'quantity':34s} {'PIC':>12s} {'SE_corr':>10s} {'SE_nom':>10s} {'r':>6s} "
                 f"{'BOLSIG+':>12s} {'interp':>9s} {'rel %':>9s} {'z':>9s}")
        for q in comp[r["name"]]:
            rel, z = rel_z(q)
            L.append(f"   {q['label']:34s} {q['v']:12.5e} {q['se']:10.3e} {q['se_nom']:10.3e} {q['r']:+6.2f} "
                     f"{q['ref']:12.5e} {q['ref_err']:9.2e} {fmt(100 * rel)} {fmt(z)}")
        L.append("")
    for (en, scheme), c in conv.items():
        L.append(f"== Convergence in dt, E/N = {en:g} Td, {scheme}: fit q = q0 + a dt over "
                 + ", ".join(f"nu_max*dt = {-np.log(1 - r['P']):.4g} (P = {r['P']:.4f})" for r in c["runs"])
                 + f"; MC: {c['mc'] or 'none'}")
        L.append("   point SEs: " + ("pooled over the group (own = a run noisier than the others at "
                                     f"p < {POOL_P:g}; p_lo/p_hi = smallest one-sided F-test p, INFO)"
                                     if c["pool_why"] is None else f"per run ({c['pool_why']})"))
        L.append(f"   {'quantity':34s} {'q0 (dt->0)':>12s} {'SE':>10s} {'MC':>12s} {'rel %':>9s} {'z':>9s} "
                 f"{'BOLSIG+':>12s} {'rel %':>9s} {'z':>9s} {'chi2/dof':>9s} {'SEs':>6s} {'r_pool':>6s} "
                 f"{'p_lo':>6s} {'p_hi':>6s}  dt-error at each P [%]")
        for f in c["fits"]:
            rel, z = rel_z(dict(v=f["q0"], se=f["se"], ref=f["mc"], ref_err=f["mc_err"]))
            rel_b, z_b = rel_z(dict(v=f["q0"], se=f["se"], ref=f["ref"], ref_err=f["ref_err"]))
            cd = f"{f['chi2'] / f['dof']:9.2f}" if f["dof"] > 0 else "      n/a"
            if f["q0"] != 0 and f["key"] != "power_balance_residual":
                dte = "  ".join(f"{100 * f['a'] * r['dt'] / f['q0']:+.2f}" for r in c["runs"])
            else:
                dte = ""
            pp = " ".join("   n/a" if not np.isfinite(x) else f"{x:6.3f}" for x in (f["p_lo"], f["p_hi"]))
            rp = "   n/a" if not np.isfinite(f["r_pool"]) else f"{f['r_pool']:+6.2f}"
            L.append(f"   {f['label']:34s} {f['q0']:12.5e} {f['se']:10.3e} {f['mc']:12.5e} {fmt(100 * rel)} "
                     f"{fmt(z)} {f['ref']:12.5e} {fmt(100 * rel_b)} {fmt(z_b)} {cd} {f['se_mode']:>6s} {rp} "
                     f"{pp}  {dte}")
        L.append("")
    L += summary(conv)
    return "\n".join(L) + "\n"


def summary(conv):
    rows = verdicts(conv)
    L = [f"== ACCEPTANCE ([P1]): dt -> 0 extrapolation q0 vs the exact MC, |z| <= {Z_MAX:g} "
         f"or |rel| <= {100 * REL_FLOOR:g} %; BOLSIG+ columns INFO",
         f"   {'E/N':>5s} {'scheme':12s} {'quantity':34s} {'rel %':>9s} {'z':>9s} {'chi2/dof':>9s} "
         f"{'BOLS. rel%':>10s} {'BOLS. z':>9s}  verdict"]
    for r in sorted(rows, key=lambda r: (r["scheme"], r["en"])):
        f = r["fit"]
        cd = f"{f['chi2'] / f['dof']:9.2f}" if f["dof"] > 0 else "      n/a"
        L.append(f"   {r['en']:5g} {r['scheme']:12s} {f['label']:34s} {fmt(100 * r['rel'])} {fmt(r['z'])} {cd} "
                 f"{fmt(100 * r['rel_b']):>10s} {fmt(r['z_b'])}  {r['verdict']}")
    sc = scheme_check(conv)
    if sc:
        L += ["", f"== SCHEME CROSS-CHECK: null - per_particle, verdict on q0 (|z| <= {Z_MAX:g} or "
              f"|rel| <= {100 * REL_FLOOR:g} %); z(a) of the slopes INFO only (they differ by construction)",
              f"   {'E/N':>5s} {'quantity':34s} {'rel(q0) %':>9s} {'z(q0)':>9s} {'z(a)':>9s}  verdict"]
        for r in sc:
            L.append(f"   {r['en']:5g} {r['f']['label']:34s} {fmt(100 * r['rel0'])} {fmt(r['z0'])} "
                     f"{fmt(r['za'])}  {r['verdict']}")
    L += ["", "== DT ERROR a dt/q0 [%] (+- SE) at nu_max*dt = " + " / ".join(f"{x:g}" for x in X_QUOTE)
          + " (production / fallback); quoted, no verdict"]
    for scheme in sorted({r["scheme"] for r in rows}):
        sel = [r for r in rows if r["scheme"] == scheme and r["verdict"] != "n/a"
               and not r["fit"]["key"].startswith("power")]
        L.append(f"   {scheme}:")
        for en in sorted({r["en"] for r in sel}):
            for r in [r for r in sel if r["en"] == en]:
                e = [dt_error(r, x) for x in X_QUOTE]
                L.append(f"   {en:5g} {r['fit']['label']:34s} "
                         + "  ".join(f"{v:+7.2f} +- {u:5.2f}" for v, u in e))
    n = {v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "FAIL", "INFO", "no MC", "n/a")}
    nsf = sum(r["verdict"] == "FAIL" for r in sc)
    L += ["", "== TOTAL: " + ", ".join(f"{v} {k}" for k, v in n.items())
          + (f"; scheme cross-check {len(sc) - nsf} PASS, {nsf} FAIL" if sc else "")]
    return L


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def style(ax):
    ax.grid(True, color="#e0e0e0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def shared_legend(fig, axes):
    """One legend below the panels: scheme = color, estimator = filled (first) / open (second) marker."""
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=min(len(seen), 6), frameon=False, fontsize=8)


def focus_ylim(ax, pts):
    """Set the y range from the points with SE <= NOISY_PP (pts: (E/N, y, SE) in %); noisy points
    outside it are clipped and listed in the panel."""
    good = [(y, u) for _, y, u in pts if np.isfinite(y) and u <= NOISY_PP]
    noisy = [(en, y, u) for en, y, u in pts if np.isfinite(y) and u > NOISY_PP]
    if not good or not noisy:
        return
    lo = min(0.0, min(y - u for y, u in good))
    hi = max(0.0, max(y + u for y, u in good))
    pad = 0.08 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    ax.set_ylim(lo, hi)
    off = sorted({f"{en:g} Td" for en, y, u in noisy if not lo <= y <= hi or u > hi - lo})
    if off:
        ax.text(0.98, 0.95, "noisy, off scale: " + ", ".join(off), transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color="#555555")


PANELS = [  # (title, [(key prefix, estimator label, filled marker?)])
    ("mean energy", [("mean_energy_eV", "W_disp / counted", True)]),
    ("drift velocity W", [("W_disp_m_s", "W_disp / counted", True), ("W_cent_m_s", "W_cent / expected", False)]),
    ("elastic rate", [("k_count.C1", "W_disp / counted", True), ("k_expected.C1", "W_cent / expected", False)]),
    ("triplet excitation", [("k_count.C2", "W_disp / counted", True), ("k_expected.C2", "W_cent / expected", False)]),
    ("singlet excitation", [("k_count.C3", "W_disp / counted", True), ("k_expected.C3", "W_cent / expected", False)]),
    ("ionization", [("k_count.C4", "W_disp / counted", True), ("k_expected.C4", "W_cent / expected", False)]),
]


def plot_convergence(en, runs, comp, conv, out, mcref):
    """Relative deviation from the MC (BOLSIG+ where there is no MC) vs P, both schemes, with the
    linear fits to dt -> 0; BOLSIG+ relative to the MC as a dotted ink line."""
    sel = [r for r in runs if r["EN"] == en]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True)
    pmax = max(r["P"] for r in sel) * 1.08
    names = set()
    for ax, (title, series) in zip(axes.flat, PANELS):
        ax.axhline(0, color=C_REF, lw=0.8)
        for prefix, est, filled in series:
            for scheme, col in C_SCHEME.items():
                rs = sorted([r for r in sel if r["scheme"] == scheme], key=lambda r: r["P"])
                if not rs:
                    continue
                qs = [next(q for q in comp[r["name"]] if q["key"].startswith(prefix)) for r in rs]
                ref, ref_err, rname = plot_ref(qs[0], rs[0], mcref)
                if not np.isfinite(ref):
                    continue
                names.add(rname)
                if rname == "MC" and np.isfinite(qs[0]["ref"]) and scheme == "null":
                    ax.axhline(100 * (qs[0]["ref"] - ref) / ref, color=C_REF, lw=1.0, ls=":",
                               label="BOLSIG+ (INFO)")
                c = conv.get((en, scheme))
                fit = next(f for f in c["fits"] if f["key"].startswith(prefix)) if c else None
                y = [100 * (q["v"] - ref) / ref for q in qs]
                # error bars: the SE the fit uses (pooled where it applies)
                e = [100 * np.hypot(fit["se_by_run"][r["name"]] if fit else q["se"], ref_err) / ref
                     for r, q in zip(rs, qs)]
                lab = f"{scheme}" + (f", {est}" if est else "")
                ax.errorbar([r["P"] for r in rs], y, yerr=e, color=col, lw=0, elinewidth=1.2, capsize=0,
                            marker="o" if filled else "s", ms=6, mfc=col if filled else "white", mec=col,
                            mew=1.5, label=lab)
                if fit:
                    f = fit
                    # fit is linear in dt; P = 1 - exp(-nu_max dt) is nearly linear, map via the runs
                    nu = np.mean([-np.log(1 - r["P"]) / r["dt"] for r in rs])
                    pp = np.linspace(0, pmax, 50)
                    yy = 100 * (f["q0"] + f["a"] * (-np.log(1 - pp) / nu) - ref) / ref
                    ax.plot(pp, yy, color=col, lw=1.0, ls="-" if filled else "--", alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, pmax)
        style(ax)
    rn = " or ".join(sorted(names)) or "ref"
    for ax in axes[1]:
        ax.set_xlabel("P = 1 − exp(−ν$_{max}$Δt)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"(PIC − {rn})/{rn} [%]")
    shared_legend(fig, axes)
    fig.suptitle(f"PIC swarm vs {rn}, E/N = {en:g} Td: collision probability per step P "
                 "(lines: fit linear in Δt; bars: ±1σ as used in the fit, incl. reference)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = out / f"swarm_conv_{en:g}Td.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_eepf(en, runs, eedf, out):
    sel = sorted([r for r in runs if r["EN"] == en], key=lambda r: (r["scheme"], -r["P"]))
    curves, _ = bolsig_eedf_at(eedf, en)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ref = curves[-1][1]
    alphas = {}
    for r in sel:
        col = C_SCHEME.get(r["scheme"], C_REF)
        n = alphas.setdefault(r["scheme"], 0)
        alphas[r["scheme"]] += 1
        e, f = r["eepf"][:, 0], r["eepf"][:, 1]
        ok = f > 0
        lw = 1.6 - 0.4 * n
        ls = ["-", "--", ":", "-."][n % 4]
        a1.semilogy(e[ok], f[ok], color=col, lw=lw, ls=ls, label=f"PIC {r['scheme']}, P = {r['P']:.3f}")
        fr = np.interp(e, ref[:, 0], ref[:, 1], left=np.nan, right=np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            a2.plot(e, f / fr, color=col, lw=lw, ls=ls)
    for lab, a, ls in curves:
        ok = np.isfinite(a[:, 1]) & (a[:, 1] > 0)
        a1.semilogy(a[ok, 0], a[ok, 1], color=C_REF, lw=0.9, ls=ls, label=lab)
    emax = max(r["eepf"][r["eepf"][:, 1] > 0, 0].max() for r in sel)
    a1.set(ylabel="EEPF [eV$^{-3/2}$]", xlim=(0, emax), ylim=(1e-9, None),
           title=f"EEPF, E/N = {en:g} Td")
    a1.legend(frameon=False, fontsize=7)
    a2.axhline(1, color=C_REF, lw=0.6)
    a2.set(xlabel="energy [eV]", ylabel="PIC / BOLSIG+" + (" (interp.)" if len(curves) > 1 else ""),
           ylim=(0.5, 2.0))
    for a in (a1, a2):
        style(a)
    fig.tight_layout()
    p = out / f"swarm_eepf_{en:g}Td.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_vs_en(runs, comp, out, mcref):
    """Deviation from the MC (BOLSIG+ where there is no MC) vs E/N at the smallest P of each scheme
    (only with >= 2 E/N)."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True)
    names = set()
    for ax, (title, series) in zip(axes.flat, PANELS):
        ax.axhline(0, color=C_REF, lw=0.8)
        panel = []
        for prefix, est, filled in series:
            for scheme, col in C_SCHEME.items():
                pts = []
                for en in sorted({r["EN"] for r in runs}):
                    rs = [r for r in runs if r["EN"] == en and r["scheme"] == scheme]
                    if not rs:
                        continue
                    r = min(rs, key=lambda r: r["P"])
                    q = next(q for q in comp[r["name"]] if q["key"].startswith(prefix))
                    ref, ref_err, rname = plot_ref(q, r, mcref)
                    if np.isfinite(ref):
                        names.add(rname)
                        pts.append((en, 100 * (q["v"] - ref) / ref, 100 * np.hypot(q["se"], ref_err) / ref))
                panel += pts
                if pts:
                    x, y, e = np.array(pts).T
                    ax.errorbar(x, y, yerr=e, color=col, lw=1.0, ls="-" if filled else "--", elinewidth=1.2,
                                marker="o" if filled else "s", ms=6, mfc=col if filled else "white", mec=col,
                                mew=1.5, label=f"{scheme}" + (f", {est}" if est else ""))
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        style(ax)
        focus_ylim(ax, panel)
    rn = " or ".join(sorted(names)) or "ref"
    for ax in axes[1]:
        ax.set_xlabel("E/N [Td]")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"(PIC − {rn})/{rn} [%]")
    shared_legend(fig, axes)
    fig.suptitle(f"PIC swarm vs {rn} at the smallest P of each scheme", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = out / "swarm_vs_EN.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_dt_error_vs_en(conv, out):
    """Delta-t error a dt/q0 at nu_max*dt = 0.05 (filled) and 0.1 (open) vs E/N, per scheme."""
    rows = [r for r in verdicts(conv) if r["verdict"] != "n/a"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True)
    for ax, (title, series) in zip(axes.flat, PANELS):
        ax.axhline(0, color=C_REF, lw=0.8)
        panel = []
        for prefix, est, filled in series:
            for scheme, col in C_SCHEME.items():
                sel = sorted([r for r in rows if r["scheme"] == scheme and r["fit"]["key"].startswith(prefix)],
                             key=lambda r: r["en"])
                if not sel:
                    continue
                for x, mk in zip(X_QUOTE, ("o", "s")):
                    e = np.array([dt_error(r, x) for r in sel])
                    panel += [(r["en"], v, u) for r, (v, u) in zip(sel, e)]
                    ax.errorbar([r["en"] for r in sel], e[:, 0], yerr=e[:, 1], color=col, lw=1.0,
                                ls="-" if filled else "--", elinewidth=1.2, marker=mk, ms=5,
                                mfc=col if x == X_QUOTE[0] else "white", mec=col, mew=1.3)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        style(ax)
        focus_ylim(ax, panel)
    for ax in axes[1]:
        ax.set_xlabel("E/N [Td]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Δt error a·Δt/q$_0$ [%]")
    # one entry per encoding: color = scheme, marker = step, line style = estimator
    from matplotlib.lines import Line2D
    used = {scheme for _, scheme in conv}
    handles = [Line2D([], [], color=col, lw=1.5, label=s) for s, col in C_SCHEME.items() if s in used]
    handles += [Line2D([], [], color=C_REF, lw=0, marker=mk, ms=5, mfc=C_REF if x == X_QUOTE[0] else "white",
                       mec=C_REF, label=f"ν$_{{max}}$Δt = {x:g}") for x, mk in zip(X_QUOTE, ("o", "s"))]
    handles += [Line2D([], [], color=C_REF, lw=1.0, ls="-", label="W_disp / counted"),
                Line2D([], [], color=C_REF, lw=1.0, ls="--", label="W_cent / expected")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.suptitle("Δt error of the PIC swarm (fit q = q$_0$ + aΔt) at the production (0.05) and fallback (0.1) "
                 "step; dashed: second estimator", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = out / "swarm_dt_error_vs_EN.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+", help="swarm run directories")
    ap.add_argument("--mc", type=Path, nargs="+", default=[], help="Monte Carlo runs (acceptance reference)")
    ap.add_argument("--bolsig", type=Path, default=BOLSIG_DEFAULT, help="BOLSIG+ reference run directory (INFO)")
    ap.add_argument("--out", type=Path, help="output directory (default: the run directory, if only one)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-pool", action="store_true", help="per-run SEs in the dt fits (behaviour before 2026-10-24)")
    args = ap.parse_args()

    if args.out is None:
        if len(args.runs) != 1:
            die("--out is required with several runs")
        args.out = args.runs[0]
    args.out.mkdir(parents=True, exist_ok=True)

    tables, eedf = read_bolsig(args.bolsig)
    tg300 = args.bolsig / "tg300_EN.dat"
    tables_thermal = {t: a for t, a in parse_en_table(tg300)} if tg300.exists() else None
    runs = [read_run(r) for r in args.runs]
    if len({r["name"] for r in runs}) != len(runs):
        die("the same run is given twice")
    if any(r["targets"] == "thermal" for r in runs):
        if tables_thermal is None:
            die(f"thermal runs need {tg300}")
        if any(abs(r["T"] - 300.0) > 1e-6 for r in runs if r["targets"] == "thermal"):
            die("thermal runs: the BOLSIG+ series tg300_EN.dat is for 300 K only")
    comp = {r["name"]: quantities(r, tables_thermal if r["targets"] == "thermal" else tables) for r in runs}
    conv = convergence(runs, comp, pool=not args.no_pool)
    mcs = [read_mc(d) for d in args.mc]
    attach_mc(conv, mcs)
    mcref = mc_refs(runs, mcs)
    text = report(runs, comp, conv, args.bolsig)
    print(text, end="")
    (args.out / "swarm_compare_results.txt").write_text(text)
    if not args.no_plots:
        plots = []
        for en in sorted({r["EN"] for r in runs}):
            plots.append(plot_convergence(en, runs, comp, conv, args.out, mcref))
            plots.append(plot_eepf(en, runs, eedf, args.out))
        if len({r["EN"] for r in runs}) > 1:
            plots.append(plot_vs_en(runs, comp, args.out, mcref))
            if conv:
                plots.append(plot_dt_error_vs_en(conv, args.out))
        print("plots written: " + ", ".join(str(p) for p in plots))
    if any(r["verdict"] == "FAIL" for r in verdicts(conv)) or any(r["verdict"] == "FAIL" for r in scheme_check(conv)):
        sys.exit(1)


if __name__ == "__main__":
    main()
