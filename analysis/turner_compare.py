#!/usr/bin/env python3
"""Compare a Turner benchmark run with Turner et al., Phys. Plasmas 20, 013507 (2013).

Implements the acceptance criterion in [P1] ("Turner 2013 benchmark:
set-up", agreed 2026-10-18): Turner's X^2 test (Eq. 6, Table IV) on the ion density,

    X^2 = sum_j [n_i(x_j) - nbar_i(x_j)]^2 / sigma_i(x_j)^2,

summed over all mesh points j, with n_i our ion density averaged over the 32 measured
cycles (density.dat, col. 3), nbar_i the benchmark mean (col. 5) and sigma_i the
benchmark population standard deviation (col. 7) of data/turner_benchmark_results.dat.

Usage:
    python3 analysis/turner_compare.py runs/2026-10-18_turner_case1 [--case N] [--no-plots]

The case number is read from the header of input.txt ("benchmark case N") unless given
with --case. Writes `turner_compare_results.txt` and `turner_compare.png` into the run
directory (output is never committed). Exit code 1 if the verdict is FAIL, 2 if the run
cannot be evaluated.

Units: SI (m, m^-3). Plots use scaled units stated on the axes.

Verdict (ion-density X^2 against the Table IV ranges): PASS inside the 95 % range;
MARGINAL outside it but inside the 99 % range (repeat with another seed); FAIL above the
99 % range; INFO below the lower bound (less noise than expected, not a failure).
Everything else in the report is INFO.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REF_FILE = Path(__file__).resolve().parent.parent / "data" / "turner_benchmark_results.dat"

# Per case: total RF cycles (Table I), mesh points, X^2 ranges (Table IV): 95 %, 99 %
CASES = {
    1: dict(cycles=1280, n_g=129, r95=(55, 303), r99=(48, 405)),
    2: dict(cycles=5120, n_g=257, r95=(177, 435), r99=(160, 548)),
    3: dict(cycles=5120, n_g=513, r95=(405, 693), r99=(382, 798)),
    4: dict(cycles=15360, n_g=513, r95=(417, 665), r99=(392, 730)),
}
MEASURED_CYCLES = 32   # averaging window of Table I

# Colors as in edupic_ref_compare.py (categorical slots 1-2); benchmark in ink
C_E, C_I, C_REF = "#2a78d6", "#eb6834", "#0b0b0b"


def die(msg):
    print(f"cannot evaluate: {msg}", file=sys.stderr)
    sys.exit(2)


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

def read_reference(case):
    """Benchmark columns of one case: x, ne mean, ne sd(mean), ne sd(pop), ni ..., [m], [m^-3]."""
    rows, current = [], None
    for line in REF_FILE.read_text().splitlines():
        m = re.match(r"^#\s*Case\s+(\d+)", line)
        if m:
            current = int(m.group(1))
            continue
        if current == case and line.strip() and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    if not rows:
        die(f"case {case} not found in {REF_FILE}")
    a = np.array(rows)
    if a.shape[1] != 7:
        die(f"{REF_FILE}: case {case} has {a.shape[1]} columns, expected 7")
    return a


def parse_info(path):
    """Return dict label -> float from the code's info.txt."""
    vals = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^(.+?)\s*=\s*([-+0-9.eE]+)", line)
        if m:
            vals[m.group(1).strip()] = float(m.group(2))
    return vals


def case_from_input(run):
    m = re.search(r"benchmark case\s+(\d+)", (run / "input.txt").read_text())
    return int(m.group(1)) if m else None


def load_run(run, case):
    spec = CASES[case]
    info = parse_info(run / "info.txt")
    ncyc = info.get("# of simulation cycles in this run")
    if ncyc != MEASURED_CYCLES:
        die(f"info.txt reports {ncyc} cycles in the last run, expected a {MEASURED_CYCLES}-cycle measurement")
    conv = np.loadtxt(run / "conv.dat", ndmin=2)
    if int(conv[-1, 0]) != spec["cycles"]:
        die(f"conv.dat ends at cycle {int(conv[-1, 0])}, case {case} needs {spec['cycles']}")
    dens = np.loadtxt(run / "density.dat", ndmin=2)
    if dens.shape[0] != spec["n_g"]:
        die(f"density.dat has {dens.shape[0]} points, case {case} has {spec['n_g']}")
    return dict(info=info, conv=conv, x=dens[:, 0], ne=dens[:, 1], ni=dens[:, 2])


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

def x2_verdict(x2, spec):
    lo95, hi95 = spec["r95"]
    lo99, hi99 = spec["r99"]
    if x2 < lo95:
        return "INFO"   # below the range: less noise than expected
    if x2 <= hi95:
        return "PASS"
    if x2 <= hi99:
        return "MARGINAL"
    return "FAIL"


def compare(d, ref, case):
    spec = CASES[case]
    x_ref = ref[:, 0]
    dx_max = np.max(np.abs(d["x"] - x_ref))
    # Reference x deviates from j*L/(n_g-1) by up to 2.4e-7 m (0.18 % of dx, cases 3-4),
    # growing with x (single-precision accumulation in the reference code, not rounding)
    if dx_max > 1e-2 * (x_ref[1] - x_ref[0]):
        die(f"meshes differ: max |x - x_ref| = {dx_max:.3e} m")

    ne_ref, ne_sd = ref[:, 1], ref[:, 3]
    ni_ref, ni_sd = ref[:, 4], ref[:, 6]
    if np.any(ni_sd <= 0):
        die("benchmark ion population standard deviation is zero at some mesh point")
    zi = (d["ni"] - ni_ref) / ni_sd
    ze = (d["ne"] - ne_ref) / ne_sd
    x2 = float(np.sum(zi ** 2))
    x2e = float(np.sum(ze ** 2))
    mid = len(x_ref) // 2

    # Stationarity: change in the number of ion superparticles over the last 10 % of the run
    c = d["conv"]
    k = max(len(c) // 10, 2)
    drift_i = (c[-1, 2] - c[-k, 2]) / c[-k, 2]

    res = dict(case=case, spec=spec, x2=x2, x2e=x2e, zi=zi, ze=ze, mid=mid,
               verdict=x2_verdict(x2, spec),
               mid_i=(d["ni"][mid] - ni_ref[mid]) / ni_ref[mid],
               mid_e=(d["ne"][mid] - ne_ref[mid]) / ne_ref[mid],
               sys_i=float(np.sum(d["ni"] - ni_ref) / np.sum(ni_ref)),
               zmax=float(np.max(np.abs(zi))), jmax=int(np.argmax(np.abs(zi))),
               drift_i=drift_i, k=k)
    return res


def report(d, ref, res, run):
    spec, case, mid = res["spec"], res["case"], res["mid"]
    x = ref[:, 0]
    n = len(x)
    lines = [
        f"Turner 2013 benchmark comparison, case {case}, run {run.resolve().name}",
        f"reference: {REF_FILE.name} (Turner 2013 supplement, 20 Dec 2012)",
        f"run: {int(d['conv'][-1, 0])} RF cycles, last {MEASURED_CYCLES} averaged; {n} mesh points; "
        f"final {int(d['conv'][-1, 1])} e / {int(d['conv'][-1, 2])} ion superparticles",
        "",
        f"X^2 (ion density, Turner Eq. 6)       = {res['x2']:.1f}",
        f"  Table IV range 95 % / 99 %          = {spec['r95'][0]}-{spec['r95'][1]} / "
        f"{spec['r99'][0]}-{spec['r99'][1]}",
        f"  verdict                             = {res['verdict']}",
        "",
        "INFO (no acceptance criterion):",
        f"  midplane x = {x[mid]:.5e} m: n_i ours {d['ni'][mid]:.4e}, benchmark {ref[mid, 4]:.4e} m^-3, "
        f"diff {100 * res['mid_i']:+.2f} % ({res['zi'][mid]:+.2f} sigma_pop)",
        f"  midplane n_e: ours {d['ne'][mid]:.4e}, benchmark {ref[mid, 1]:.4e} m^-3, "
        f"diff {100 * res['mid_e']:+.2f} % ({res['ze'][mid]:+.2f} sigma_pop)",
        f"  integrated n_i, sum(ours - ref)/sum(ref) = {100 * res['sys_i']:+.3f} %",
        f"  max |n_i - ref|/sigma_pop           = {res['zmax']:.2f} at x = {x[res['jmax']]:.5e} m",
        f"  X^2 for n_e (no reference range)    = {res['x2e']:.1f}",
        f"  ion superparticles, change over the last {res['k']} cycles = {100 * res['drift_i']:+.2f} %",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def style(ax):
    ax.grid(True, color="#e0e0e0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot(d, ref, res, run):
    x_cm = ref[:, 0] * 1e2
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    for col_ref, col_sd, ours, c, lab in ((4, 6, d["ni"], C_I, "ions"), (1, 3, d["ne"], C_E, "electrons")):
        a1.fill_between(x_cm, (ref[:, col_ref] - ref[:, col_sd]) * 1e-14,
                        (ref[:, col_ref] + ref[:, col_sd]) * 1e-14, color=c, alpha=0.2, lw=0)
        a1.plot(x_cm, ref[:, col_ref] * 1e-14, color=C_REF, lw=0.8, ls="--")
        a1.plot(x_cm, ours * 1e-14, color=c, lw=1.5, label=f"{lab}, this run")
    a1.plot([], [], color=C_REF, lw=0.8, ls="--", label="benchmark mean (band: ±σ_pop)")
    a1.set(ylabel="density [10$^{14}$ m$^{-3}$]",
           title=f"Turner 2013 case {res['case']}: X² = {res['x2']:.0f} "
                 f"(95 %: {res['spec']['r95'][0]}–{res['spec']['r95'][1]}) → {res['verdict']}")
    a1.legend(frameon=False, fontsize=8)
    style(a1)

    a2.axhspan(-1, 1, color="#f0f0f0", zorder=0)
    a2.plot(x_cm, res["zi"], color=C_I, lw=1.0, marker=".", ms=3)
    a2.axhline(0, color=C_REF, lw=0.6)
    a2.set(xlabel="x [cm]", ylabel="(n$_i$ − ref)/σ$_{pop}$")
    style(a2)
    fig.tight_layout()
    fig.savefig(run / "turner_compare.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="run directory with eduPIC measurement output")
    ap.add_argument("--case", type=int, choices=sorted(CASES), help="benchmark case (default: from input.txt)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    case = args.case or case_from_input(args.run)
    if case is None:
        die("case not given and not found in the input.txt header; use --case")
    ref = read_reference(case)
    d = load_run(args.run, case)
    res = compare(d, ref, case)
    text = report(d, ref, res, args.run)
    print(text, end="")
    (args.run / "turner_compare_results.txt").write_text(text)
    if not args.no_plots:
        plot(d, ref, res, args.run)
        print(f"plot written to {args.run}/turner_compare.png")
    sys.exit(1 if res["verdict"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
