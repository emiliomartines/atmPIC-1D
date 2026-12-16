#!/usr/bin/env python3
"""Three-way comparison: Monte Carlo swarm (analysis/mc_swarm.py) vs PIC swarm (dt -> 0) vs BOLSIG+.

The MC has neither the PIC time-step error nor the two-term approximation of BOLSIG+, so
  PIC(dt -> 0) - MC   tests the PIC electron kinetics (should vanish within the errors),
  BOLSIG+ - MC        measures the two-term error of BOLSIG+ (plus its numerics).
No verdicts: the acceptance verdicts vs the MC are in analysis/swarm_compare.py (--mc); this
script keeps the three-way table, in particular BOLSIG+ - MC. z uses the combined SE of the two values.

PIC values are the weighted linear dt -> 0 fits of analysis/swarm_compare.py (same code,
same numbers as its report), per collision scheme. MC values: mc_results.txt, SE from
the scatter of the independent workers.

Usage:
    python3 analysis/mc_compare.py --mc MC_RUN [MC_RUN ...] --pic PIC_RUN [PIC_RUN ...]
                                   [--bolsig DIR] [--out FILE]

Units: as in the two scripts (eV, m/s, m^3/s; E/N in Td).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swarm_compare as sc  # noqa: E402


def zrel(a, sa, b, sb):
    """(a - b)/b in %, and z with the combined SE."""
    s = np.hypot(sa, sb)
    return 100 * (a - b) / b, ((a - b) / s if s > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mc", type=Path, nargs="+", required=True)
    ap.add_argument("--pic", type=Path, nargs="+", required=True)
    ap.add_argument("--bolsig", type=Path, default=sc.BOLSIG_DEFAULT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    tables, _ = sc.read_bolsig(args.bolsig)
    runs = [sc.read_run(r) for r in args.pic]
    mcs = [sc.read_mc(d) for d in args.mc]
    if any(r["targets"] != "cold" for r in runs) or any(m["targets"] != "cold" for m in mcs):
        sc.die("mc_compare.py compares cold-target runs only (thermal: swarm_compare.py --mc)")
    comp = {r["name"]: sc.quantities(r, tables) for r in runs}
    conv = sc.convergence(runs, comp)
    L = [f"MC (exact free flights) vs PIC dt -> 0 vs BOLSIG+ ({args.bolsig.resolve().name})",
         "d% = (X - MC)/MC in %; z with the combined SE. MC rates: counted and expected are both exact",
         "estimators; BOLSIG+ is compared with the MC expected rate (smaller SE).", ""]
    for mc in sorted(mcs, key=lambda m: m["EN"]):
        en = mc["EN"]
        groups = [(s, c) for (e, s), c in conv.items() if abs(e - en) < 1e-6]
        if not groups:
            L += [f"== {en:g} Td: no PIC group with this E/N", ""]
            continue
        pic_procs = groups[0][1]["runs"][0]["procs"]
        kmap = sc.mc_key_map(pic_procs, mc["procs"])
        h = mc["hdr"]
        L.append(f"== {en:g} Td: MC {mc['name']} ({h['workers']} workers x {h['n_e_target_per_worker']} e, "
                 f"measure {h['measure_s']} s each)")
        head = f"   {'quantity':34s} {'MC':>12s} {'SE %':>7s}"
        for s, _ in groups:
            head += f" | {'PIC ' + s:>14s} {'d%':>8s} {'z':>7s}"
        head += f" | {'BOLSIG+':>12s} {'d%':>8s} {'z':>8s}"
        L.append(head)
        fits = {s: {f["key"]: f for f in c["fits"]} for s, c in groups}
        for key, mkey in kmap.items():
            f0 = fits[groups[0][0]][key]
            mv, ms = mc["q"][mkey]
            if not np.isfinite(mv) or mv == 0:
                continue
            line = f"   {f0['label']:34s} {mv:12.5e} {100 * ms / abs(mv):7.3f}"
            for s, _ in groups:
                f = fits[s][key]
                d, z = zrel(f["q0"], f["se"], mv, ms)
                line += f" | {f['q0']:14.5e} {d:+8.3f} {z:+7.2f}"
            ref, ref_err = f0["ref"], f0["ref_err"]
            if np.isfinite(ref) and not (key.startswith("k_count")):
                d, z = zrel(ref, ref_err, mv, ms)
                line += f" | {ref:12.5e} {d:+8.3f} {z:+8.2f}"
            L.append(line)
        m, s = mc["q"]["power_balance_residual"]
        L += [f"   MC power balance residual {m:+.2e} +- {s:.1e}", ""]
    text = "\n".join(L) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
