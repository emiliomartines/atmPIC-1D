#!/usr/bin/env python3
"""Thread-scaling sweep on the final deck (paper 1 §3.2, Fig. P1; runs/scaling_sweep.sh, user approval 2026-11-07).

Usage:  scaling_sweep.py --one LOG T0 T1     one run: time per step [s] between the progress lines t = T0 and t = T1
        scaling_sweep.py SWEEP_DIR T0 T1     table over all log_<label>_r<k>.log of SWEEP_DIR
Each log line is '<unix time [s]> <eduPIC stdout line>'. Time per step = (stamp(T1) - stamp(T0)) / (T1 - T0) [s].
Speed-up = median time per step at 1 thread / median at n threads; efficiency = speed-up / threads.
Reproducibility check: the particle counts (#e, #i) of the progress lines T0..T1 must be identical in all runs
(rng = philox: the output does not depend on the thread count or placement, [P1]).
"""
import re
import statistics
import sys
from pathlib import Path

PAT = re.compile(r"^(\d+\.\d+)\s+c =\s+(\d+)\s+t =\s+(\d+)\s+#e =\s+(\d+)\s+#i =\s+(\d+)")


def parse(f, t0, t1):
    stamps, counts = {}, {}
    for line in Path(f).read_text(errors="replace").splitlines():
        m = PAT.match(line)
        if m and t0 <= int(m.group(3)) <= t1:
            t = int(m.group(3))
            stamps[t] = float(m.group(1))
            counts[t] = (int(m.group(4)), int(m.group(5)))
    if t0 not in stamps or t1 not in stamps:
        raise ValueError(f"{f}: progress line t = {t0} or t = {t1} missing")
    return (stamps[t1] - stamps[t0]) / (t1 - t0), counts


def threads(label):
    return int(re.match(r"\d+", label).group())


if sys.argv[1] == "--one":
    dt, _ = parse(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    print(f"{dt * 1e6:.1f} us/step ({1 / dt:.0f} steps/s)")
    sys.exit(0)

d, t0, t1 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
runs, ref_counts, bad = {}, None, []
for f in sorted(d.glob("log_*_r*.log")):
    label = re.match(r"log_(.+)_r\d+\.log", f.name).group(1)
    try:
        dt, counts = parse(f, t0, t1)
    except ValueError as e:
        print(f"skipped: {e}")
        continue
    runs.setdefault(label, []).append(dt)
    if ref_counts is None:
        ref_counts = counts
    elif counts != ref_counts:
        bad.append(f.name)
if not runs:
    sys.exit("no complete runs")
base = statistics.median(runs["1"]) if "1" in runs else None
print(f"# window t = {t0}..{t1} steps; time per step [us]: median (min-max) over repeats")
print("# label threads n_runs median min max speed-up efficiency")
for label in sorted(runs, key=lambda s: (threads(s), s)):
    v, n = runs[label], threads(label)
    med = statistics.median(v)
    su = f"{base / med:.2f} {base / med / n:.3f}" if base else "- -"
    print(f"{label} {n} {len(v)} {med * 1e6:.1f} {min(v) * 1e6:.1f} {max(v) * 1e6:.1f} {su}")
print("# particle counts identical in all runs" if not bad else f"# WARNING: particle counts differ in {bad}")
