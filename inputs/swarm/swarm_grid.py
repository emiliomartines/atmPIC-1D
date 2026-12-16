#!/usr/bin/env python3
"""PIC swarm grid ([P1], run plan revised 2026-10-22).

30 runs, He at 1 atm (gas density at 300 K; electrons hit atoms at rest), equal_isotropic:
  null          at E/N = 1, 3, 5, 10, 20, 50, 100, 300 Td x nu_max*dt = 0.1, 0.05, 0.025
  per_particle  at E/N = 100, 300 Td                    x the same three steps

Usage (from the repository root):
    python3 inputs/swarm/swarm_grid.py decks             # write inputs/swarm/grid/*.txt
    python3 inputs/swarm/swarm_grid.py setup  DATE       # build once, create runs/DATE_swarm_grid_*
    python3 inputs/swarm/swarm_grid.py launch DATE       # start all runs detached (user approval!)
    python3 inputs/swarm/swarm_grid.py status DATE

Run lengths, in physical time and the same at the three steps of one E/N (dt halved exactly):
  relaxation  max(10 tau_eps, 2.5e5 steps at nu_max*dt = 0.1)
  measurement max(30 tau_eps, 1e6   steps at nu_max*dt = 0.1), 10 blocks (each >= 3 tau_eps)
tau_eps = <eps> / (power per electron) from the BOLSIG+ reference at the grid E/N
(runs/2026-10-22_bolsig_he_1atm_grid/ref_EN.dat). The floors (the pilot's lengths) keep the
statistics usable at high E/N, where 40 tau_eps is only ~4e3 steps at 300 Td.

nu_max = 2.196221825e12 1/s is the code's max_electron_coll_freq() (bin centres), the value
used by the info.txt check and printed as nu_max_s in swarm_results.txt. dt at nu_max*dt = 0.1
is rounded down, so the production step 0.05 does not exceed eduPIC's 0.05 limit.
Units: E/N in Td, dt in s, energies in eV.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from bolsig_run import parse_en_table  # noqa: E402

DECK_DIR = ROOT / "inputs" / "swarm" / "grid"
BOLSIG_REF = ROOT / "runs" / "2026-10-22_bolsig_he_1atm_grid" / "ref_EN.dat"
SOURCE = ROOT / "src" / "eduPIC.cpp"
# Own build path, so that setup never replaces the binary build/atmPIC1D.
# Flags as in src/README.md; with rng = mt19937 the output is the same with or without -fopenmp.
BUILD = ROOT / "build" / "swarm" / "atmPIC1D"
CXX = ["g++", "-O3", "-std=c++17", "-Wall", "-fopenmp"]

N_GAS = 2.446314142e25          # [m^-3], 101325 Pa / (k_B 300 K), as printed by the code
NU_MAX = 2.196221825e12         # [1/s], max_electron_coll_freq() for Biagi 7.1 at N_GAS
DT_01 = math.floor(0.1 / NU_MAX * 1e20) / 1e20   # [s], nu_max*dt = 0.1, rounded down
STEPS = {"0.1": (DT_01, 1), "0.05": (DT_01 / 2, 2), "0.025": (DT_01 / 4, 4)}
EN_ALL = [1, 3, 5, 10, 20, 50, 100, 300]
EN_PP = [100, 300]
N_E = 10000
BLOCKS = 10
RELAX_MIN, MEASURE_MIN = 250_000, 1_000_000     # steps at nu_max*dt = 0.1
NS_RELAX, NS_MEASURE, PP_FACTOR = 28e-9, 44e-9, 1.6  # [s per electron-step], pilot/10 Td runs


def runs():
    """List of (E/N, step label, scheme, seed)."""
    out = []
    for i, en in enumerate(EN_ALL):
        for j, x in enumerate(STEPS):
            out.append((en, x, "null", 6000 + 100 * i + 10 * j))
            if en in EN_PP:
                out.append((en, x, "per_particle", 6000 + 100 * i + 10 * j + 1))
    return out


def name(en, x, scheme):
    return f"{en}Td_x{x}_{scheme}"


def tau_eps():
    """tau_eps [s] per grid E/N from BOLSIG+: <eps> / (Power/N * N)."""
    d = dict(parse_en_table(BOLSIG_REF))
    e, p = d["Mean energy (eV)"], d["Power /N (eV m3/s)"]
    return {round(en): eps / (pw * N_GAS) for (en, eps), (_, pw) in zip(e, p)}


def lengths(tau):
    """(relax, measure) steps at nu_max*dt = 0.1, rounded up to multiples of 1000."""
    up = lambda n: 1000 * math.ceil(n / 1000)
    return (up(max(10 * tau / DT_01, RELAX_MIN)),
            up(max(30 * tau / DT_01, MEASURE_MIN)))


def deck(en, x, scheme, seed, tau):
    dt, k = STEPS[x]
    relax, meas = lengths(tau)
    return f"""# PIC swarm grid, He at 1 atm, 300 K (gas density only; electrons hit atoms at rest), {en} Td
# Swarm benchmark, [P1] Section 3.1. Written by inputs/swarm/swarm_grid.py.
# nu_max*dt = {x} (nu_max = {NU_MAX:.10g} 1/s); tau_eps = {tau:.4g} s (BOLSIG+);
# relax {relax * dt * k:.4g} s = {relax * DT_01 / tau:.1f} tau_eps, measure {meas * DT_01:.4g} s = {meas * DT_01 / tau:.1f} tau_eps, {BLOCKS} blocks.
mode                 = swarm
gas                  = He
pressure_Pa          = 101325
T_gas_K              = 300.0
swarm_EN_Td          = {en}
swarm_dt_s           = {dt:.10g}      # nu_max*dt = {NU_MAX * dt:.6f}, P = 1 - exp(-nu_max dt) = {1 - math.exp(-NU_MAX * dt):.5f}
swarm_n_e            = {N_E}
swarm_relax_steps    = {relax * k}
swarm_measure_steps  = {meas * k}
swarm_blocks         = {BLOCKS}
init_Te_K            = 11604.5       # 1 eV Maxwellian start
ionization_model     = equal_isotropic   # as in the BOLSIG+ reference (equal energy sharing)
collision_scheme     = {scheme}
seed                 = {seed}
e_cross_sections_file        = ../../data/turner_benchmark_he_electron_table.dat   # Biagi 7.1, same as BOLSIG+
ion_cross_sections_file.He+  = ../../data/turner_benchmark_he_ion_table.dat        # read by set_gas; ions discarded
ion_cross_sections_unit_m2.He+ = 1e-20
ion_subcycles.He+    = 1
"""


RUN_SH = """#!/bin/bash
cd "$(dirname "$0")"
echo "$(date '+%F %T') start PID $$" >> chain.log
./atmPIC1D swarm > run.log 2>&1
echo "$(date '+%F %T') exit $?" >> chain.log
"""


def cmd_decks():
    tau = tau_eps()
    DECK_DIR.mkdir(exist_ok=True)
    total = 0.0
    print(f"dt(0.1) = {DT_01:.10g} s, nu_max*dt = {NU_MAX * DT_01:.8f}")
    for en, x, scheme, seed in runs():
        (DECK_DIR / f"he_1atm_grid_{name(en, x, scheme)}.txt").write_text(
            deck(en, x, scheme, seed, tau[en]))
        relax, meas = lengths(tau[en])
        k = STEPS[x][1]
        cost = N_E * k * (relax * NS_RELAX + meas * NS_MEASURE)
        cost *= PP_FACTOR if scheme == "per_particle" else 1
        total += cost
        print(f"{name(en, x, scheme):24s} seed {seed}  steps {relax * k:>9d} + {meas * k:>9d}"
              f"  est. {cost / 60:6.1f} min")
    print(f"{len(runs())} decks in {DECK_DIR.relative_to(ROOT)}; total est. {total / 3600:.1f} core-h")


def run_dirs(date):
    return [(ROOT / "runs" / f"{date}_swarm_grid_{name(en, x, s)}", en, x, s)
            for en, x, s, _ in runs()]


def cmd_setup(date):
    dirs = run_dirs(date)
    if any(d.exists() for d, *_ in dirs):
        sys.exit("some run directories exist already; nothing done")
    BUILD.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(CXX + ["-o", str(BUILD), str(SOURCE)], check=True)
    for d, en, x, s in dirs:
        d.mkdir(parents=True)
        shutil.copy2(BUILD, d / "atmPIC1D")
        shutil.copy2(SOURCE, d / "eduPIC_source.cpp")
        shutil.copy2(DECK_DIR / f"he_1atm_grid_{name(en, x, s)}.txt", d / "input.txt")
        (d / "run.sh").write_text(RUN_SH)
        (d / "run.sh").chmod(0o755)
    print(f"{len(dirs)} run directories created; binary {BUILD.relative_to(ROOT)}")


def cmd_launch(date):
    dirs = run_dirs(date)
    if any((d / "chain.log").exists() for d, *_ in dirs):
        sys.exit("some runs were started already; nothing done")
    for d, *_ in dirs:
        subprocess.Popen(["setsid", "nohup", "./run.sh"], cwd=d, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    print(f"{len(dirs)} runs started")


def cmd_status(date):
    for d, *_ in run_dirs(date):
        log = d / "chain.log"
        last = log.read_text().strip().splitlines()[-1] if log.exists() else "not started"
        print(f"{d.name:50s} {last}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("decks", "setup", "launch", "status"):
        sys.exit(__doc__)
    if sys.argv[1] == "decks":
        cmd_decks()
    else:
        if len(sys.argv) != 3:
            sys.exit(__doc__)
        {"setup": cmd_setup, "launch": cmd_launch, "status": cmd_status}[sys.argv[1]](sys.argv[2])
