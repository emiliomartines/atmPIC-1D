#!/usr/bin/env python3
"""PIC swarm runs with thermal electron targets ([P1], 2026-10-24).

12 runs, He at 1 atm, 300 K, electron_targets = thermal, collision_scheme = per_particle_screened
(the production scheme), equal_isotropic, at E/N = 1, 3, 5, 10 Td x nu_max*dt = 0.1, 0.05, 0.025.
Above 10 Td the thermal effect is <= 0.2 % (BOLSIG+), so the comparison stops there.
Same steps, electrons, blocks and measurement lengths as the 2026-10-22 grid (inputs/swarm/swarm_grid.py);
the relaxation is 20 tau_eps instead of 10 (2026-10-24: a slight transient was seen at 3-5 Td in the
MC runs with 10 tau_eps). Also prints the matching MC commands (analysis/mc_swarm.py --target-T 300).

Usage (from the repository root):
    python3 inputs/swarm/swarm_thermal.py decks          # write inputs/swarm/thermal/*.txt
    python3 inputs/swarm/swarm_thermal.py setup  DATE    # build, create runs/DATE_swarm_thermal_*
    python3 inputs/swarm/swarm_thermal.py launch DATE    # start all runs detached (user approval!)
    python3 inputs/swarm/swarm_thermal.py status DATE
    python3 inputs/swarm/swarm_thermal.py mc     DATE    # print the MC commands (not run)

Units: E/N in Td, dt in s, times in s.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swarm_grid as sg  # noqa: E402

DECK_DIR = sg.ROOT / "inputs" / "swarm" / "thermal"
EN_T = [1, 3, 5, 10]
SCHEME = "per_particle_screened"
RELAX_TAU = 20                   # relaxation in tau_eps (grid: 10)
T_GAS = 300.0                    # [K]


def runs():
    """List of (E/N, step label, seed)."""
    return [(en, x, 8000 + 100 * i + 10 * j) for i, en in enumerate(EN_T) for j, x in enumerate(sg.STEPS)]


def name(en, x):
    return f"{en}Td_x{x}_screened"


def lengths(tau):
    """(relax, measure) steps at nu_max*dt = 0.1, rounded up to multiples of 1000."""
    up = lambda n: 1000 * math.ceil(n / 1000)
    return (up(max(RELAX_TAU * tau / sg.DT_01, sg.RELAX_MIN)),
            up(max(30 * tau / sg.DT_01, sg.MEASURE_MIN)))


def deck(en, x, seed, tau):
    dt, k = sg.STEPS[x]
    relax, meas = lengths(tau)
    return f"""# PIC swarm, thermal electron targets, He at 1 atm, {T_GAS:g} K, {en} Td
# Thermal targets, Supplementary Section S2 of [P1]. Written by inputs/swarm/swarm_thermal.py.
# nu_max*dt = {x} (nu_max = {sg.NU_MAX:.10g} 1/s); tau_eps = {tau:.4g} s (BOLSIG+, 0 K);
# relax {relax * sg.DT_01:.4g} s = {relax * sg.DT_01 / tau:.1f} tau_eps, measure {meas * sg.DT_01:.4g} s = {meas * sg.DT_01 / tau:.1f} tau_eps, {sg.BLOCKS} blocks.
mode                 = swarm
gas                  = He
pressure_Pa          = 101325
T_gas_K              = {T_GAS}
swarm_EN_Td          = {en}
swarm_dt_s           = {dt:.10g}      # nu_max*dt = {sg.NU_MAX * dt:.6f}, P = 1 - exp(-nu_max dt) = {1 - math.exp(-sg.NU_MAX * dt):.5f}
swarm_n_e            = {sg.N_E}
swarm_relax_steps    = {relax * k}
swarm_measure_steps  = {meas * k}
swarm_blocks         = {sg.BLOCKS}
init_Te_K            = 11604.5       # 1 eV Maxwellian start
ionization_model     = equal_isotropic
collision_scheme     = {SCHEME}
electron_targets     = thermal       # target atom from the Maxwellian at T_gas_K
seed                 = {seed}
e_cross_sections_file        = ../../data/turner_benchmark_he_electron_table.dat   # Biagi 7.1
ion_cross_sections_file.He+  = ../../data/turner_benchmark_he_ion_table.dat        # read by set_gas; ions discarded
ion_cross_sections_unit_m2.He+ = 1e-20
ion_subcycles.He+    = 1
"""


def cmd_decks():
    tau = sg.tau_eps()
    DECK_DIR.mkdir(exist_ok=True)
    total = 0.0
    for en, x, seed in runs():
        (DECK_DIR / f"he_1atm_thermal_{name(en, x)}.txt").write_text(deck(en, x, seed, tau[en]))
        relax, meas = lengths(tau[en])
        k = sg.STEPS[x][1]
        cost = sg.N_E * k * (relax * sg.NS_RELAX + meas * sg.NS_MEASURE)
        total += cost
        print(f"{name(en, x):22s} seed {seed}  steps {relax * k:>9d} + {meas * k:>9d}  est. {cost / 60:6.1f} min")
    print(f"{len(runs())} decks in {DECK_DIR.relative_to(sg.ROOT)}; total est. {total / 3600:.1f} core-h")


def run_dirs(date):
    return [(sg.ROOT / "runs" / f"{date}_swarm_thermal_{name(en, x)}", en, x) for en, x, _ in runs()]


def cmd_setup(date):
    dirs = run_dirs(date)
    if any(d.exists() for d, *_ in dirs):
        sys.exit("some run directories exist already; nothing done")
    sg.BUILD.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(sg.CXX + ["-o", str(sg.BUILD), str(sg.SOURCE)], check=True)
    for d, en, x in dirs:
        d.mkdir(parents=True)
        shutil.copy2(sg.BUILD, d / "atmPIC1D")
        shutil.copy2(sg.SOURCE, d / "eduPIC_source.cpp")
        shutil.copy2(DECK_DIR / f"he_1atm_thermal_{name(en, x)}.txt", d / "input.txt")
        (d / "run.sh").write_text(sg.RUN_SH)
        (d / "run.sh").chmod(0o755)
    print(f"{len(dirs)} run directories created; binary {sg.BUILD.relative_to(sg.ROOT)}")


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


def cmd_mc(date):
    """MC commands with the same physical lengths per worker (relax and measure at nu_max*dt = 0.1)."""
    tau = sg.tau_eps()
    for en in EN_T:
        relax, meas = lengths(tau[en])
        print(f"python3 analysis/mc_swarm.py runs/{date}_mc_thermal_{en}Td --EN {en} --target-T {T_GAS:g} "
              f"--workers 16 --n-e {sg.N_E} --relax {relax * sg.DT_01:.4g} --measure {meas * sg.DT_01:.4g} "
              f"--seed {9000 + en}")


if __name__ == "__main__":
    cmds = {"decks": cmd_decks, "setup": cmd_setup, "launch": cmd_launch, "status": cmd_status, "mc": cmd_mc}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    if sys.argv[1] == "decks":
        cmd_decks()
    else:
        if len(sys.argv) != 3:
            sys.exit(__doc__)
        cmds[sys.argv[1]](sys.argv[2])
