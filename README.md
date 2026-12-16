# atmPIC-1D

atmPIC-1D is a one-dimensional (1d3v) electrostatic particle-in-cell/Monte Carlo collisions (PIC/MCC) code for
radio-frequency discharges in helium at atmospheric pressure. It extends the C++ version of eduPIC 1.0
(Z. Donkó et al., Plasma Sources Sci. Technol. 30, 095017, 2021, doi:10.1088/1361-6595/ac0b55) with run-time
input, several ion species (He⁺, He₂⁺ with three-body conversion), He₂⁺ volume recombination, a fluid model of
the He* and He₂* metastables coupled to the particles, grid electrodes with ion- and metastable-induced
secondary emission, an ideal RF current drive, null-collision and screened collision schemes, and an OpenMP
parallelization whose output is identical, bit for bit, for any number of threads (counter-based Philox
random numbers and fixed-point charge deposition). With the argon parameters of eduPIC and the same seed it
reproduces the original code exactly (`tests/regression_ar.sh`).

The code, its verification and the discharge computed with it are described in

> E. Martines, *A Parallel 1D PIC/MCC Code for Radio-Frequency Helium Discharges at Atmospheric Pressure*, Plasma (MDPI), submitted (2026).

Comments in the sources refer to this paper as [P1], with its section numbers. Release v1.0 is the version
used for the paper. The source file and the binary carry the name atmPIC1D; output files and restart-file
format tags keep the names of eduPIC (`info.txt`, `EDUPICv2`), so that the argon output can be compared
byte for byte with the original code.

## Contents

| Path | Content |
|---|---|
| `src/atmPIC1D.cpp` | the code (single file, C++17, SI units); the header lists the changes with respect to eduPIC 1.0 (GPL v3 §5a) |
| `src/upstream/eduPIC.cpp` | eduPIC 1.0, unmodified (github.com/donkozoltan/eduPIC, commit 3205072, SHA-256 `ff339feebe0b5732e926e8d3f9c144573828b6a2202d43ed9247f1e1f579c907`) |
| `inputs/` | input decks: argon reference case (`edupic_ar_ref.txt`), Turner et al. 2013 benchmark cases 1–4, helium swarm decks (`swarm/`), and the atmospheric-pressure discharge of [P1] Section 3.3 (`he_1atm_j980_1601.txt`) |
| `tests/` | argon regression against upstream eduPIC, cross-section check, recombination tests R1 and R2, restart-file reader |
| `analysis/` | post-processing: benchmark comparisons, independent Monte Carlo swarm code, metastable steady-state solver used for the spin-up, figure scripts of [P1] |
| `data/` | place for the cross-section and benchmark tables, which are not redistributed (see `data/README.md`) |

## Build

    mkdir -p build && g++ -O3 -std=c++17 -Wall -fopenmp -o build/atmPIC1D src/atmPIC1D.cpp

Tested with GCC 14.2 on Debian 13. `-fopenmp` matters only with `rng = philox` in the input deck (thread count
from `OMP_NUM_THREADS`); with the default `rng = mt19937` the code runs serially, as eduPIC does.

## Run

The code reads `input.txt` from the current directory and writes its output there. In a run directory:

    ./atmPIC1D 0        # initialization cycle
    ./atmPIC1D N        # N further RF cycles (restart from picdata.bin)
    ./atmPIC1D N m      # N cycles in measurement mode (diagnostics: info.txt, *_xt.dat, eepf.dat, ...)
    ./atmPIC1D cs       # write the cross-section tables to cross_sections.dat and stop
    ./atmPIC1D swarm    # electron swarm in a uniform field (decks with mode = swarm)

Keys of the input deck carry their units in the name (for example `gap_m`, `frequency_Hz`); keys that are absent
take the eduPIC defaults, and all new physics is off unless switched on.

## Quick start: Turner et al. 2013, case 1

    bash data/check_data.sh                     # after placing the tables in data/ (see data/README.md)
    mkdir -p runs/turner1 && cd runs/turner1
    cp ../../inputs/turner2013_case1.txt input.txt
    ../../build/atmPIC1D 0 && ../../build/atmPIC1D 1247 && ../../build/atmPIC1D 32 m
    python3 ../../analysis/turner_compare.py . --case 1

The decks give the table paths relative to a run directory two levels below the repository root, as above.

## Tests

    tests/regression_ar.sh /path/to/new/workdir --reserve   # atmPIC1D versus upstream eduPIC 1.0, argon, same seed

The report (`report.txt` in the work directory) lists every output file as identical or different; the exit
status is 0 only if all are identical. `--reserve` pre-allocates the particle vectors of the upstream copy:
upstream eduPIC 1.0 keeps a reference to an electron's velocity across an ionization event, which becomes
invalid when the vector is reallocated (fixed in atmPIC-1D), so without pre-allocation the two codes
diverge after the first reallocation.

The analysis scripts need Python 3 with NumPy and Matplotlib (`environment.yml`).

## Licence and credit

GNU General Public License v3 (`LICENSE`), as eduPIC, of which atmPIC-1D is a derivative work. Please cite the
eduPIC paper above together with [P1] when using the code.
