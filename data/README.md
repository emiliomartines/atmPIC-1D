# data/

The input decks read two cross-section tables from this directory, and `analysis/turner_compare.py` and
`analysis/paper1_figs.py` read the Turner et al. benchmark results. These files are not redistributed here: the
electron table is an LXCat download marked "All rights reserved". Obtain them from their source and place them
here under the names below; `data/check_data.sh` verifies them against the SHA-256 checksums of the files used
for the paper.

| File | Content | Source |
|---|---|---|
| `turner_benchmark_he_electron_table.dat` | e–He cross sections (elastic momentum transfer, triplet and singlet excitation, ionization), LXCat Biagi-v7.1 database, BOLSIG+ format; energies in eV, cross sections in m² | electronic supplementary material of Turner et al., Phys. Plasmas 20, 013507 (2013), doi:10.1063/1.4775084; the same data are available from the Biagi-v7.1 database at https://www.lxcat.net |
| `turner_benchmark_he_ion_table.dat` | He⁺–He isotropic and backward cross sections (Phelps' fits); column 1 centre-of-mass energy [eV], columns 2–3 cross sections in 10⁻²⁰ m² | electronic supplementary material of Turner et al. (2013) |
| `turner_benchmark_results.dat` | benchmark ion and electron density profiles, cases 1–4, with standard deviations [m⁻³] versus x [m] | electronic supplementary material of Turner et al. (2013) |

The argon cross sections of the original eduPIC are built into the code and need no file.
