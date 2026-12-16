#!/usr/bin/env bash
# Verify the externally obtained data files against the checksums of the files used for the paper.
cd "$(dirname "$0")" && sha256sum -c <<'SUMS'
2b54247d52389f0777076949a6b2e1f0d0eed1c738ee22d2a43b5249a9567e39  turner_benchmark_he_electron_table.dat
9f07c77862cc675af25530697a1c33b06c19c0a949a4e886c15107e8c56c4d92  turner_benchmark_he_ion_table.dat
60069168c0be535c176d617219be74a31ab4b6d1d0ec60668bee91eadef992de  turner_benchmark_results.dat
SUMS
