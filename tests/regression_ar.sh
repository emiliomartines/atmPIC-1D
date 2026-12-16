#!/usr/bin/env bash
# Ar regression test: the current src/atmPIC1D.cpp (gas = Ar, inputs/edupic_ar_ref.txt) must reproduce
# upstream eduPIC 1.0 (src/upstream/eduPIC.cpp) exactly when both use the same random seed.
#
# The upstream source is patched only to fix the seed (and, with --reserve, to pre-allocate the particle
# vectors); the patch is applied to a copy in WORKDIR. Seeding rule, same in both codes: the generator is
# seeded with SEED + cycles_done at every start.
#
# Usage: tests/regression_ar.sh WORKDIR [--reserve] [--from UPSTREAM_PICDATA]
#   case 1 (always): init cycle, 20 cycles, 3 cycles in measurement mode, from scratch
#   case 2 (--from): 2 cycles in measurement mode from an upstream restart file (e.g. a converged state)
#   --reserve: the upstream copy reserves 4e6 entries in every particle vector, so it never reallocates
# WORKDIR must not exist. Output: WORKDIR/report.txt; exit status 0 only if everything is identical.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:?usage: regression_ar.sh WORKDIR [--reserve] [--from UPSTREAM_PICDATA]}
shift
RESERVE=0
FROM=""
while [ $# -gt 0 ]; do
    case $1 in
        --reserve) RESERVE=1; shift ;;
        --from) FROM=$(realpath "$2"); shift 2 ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
done
[ -e "$WORK" ] && { echo "$WORK exists; choose a new directory"; exit 2; }
mkdir -p "$WORK/bin"
WORK=$(realpath "$WORK")
SEED=12345
REPORT=$WORK/report.txt

# --- build -------------------------------------------------------------------------------------------
g++ -O3 -std=c++17 -Wall -fopenmp -o "$WORK/bin/atmPIC1D" "$REPO/src/atmPIC1D.cpp"   # production build flags
python3 - "$REPO/src/upstream/eduPIC.cpp" "$WORK/bin/eduPIC_upstream_seeded.cpp" "$SEED" "$RESERVE" <<'EOF'
import sys
src, dst, seed, reserve = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
s = open(src).read()
def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
sub("std::mt19937 MTgen(rd());", f"std::mt19937 MTgen({seed}u);  // regression test: fixed seed")
sub("        load_particle_data();                             // read previous configuration from file\n",
    "        load_particle_data();                             // read previous configuration from file\n"
    f"        MTgen.seed({seed}u + static_cast<unsigned>(cycles_done));  // regression test\n")
if reserve:
    sub("    set_electron_cross_sections_ar();\n",
        "    for (auto *v : {&x_e,&vx_e,&vy_e,&vz_e,&x_i,&vx_i,&vy_i,&vz_i}) v->reserve(4000000);  // regression test\n"
        "    set_electron_cross_sections_ar();\n")
open(dst, "w").write(s)
EOF
g++ -O3 -std=c++17 -o "$WORK/bin/eduPIC_upstream" "$WORK/bin/eduPIC_upstream_seeded.cpp"

{
echo "Ar regression test, $(date '+%Y-%m-%d %H:%M:%S'), host $(hostname)"
echo "repo commit $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet -- src || echo ' + uncommitted changes in src/')"
echo "seed $SEED, upstream reserve = $RESERVE"
} > "$REPORT"

STATUS=0
OUTFILES="conv.dat density.dat eepf.dat ifed.dat info.txt pot_xt.dat efield_xt.dat ne_xt.dat ni_xt.dat je_xt.dat ji_xt.dat powere_xt.dat poweri_xt.dat meanee_xt.dat meanei_xt.dat ioniz_xt.dat"

compare_dirs () {   # $1 = case directory
    local c=$1 f
    for f in $OUTFILES; do
        if [ ! -e "$c/upstream/$f" ] && [ ! -e "$c/new/$f" ]; then
            echo "  $f: missing in both" >> "$REPORT"; STATUS=1
        elif cmp -s "$c/upstream/$f" "$c/new/$f"; then
            echo "  $f: identical" >> "$REPORT"
        else
            echo "  $f: DIFFERENT" >> "$REPORT"; STATUS=1
        fi
    done
    python3 "$REPO/tests/picdata.py" compare "$c/upstream/picdata.bin" "$c/new/picdata.bin" >> "$REPORT" || STATUS=1
}

setup_case () {     # $1 = case directory
    mkdir -p "$1/upstream" "$1/new"
    cp "$REPO/inputs/edupic_ar_ref.txt" "$1/new/input.txt"
    echo "seed = $SEED" >> "$1/new/input.txt"
}

run () {            # $1 = directory, $2 = binary, rest = arguments; log appended, wall time printed
    local d=$1 b=$2; shift 2
    local t0=$(date +%s.%N)
    (cd "$d" && "$b" "$@" >> run.log 2>&1)
    awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN{printf "%.1f", a-b}' 
}

# --- case 1: from scratch ----------------------------------------------------------------------------
C1=$WORK/case1
setup_case "$C1"
for args in "0" "20" "3 m"; do
    tu=$(run "$C1/upstream" "$WORK/bin/eduPIC_upstream" $args)
    tn=$(run "$C1/new" "$WORK/bin/atmPIC1D" $args)
    echo "case 1: ./atmPIC1D $args: wall time upstream $tu s, new $tn s" >> "$REPORT"
done
echo "case 1 (init + 20 + 3 m cycles from scratch):" >> "$REPORT"
compare_dirs "$C1"

# --- case 2: from a given upstream restart file ------------------------------------------------------
if [ -n "$FROM" ]; then
    C2=$WORK/case2
    setup_case "$C2"
    cp "$FROM" "$C2/upstream/picdata.bin"
    python3 "$REPO/tests/picdata.py" convert "$FROM" "$C2/new/picdata.bin" --gas Ar --gap 0.025 --species Ar+ >> "$REPORT"
    tu=$(run "$C2/upstream" "$WORK/bin/eduPIC_upstream" 2 m)
    tn=$(run "$C2/new" "$WORK/bin/atmPIC1D" 2 m)
    echo "case 2: from $FROM, ./atmPIC1D 2 m: wall time upstream $tu s, new $tn s" >> "$REPORT"
    echo "case 2:" >> "$REPORT"
    compare_dirs "$C2"
fi

[ $STATUS -eq 0 ] && echo "RESULT: PASS (all outputs identical)" >> "$REPORT" || echo "RESULT: FAIL" >> "$REPORT"
cat "$REPORT"
exit $STATUS
