#!/usr/bin/env python3
"""Read, convert and compare eduPIC restart files (picdata.bin).

Formats (little endian):
  upstream eduPIC 1.0: Time (f8), cycles_done (i4), N_e (i4), x/vx/vy/vz of electrons (f8 each),
                       N_i (i4), x/vx/vy/vz of ions.
  EDUPICv2 (src/atmPIC1D.cpp, 2026-10-18): b"EDUPICv2", gas name, gap [m] (f8), Time (f8),
                       cycles_done (i4), N_e (u8), x/vx/vy/vz of electrons, number of ion species (i4),
                       then per species: name, N (u8), x/vx/vy/vz.  Strings: u4 length + bytes.
Positions in m, velocities in m/s, Time in s.

Usage:
  picdata.py info FILE
  picdata.py convert UPSTREAM_FILE OUT_FILE --gas Ar --gap 0.025 --species Ar+
  picdata.py compare FILE_A FILE_B        (exit status 0 only if bit-identical particle data)
  picdata.py add-species SRC DST NAME     (EDUPICv2: append an empty ion species block, e.g. He2+ for stage C;
                                           all other bytes copied unchanged; DST must not exist)
"""
import argparse
import os
import struct
import sys

import numpy as np

MAGIC = b"EDUPICv2"


def _arrays(buf, off, n):
    out = []
    for _ in range(4):
        out.append(np.frombuffer(buf, dtype="<f8", count=n, offset=off))
        off += 8 * n
    return out, off


def read(path):
    """Return dict: format, gas, gap, time, cycles_done, electrons=(x,vx,vy,vz), ions={name: (x,vx,vy,vz)}."""
    buf = open(path, "rb").read()
    d = {}
    if buf[:8] == MAGIC:
        d["format"] = "EDUPICv2"
        off = 8

        def rstr(off):
            (n,) = struct.unpack_from("<I", buf, off)
            return buf[off + 4: off + 4 + n].decode(), off + 4 + n

        d["gas"], off = rstr(off)
        d["gap"], d["time"] = struct.unpack_from("<dd", buf, off); off += 16
        (d["cycles_done"],) = struct.unpack_from("<i", buf, off); off += 4
        (ne,) = struct.unpack_from("<Q", buf, off); off += 8
        d["electrons"], off = _arrays(buf, off, ne)
        (ns,) = struct.unpack_from("<i", buf, off); off += 4
        d["ions"] = {}
        for _ in range(ns):
            name, off = rstr(off)
            (n,) = struct.unpack_from("<Q", buf, off); off += 8
            d["ions"][name], off = _arrays(buf, off, n)
    else:
        d["format"] = "upstream"
        d["gas"], d["gap"] = None, None
        (d["time"],) = struct.unpack_from("<d", buf, 0)
        d["cycles_done"], ne = struct.unpack_from("<ii", buf, 8)
        d["electrons"], off = _arrays(buf, 16, ne)
        (ni,) = struct.unpack_from("<i", buf, off); off += 4
        arr, off = _arrays(buf, off, ni)
        d["ions"] = {"(ions)": arr}
    if off != len(buf):
        sys.exit(f"{path}: {len(buf) - off} unexpected trailing bytes, format not recognised")
    return d


def write_v2(path, d, gas, gap, species):
    def wstr(f, s):
        b = s.encode()
        f.write(struct.pack("<I", len(b)) + b)

    ions = list(d["ions"].values())
    if len(ions) != len(species):
        sys.exit("number of --species names does not match the ion arrays")
    with open(path, "wb") as f:
        f.write(MAGIC)
        wstr(f, gas)
        f.write(struct.pack("<ddi", gap, d["time"], d["cycles_done"]))
        f.write(struct.pack("<Q", len(d["electrons"][0])))
        for a in d["electrons"]:
            f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
        f.write(struct.pack("<i", len(ions)))
        for name, arr in zip(species, ions):
            wstr(f, name)
            f.write(struct.pack("<Q", len(arr[0])))
            for a in arr:
                f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())


def compare(a, b):
    """Bit-level comparison of time, cycles and all particle arrays (species matched by order)."""
    ok = True
    msgs = []
    if a["time"] != b["time"]:
        ok = False; msgs.append(f"Time differs: {a['time']!r} vs {b['time']!r}")
    if a["cycles_done"] != b["cycles_done"]:
        ok = False; msgs.append(f"cycles_done differs: {a['cycles_done']} vs {b['cycles_done']}")
    groups = [("electrons", a["electrons"], b["electrons"])]
    ia, ib = list(a["ions"].items()), list(b["ions"].items())
    if len(ia) != len(ib):
        return False, msgs + [f"number of ion species differs: {len(ia)} vs {len(ib)}"]
    groups += [(f"ions {na}/{nb}", xa, xb) for (na, xa), (nb, xb) in zip(ia, ib)]
    for name, xa, xb in groups:
        if len(xa[0]) != len(xb[0]):
            ok = False; msgs.append(f"{name}: N differs: {len(xa[0])} vs {len(xb[0])}")
            continue
        for comp, u, v in zip(("x", "vx", "vy", "vz"), xa, xb):
            same = u.view("<u8") == v.view("<u8")
            if not same.all():
                ok = False
                msgs.append(f"{name} {comp}: {np.count_nonzero(~same)} of {len(u)} values differ, "
                            f"max |diff| = {np.max(np.abs(u - v)):.3e}")
        msgs.append(f"{name}: N = {len(xa[0])}")
    return ok, msgs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info"); s.add_argument("file")
    s = sub.add_parser("convert"); s.add_argument("src"); s.add_argument("dst")
    s.add_argument("--gas", required=True); s.add_argument("--gap", type=float, required=True)
    s.add_argument("--species", nargs="+", required=True)
    s = sub.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s = sub.add_parser("add-species"); s.add_argument("src"); s.add_argument("dst"); s.add_argument("name")
    args = p.parse_args()

    if args.cmd == "info":
        d = read(args.file)
        print(f"format {d['format']}, gas {d['gas']}, gap {d['gap']} m, time {d['time']:.6e} s, "
              f"cycles_done {d['cycles_done']}, electrons {len(d['electrons'][0])}, "
              + ", ".join(f"{k} {len(v[0])}" for k, v in d["ions"].items()))
    elif args.cmd == "convert":
        d = read(args.src)
        if d["format"] != "upstream":
            sys.exit(f"{args.src} is not an upstream-format file")
        write_v2(args.dst, d, args.gas, args.gap, args.species)
        print(f"converted {args.src} -> {args.dst}")
    elif args.cmd == "add-species":
        d = read(args.src)
        if d["format"] != "EDUPICv2":
            sys.exit(f"{args.src} is not an EDUPICv2 file")
        if args.name in d["ions"]:
            sys.exit(f"{args.src} already has species {args.name}")
        if os.path.exists(args.dst):
            sys.exit(f"{args.dst} exists; refusing to overwrite")
        names = list(d["ions"]) + [args.name]
        empty = tuple(np.zeros(0) for _ in range(4))
        d["ions"][args.name] = empty
        write_v2(args.dst, d, d["gas"], d["gap"], names)
        e = read(args.dst)                       # check: old blocks bit-identical, new block empty
        ok, _ = compare({**d, "ions": {k: v for k, v in d["ions"].items() if k != args.name}},
                        {**e, "ions": {k: v for k, v in e["ions"].items() if k != args.name}})
        if not ok or len(e["ions"][args.name][0]) != 0 or e["gas"] != d["gas"] or e["gap"] != d["gap"]:
            sys.exit("check after writing failed")
        print(f"{args.src} -> {args.dst}: species " + ", ".join(names) + f" (added {args.name}, empty)")
    else:
        ok, msgs = compare(read(args.a), read(args.b))
        for m in msgs:
            print("  " + m)
        print("  particle data: " + ("IDENTICAL" if ok else "DIFFERENT"))
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
