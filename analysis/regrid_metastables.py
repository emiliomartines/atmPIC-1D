#!/usr/bin/env python3
"""Refine metastables.bin (format EDUPICm1, src/atmPIC1D.cpp meta_save_state) from n_grid N to 2N-1 points.

Usage:
    python3 analysis/regrid_metastables.py IN.bin OUT.bin

Written 2026-11-02 for the 801 -> 1601 resolution test from cycle 76 of runs/2026-11-02_prod_v1.
Layout: magic[8] 'EDUPICm1', int32 n_grid, int32 cycles_done, n(He*)[n_grid], n(He2*)[n_grid] (doubles, m^-3,
nodal), pooling carries [3 channels][2 products][n_grid] (fractional superparticle counts per cell, in [0, 1)),
SEE carries [2] (per grid, not per cell), cycle-start inventories inv0[2] [m^-2].

Densities: linear interpolation to the midpoints (old nodes kept). The trapezoidal inventory
sum_i V_i n_i (V = dx, dx/2 at the ends, as meta_volume) is then unchanged exactly.
Pooling carries: the pending fraction of each old cell is shared among the new cells it covers, so the total
pending per channel/product is conserved (new node 2i gets c_i/2, new midpoint 2i+1 gets (c_i + c_{i+1})/4;
the ends get c_0/2 + c_1/4 ... see code; the totals are checked and printed). Values stay in [0, 1).
SEE carries and inv0 are grid-independent and copied. cycles_done is copied (it must match picdata.bin).
"""
import struct
import sys

import numpy as np

MAGIC = b"EDUPICm1"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, "rb").read()
    assert raw[:8] == MAGIC, "wrong format"
    ng, cd = struct.unpack("<ii", raw[8:16])
    a = np.frombuffer(raw[16:], dtype="<f8")
    expect = 2 * ng + 6 * ng + 2 + 2
    assert a.size == expect, f"size {a.size} doubles, expected {expect}"
    n = a[:2 * ng].reshape(2, ng)
    carry = a[2 * ng:8 * ng].reshape(6, ng)
    see, inv0 = a[8 * ng:8 * ng + 2], a[8 * ng + 2:]

    m = 2 * ng - 1
    n2 = np.empty((2, m))
    n2[:, 0::2] = n
    n2[:, 1::2] = 0.5 * (n[:, :-1] + n[:, 1:])

    # carry: old cell i spans [x_i - dx/2, x_i + dx/2] (half at the ends); new cells have width dx/2 (dx/4 at ends).
    # Old interior cell i covers new node 2i (width dx/2) fully and half of each neighbouring midpoint cell 2i +- 1.
    # Share: 1/2 to node 2i, 1/4 to each of 2i-1, 2i+1. End cell 0 (width dx/2): node 0 (dx/4) and half of cell 1
    # (dx/4): 1/2 each. Same at the far end.
    c2 = np.zeros((6, m))
    w_node = np.full(ng, 0.5); w_side = np.full(ng, 0.25)
    w_node[0] = w_node[-1] = 0.5; 
    c2[:, 0::2] += w_node * carry
    side = carry * w_side
    side[:, 0] = 0.5 * carry[:, 0]; side[:, -1] = 0.5 * carry[:, -1]
    c2[:, 1::2] += side[:, :-1]          # right half of old cell i -> midpoint 2i+1
    c2[:, 1::2] += side[:, 1:]           # left half of old cell i+1 -> midpoint 2i+1
    dxo = 1.0 / (ng - 1); dxn = 1.0 / (m - 1)   # in units of the gap
    vol = lambda k, dx: np.where((np.arange(k) == 0) | (np.arange(k) == k - 1), 0.5 * dx, dx)
    for s, name in enumerate(("He*", "He2*")):
        i0, i1 = np.sum(vol(ng, dxo) * n[s]), np.sum(vol(m, dxn) * n2[s])
        print(f"{name}: inventory/gap {i0:.12e} -> {i1:.12e} m^-3 (rel {(i1 - i0) / i0:+.1e})")
    print(f"pooling carries: total {carry.sum():.6f} -> {c2.sum():.6f}, max {carry.max():.4f} -> {c2.max():.4f}")
    assert c2.max() < 1.0 and c2.min() >= 0.0
    with open(dst, "wb") as f:
        f.write(MAGIC); f.write(struct.pack("<ii", m, cd))
        f.write(np.concatenate([n2.ravel(), c2.ravel(), see, inv0]).astype("<f8").tobytes())
    print(f"wrote {dst}: n_grid {ng} -> {m}, cycles_done {cd}")


if __name__ == "__main__":
    main()
