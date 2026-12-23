#!/usr/bin/env python3
"""
03_regge_schur_and_gauge_fix.py
Unit-bond D4 anchor verification, F4 root-weight sum / instanton action,
and 4D D4 lattice scale invariants referenced by the companion add-ons.
"""
import itertools
import math
import numpy as np


def main():
    print("=== 03: Unit-Bond D4 Anchor & F4 Normalization Checks ===")
    # Exact unit-bond anchor
    a_eq = 1.0 / math.sqrt(2.0)
    d_nn = math.sqrt(2.0) * a_eq
    l0 = 2.0 * a_eq
    m_planck_gev = 1.22089e19
    M_UV = m_planck_gev / a_eq
    m_KK1 = (math.sqrt(3.0) / 2.0) * M_UV

    assert abs(d_nn - 1.0) < 1e-15
    assert abs(l0 - math.sqrt(2.0)) < 1e-15
    print(f"  a_eq  = {a_eq:.6f} l_P  (exact: 1/sqrt(2))")
    print(f"  d_nn  = {d_nn:.6f} l_P  (unit-bond convention)")
    print(f"  l0    = {l0:.6f} l_P  (exact: sqrt(2))")
    print(f"  M_UV  = {M_UV:.4e} GeV")
    print(f"  m_KK1 = {m_KK1:.4e} GeV")

    # F4 root system: 24 long roots (±1, ±1, 0, 0) + 24 short roots (8 axial ±1 + 16 half-integer ±1/2)
    long_roots = []
    for i, j in itertools.combinations(range(4), 2):
        for si in (-1, 1):
            for sj in (-1, 1):
                v = [0.0, 0.0, 0.0, 0.0]
                v[i], v[j] = float(si), float(sj)
                long_roots.append(v)
    short_roots = []
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            short_roots.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        short_roots.append(list(signs))

    f4_roots = np.array(long_roots + short_roots)
    assert len(long_roots) == 24 and len(short_roots) == 24 and len(f4_roots) == 48
    # Coroot-root pairing weight sum: sum_{alpha in F4} 1 = 48 -> S_inst = 2*pi*48 = 96*pi
    w_sum = len(f4_roots)
    S_inst = 2.0 * math.pi * w_sum
    print(f"  F4 roots: {len(long_roots)} long + {len(short_roots)} short = {w_sum}")
    print(f"  S_inst  = 2*pi*{w_sum} = 96*pi = {S_inst:.6f}")

    # Quick D4 Gram positivity check on 24 nearest-neighbor vectors
    d4 = np.array(long_roots)
    cov = (d4.T @ d4) / len(d4)
    evals = np.linalg.eigvalsh(cov)
    assert np.allclose(evals, 0.5)
    print(f"  D4 covariance eigenvalues: {np.round(evals, 6)} (exact isotropic 1/2)")
    print("PASS: 03_regge_schur_and_gauge_fix.py")


if __name__ == "__main__":
    main()
