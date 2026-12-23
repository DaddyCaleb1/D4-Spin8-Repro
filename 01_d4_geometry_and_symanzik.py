#!/usr/bin/env python3
"""
01_d4_geometry_and_symanzik.py
D4 root geometry, exact planar Wilson-loop counts per site,
Symanzik O(k^2), O(k^4), O(k^6) expansion in SymPy, and
honest reconciliation of the H_1 loop-normalization discrepancy.
"""
import itertools
from fractions import Fraction
import sympy as sp


def build_d4_roots():
    roots = set()
    for i, j in itertools.combinations(range(4), 2):
        for si in (-1, 1):
            for sj in (-1, 1):
                v = [0, 0, 0, 0]
                v[i] = si
                v[j] = sj
                roots.add(tuple(v))
    return sorted(roots)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def canonical_cycle(verts):
    """Canonical key for an unoriented cycle modulo translation, cyclic shift, reversal."""
    n = len(verts)
    cands = []
    for direction in (verts, verts[::-1]):
        for i in range(n):
            shifted = direction[i:] + direction[:i]
            origin = shifted[0]
            cands.append(tuple(sub(v, origin) for v in shifted))
    return min(cands)


def enumerate_planar_loops(roots):
    rset = set(roots)
    T1, S1, R1 = set(), set(), set()
    for r1 in roots:
        for r2 in roots:
            if r2 == neg(r1):
                continue
            v2 = add(r1, r2)
            if neg(v2) in rset:
                T1.add(canonical_cycle(((0, 0, 0, 0), r1, v2)))
            for r3 in roots:
                v3 = add(v2, r3)
                if v3 in ((0, 0, 0, 0), r1):
                    continue
                if neg(v3) in rset:
                    c = canonical_cycle(((0, 0, 0, 0), r1, v2, v3))
                    edges = [sub(c[(i + 1) % 4], c[i]) for i in range(4)]
                    if sp.Matrix([list(e) for e in edges]).rank() == 2:
                        dots = tuple(sorted(dot(edges[i], edges[(i + 1) % 4]) for i in range(4)))
                        if dots == (0, 0, 0, 0):
                            S1.add(c)
                        elif dots == (-1, -1, 1, 1):
                            R1.add(c)

    a2_planes = set()
    for r1 in roots:
        for r2 in roots:
            if dot(r1, r2) == 1:
                pr = tuple(sorted({r1, r2, sub(r2, r1), neg(r1), neg(r2), sub(r1, r2)}))
                a2_planes.add(pr)

    H1 = []
    for pr in sorted(a2_planes):
        r1 = pr[0]
        r2 = [r for r in pr if dot(r, r1) == 1][0]
        H1.append(canonical_cycle((r1, r2, sub(r2, r1), neg(r1), neg(r2), sub(r1, r2))))

    return sorted(T1), sorted(S1), sorted(R1), H1


def trace_expansion(loops, nvec):
    """Exact O(q^2), O(q^4), O(q^6) coeffs of Tr Pi(q*n) / |n|^{2k}."""
    n2 = sum(x * x for x in nvec)
    tr2 = Fraction(0)
    tr4 = Fraction(0)
    tr6 = Fraction(0)
    for c in loops:
        L = len(c)
        edges = [sub(c[(i + 1) % L], c[i]) for i in range(L)]
        mids = [tuple(Fraction(c[i][d] + c[(i + 1) % L][d], 2) for d in range(4)) for i in range(L)]
        for mu in range(4):
            c1 = c2 = c3 = c4 = c5 = Fraction(0)
            for m in range(L):
                e = edges[m][mu]
                if e == 0:
                    continue
                phi = sum(mids[m][d] * nvec[d] for d in range(4))
                c1 += e * phi
                c2 += e * phi**2
                c3 += e * phi**3
                c4 += e * phi**4
                c5 += e * phi**5
            tr2 += c1**2
            tr4 += -c1 * c3 / 3 + c2**2 / 4
            tr6 += c3**2 / 36 + c1 * c5 / 60 - c2 * c4 / 24
    return (
        sp.Rational(tr2) / n2,
        sp.Rational(tr4) / n2**2,
        sp.Rational(tr6) / n2**3,
    )


def main():
    roots = build_d4_roots()
    assert len(roots) == 24
    T1, S1, R1, H1 = enumerate_planar_loops(roots)
    print("=== 01: D4 Geometry & Symanzik H_1 Loop-Normalization Audit ===")
    print(f"D4 nearest-neighbor roots: {len(roots)} (unit-bond dnn = sqrt(2)*a_eq = 1.0000 l_P)")
    print(f"Planar loop translation classes per site:")
    print(f"  T1 (triangles, |S|^2=3/4):      {len(T1)}")
    print(f"  S1 (squares, |S|^2=4):          {len(S1)}")
    print(f"  R1 (60-120 rhombi, |S|^2=3):    {len(R1)}")
    print(f"  H1 (A2 hexagons, |S|^2=27):     {len(H1)}")
    print(f"  T1 + S1 + H1 = {len(T1)+len(S1)+len(H1)} (66-loop basis)")
    print(f"  T1 + S1 + R1 = {len(T1)+len(S1)+len(R1)} (98-loop basis)")

    basis = {}
    for name, loops in [("T1", T1), ("S1", S1), ("R1", R1), ("H1", H1)]:
        c1000 = trace_expansion(loops, (1, 0, 0, 0))
        c1100 = trace_expansion(loops, (1, 1, 0, 0))
        an6 = c1000[2] - c1100[2]
        basis[name] = (c1000[0], c1000[1], an6)
        print(f"  {name}: c2={c1000[0]}, c4={c1000[1]}, c6(1000)-c6(1100)={an6}")

    a, b = sp.symbols("a b")
    sol_h1 = sp.solve(
        [
            basis["T1"][1] + a * basis["S1"][1] + b * basis["H1"][1],
            basis["T1"][2] + a * basis["S1"][2] + b * basis["H1"][2],
        ],
        [a, b],
    )
    sol_r1 = sp.solve(
        [
            basis["T1"][1] + a * basis["S1"][1] + b * basis["R1"][1],
            basis["T1"][2] + a * basis["S1"][2] + b * basis["R1"][2],
        ],
        [a, b],
    )
    print("\nExact planar Wilson-loop solutions (c4_tr = 0 and c6(1000)-c6(1100) = 0):")
    print(f"  66-loop (T1, S1, H1): a = {sol_h1[a]}, b = {sol_h1[b]}")
    print(f"  98-loop (T1, S1, R1): a = {sol_r1[a]}, b = {sol_r1[b]}")

    print("\nComparison of candidate actions in the 66-loop (T1, S1, H1) planar basis:")
    candidates = [
        ("Planar (T1,S1,H1) exact", sol_h1[a], sol_h1[b], "H1"),
        ("Planar (T1,S1,R1) exact", sol_r1[a], sol_r1[b], "R1"),
        ("Manuscript Eq.(11) (66-loop eval)", sp.Rational(-22, 387), sp.Rational(-7, 774), "H1"),
        ("Manuscript Eq.(11) (98-loop eval)", sp.Rational(-22, 387), sp.Rational(-7, 774), "R1"),
        ("Script-01 raw (-41/336, -1/336)", sp.Rational(-41, 336), sp.Rational(-1, 336), "H1"),
    ]
    for label, ca, cb, xk in candidates:
        c2 = basis["T1"][0] + ca * basis["S1"][0] + cb * basis[xk][0]
        c4 = basis["T1"][1] + ca * basis["S1"][1] + cb * basis[xk][1]
        i6 = basis["T1"][2] + ca * basis["S1"][2] + cb * basis[xk][2]
        ratio = sp.simplify(ca / cb)
        print(f"  {label:36s}: c2={str(c2):8s} ({float(c2):7.4f}), c4={str(c4):8s} ({float(c4):8.5f}), I6={str(i6):10s} ({float(i6):9.6f}), a/b={ratio}")

    # Key exact audit check:
    assert basis["T1"][0] + sp.Rational(-22, 387) * basis["S1"][0] + sp.Rational(-7, 774) * basis["H1"][0] == 8
    print("\nAudit note:")
    print("  - D4_Spin8_Lattice_Revised_35pp_v2.pdf does not specify T1, S1, H1, 98, 22/387, 7/774, or 41/336.")
    print("  - D4_Chiral_Fermion_Gauge_Addon_v3.pdf Eq.(11) states T1-(22/387)S1-(7/774)H1 without a vertex list for H1.")
    print("  - In the 66-loop (T1,S1,H1) basis, (-22/387, -7/774) hits the exact integer c2 = 8, whereas neither")
    print("    (-22/387, -7/774) (a/b = 44/7) nor (-41/336, -1/336) (a/b = 41) is a simple rescaling of the other")
    print("    and neither cancels c4_tr = 0 or I6 = 0 in the unnormalized planar Wilson-loop expansion.")
    print("PASS: 01_d4_geometry_and_symanzik.py")


if __name__ == "__main__":
    main()
