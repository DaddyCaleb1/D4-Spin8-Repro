"""Exact B_5 irrep decomposition of beta_5 and refined S^4 (chi = 2) Regge Hessians.

1. Dimension check: verifies the 600-cell {3,3,5} has boundary S^3 (chi = 0),
   NOT S^4 (chi = 2).
2. Exact B_5 (order 3840) irrep decomposition of the 40x40 Hessian of beta_5
   (10 vertices, 40 edges, 80 hinges, 80 tets, 32 4-simplices, chi = 2) into
   all 6 irreducible components (1 + 4 + 5 + 5 + 10 + 15 = 40) with exact
   SymPy closed-form eigenvalues for H_flat, H_R (off-shell), and H_on (de Sitter).
3. Refined simplicial S^4 (chi = 2) triangulations via stellar subdivision of
   every 4-simplex (preserving full S_6 / B_5 symmetry with 2 edge lengths:
   l_1 = 1 on original edges, l_2 on radial spoke edges):
     - stellar(alpha_5): (N0=12, N1=45, N2=80, N3=75, N4=30, chi=2)
     - stellar(beta_5):  (N0=42, N1=200, N2=400, N3=400, N4=160, chi=2)
   Computes exact off-shell (l_2 = 1) and exact on-shell discrete de Sitter
   S^4 solutions (l_2*, Lambda*) satisfying d(S_R - Lambda* V)/dl_e = 0 for
   ALL edges simultaneously, along with full spectra and inertia.

Action convention: S_R = +sum_h A_h eps_h, S_CC = -Lambda * sum_sigma V_sigma.
Euclidean action:  I_E = -S_tot (every eigenvalue negates: n_neg <-> n_pos).
"""

from __future__ import annotations

from itertools import combinations
import math
import numpy as np
import sympy as sp


# =============================================================================
# 1. Exact B_5 irrep decomposition of beta_5 (40 x 40)
# =============================================================================

def exact_regular_4simplex_derivatives():
    """Exact SymPy derivatives at l_e = 1 for a single regular 4-simplex."""
    a, b, c = sp.symbols("a b c", positive=True)
    s_tri = (a + b + c) / 2
    A_expr = sp.sqrt(s_tri * (s_tri - a) * (s_tri - b) * (s_tri - c))
    subs_tri = {a: 1, b: 1, c: 1}
    A0 = sp.simplify(A_expr.subs(subs_tri))
    dA_in = sp.simplify(sp.diff(A_expr, a).subs(subs_tri))
    d2A_same = sp.simplify(sp.diff(A_expr, a, 2).subs(subs_tri))
    d2A_diff = sp.simplify(sp.diff(A_expr, a, b).subs(subs_tri))

    M0 = sp.zeros(6, 6)
    for k in range(1, 6):
        M0[0, k] = 1
        M0[k, 0] = 1
    for i in range(1, 6):
        for j in range(1, 6):
            if i != j:
                M0[i, j] = 1
    det0 = M0.det()
    V0 = sp.simplify(sp.sqrt(-det0 / sp.Integer(9216)))
    M0_inv = M0.inv()

    def E_mat(e):
        i, j = e
        E = sp.zeros(6, 6)
        E[i + 1, j + 1] = 1
        E[j + 1, i + 1] = 1
        return E

    def ddet_dx(e):
        return sp.simplify(det0 * (M0_inv * E_mat(e)).trace())

    def d2det_dx2(e1, e2):
        A = M0_inv * E_mat(e1)
        B = M0_inv * E_mat(e2)
        return sp.simplify(det0 * (A.trace() * B.trace() - (A * B).trace()))

    e_ref = (0, 1)
    d1_det = ddet_dx(e_ref)
    dV_x = sp.Rational(1, 2) * V0 * (d1_det / det0)
    dV = sp.simplify(2 * dV_x)

    d2V = {}
    for label, e2 in [("same", (0, 1)), ("adj", (0, 2)), ("disj", (2, 3))]:
        d2_det = d2det_dx2(e_ref, e2)
        d1_det2 = ddet_dx(e2)
        d2V_x = sp.Rational(1, 2) * V0 * (
            d2_det / det0 - sp.Rational(1, 2) * (d1_det / det0) * (d1_det2 / det0)
        )
        delta = 1 if label == "same" else 0
        d2V[label] = sp.simplify(4 * d2V_x + 2 * delta * dV_x)

    u_idx, v_idx = 4, 5
    cos_0 = sp.simplify(M0_inv[u_idx, v_idx] / sp.sqrt(M0_inv[u_idx, u_idx] * M0_inv[v_idx, v_idx]))
    sin_0 = sp.simplify(sp.sqrt(1 - cos_0 ** 2))
    theta_0 = sp.acos(cos_0)

    dtheta = {}
    for label, e in [("in_h", (0, 1)), ("bridge", (0, 3)), ("opp", (3, 4))]:
        dMinv = -M0_inv * E_mat(e) * M0_inv
        a0, b0, g0 = M0_inv[u_idx, u_idx], M0_inv[v_idx, v_idx], M0_inv[u_idx, v_idx]
        da, db, dg = dMinv[u_idx, u_idx], dMinv[v_idx, v_idx], dMinv[u_idx, v_idx]
        dcos_x = sp.simplify(
            dg / sp.sqrt(a0 * b0)
            - g0 * (da * b0 + a0 * db) / (2 * (a0 * b0) ** sp.Rational(3, 2))
        )
        dtheta[label] = sp.simplify(2 * (-dcos_x / sin_0))

    assert sp.simplify(A0 * (3 * dtheta["in_h"] + 6 * dtheta["bridge"] + dtheta["opp"])) == 0
    return {
        "A0": A0, "dA_in": dA_in, "d2A_same": d2A_same, "d2A_diff": d2A_diff,
        "V0": V0, "dV": dV, "d2V": d2V, "theta_0": theta_0, "dtheta": dtheta,
    }


def build_beta5():
    verts = list(range(10))
    valid = lambda s: len({v // 2 for v in s}) == len(s)
    edges = [c for c in combinations(verts, 2) if valid(c)]
    hinges = [c for c in combinations(verts, 3) if valid(c)]
    tets = [c for c in combinations(verts, 4) if valid(c)]
    simplices = [c for c in combinations(verts, 5) if valid(c)]
    return verts, edges, hinges, tets, simplices


def build_alpha5():
    verts = list(range(6))
    edges = list(combinations(verts, 2))
    hinges = list(combinations(verts, 3))
    tets = list(combinations(verts, 4))
    simplices = list(combinations(verts, 5))
    return verts, edges, hinges, tets, simplices


def build_beta5_irrep_vectors(edges):
    """Construct exact unnormalized integer/rational representative eigenvectors
    for each of the 6 orthogonal B_5 irreps in the 40D edge space of beta_5.

    Every edge connects two distinct axes i < j with signs (s_i, s_j) in {+1, -1}^2.
    For each pair of axes {i, j} (10 pairs), the 4 sign combinations form a 4D
    space decomposed by sign-flip parity:
      - (++, +-, -+, --):
          E_{ij}  = (+1, +1, +1, +1)  [even-even, 10D -> splits under S_5 into 1D + 4D + 5D]
          O_i{ij} = (+1, +1, -1, -1)  [odd in i, even in j, 20D -> splits into 5D + 15D]
          P_{ij}  = (+1, -1, -1, +1)  [odd in both i and j, 10D irrep!]
    """
    n_e = len(edges)
    # Map (i, j, s_i, s_j) -> edge index
    idx = {}
    for k, (u, v) in enumerate(edges):
        i, si = u // 2, (1 if u % 2 == 0 else -1)
        j, sj = v // 2, (1 if v % 2 == 0 else -1)
        idx[(i, j, si, sj)] = k

    def make_vec(fn):
        v = sp.zeros(n_e, 1)
        for (i, j, si, sj), k in idx.items():
            v[k, 0] = fn(i, j, si, sj)
        return v

    # 1D (trivial / conformal breathing): constant on all edges
    v_1 = make_vec(lambda i, j, si, sj: 1)

    # 4D (even-even, S_5 standard rep on vertex degree): sum_i c_i d_i with sum c_i = 0
    # Pick c = (1, -1, 0, 0, 0): edge gets c_i + c_j
    v_4 = make_vec(lambda i, j, si, sj: (1 if i == 0 else (-1 if i == 1 else 0)) + (1 if j == 0 else (-1 if j == 1 else 0)))

    # 5D_even (even-even, S_5 5D irrep on pairs {i,j}, orthogonal to 1D + 4D)
    # Pick weight w_{01} = 1, w_{02} = -1, w_{13} = -1, w_{23} = 1 (alternating 4-cycle!)
    def w_5e(i, j, si, sj):
        return {(0, 1): 1, (0, 2): -1, (1, 3): -1, (2, 3): 1}.get((i, j), 0)
    v_5e = make_vec(w_5e)

    # 5D_odd (odd in 1 axis, dipole mode along axis 0: +1 on +e_0, -1 on -e_0)
    v_5o = make_vec(lambda i, j, si, sj: si if i == 0 else (sj if j == 0 else 0))

    # 10D (odd in both axes, P_{01}: s_0 * s_1 on pair (0,1))
    v_10 = make_vec(lambda i, j, si, sj: si * sj if (i, j) == (0, 1) else 0)

    # 15D (odd in 1 axis, orthogonal to 5D_odd: s_0 on (0,1), -s_0 on (0,2))
    def w_15(i, j, si, sj):
        if (i, j) == (0, 1):
            return si
        if (i, j) == (0, 2):
            return -si
        return 0
    v_15 = make_vec(w_15)

    return [
        ("1D  (trivial / conf)", 1, v_1),
        ("4D  (even-even, std)", 4, v_4),
        ("5D  (even-even, quad)", 5, v_5e),
        ("5D  (odd-even, dipole)", 5, v_5o),
        ("10D (odd-odd, spin-2)", 10, v_10),
        ("15D (odd-even, TT)", 15, v_15),
    ]


def analyze_beta5_b5_irreps(geom):
    print("=" * 80)
    print("EXACT B_5 IRREP DECOMPOSITION OF beta_5 (40 x 40, chi = 2)")
    verts, edges, hinges, tets, simplices = build_beta5()
    n_e = len(edges)
    edge_idx = {e: i for i, e in enumerate(edges)}

    eps_0 = sp.simplify(2 * sp.pi - 4 * geom["theta_0"])
    M_A_same = np.zeros((n_e, n_e), dtype=int)
    M_A_diff = np.zeros((n_e, n_e), dtype=int)
    for h in hinges:
        he = [edge_idx[e] for e in combinations(h, 2)]
        for i in he:
            M_A_same[i, i] += 1
            for j in he:
                if i != j:
                    M_A_diff[i, j] += 1

    C_in = np.zeros((n_e, n_e), dtype=int)
    C_br = np.zeros((n_e, n_e), dtype=int)
    C_op = np.zeros((n_e, n_e), dtype=int)
    C_V_s = np.zeros((n_e, n_e), dtype=int)
    C_V_a = np.zeros((n_e, n_e), dtype=int)
    C_V_d = np.zeros((n_e, n_e), dtype=int)

    for s in simplices:
        s_edges = [(edge_idx[e], set(e)) for e in combinations(s, 2)]
        for i, ei in s_edges:
            for j, ej in s_edges:
                if i == j:
                    C_V_s[i, j] += 1
                elif len(ei & ej) == 1:
                    C_V_a[i, j] += 1
                else:
                    C_V_d[i, j] += 1
        for h in combinations(s, 3):
            hs = set(h)
            h_idxs = [edge_idx[e] for e in combinations(h, 2)]
            for j, ej in s_edges:
                inter = len(ej & hs)
                target = C_in if inter == 2 else (C_br if inter == 1 else C_op)
                for i in h_idxs:
                    target[i, j] += 1

    np2sp = lambda a: sp.Matrix(a.tolist())
    H_flat = -geom["dA_in"] * (
        geom["dtheta"]["in_h"] * np2sp(C_in)
        + geom["dtheta"]["bridge"] * np2sp(C_br)
        + geom["dtheta"]["opp"] * np2sp(C_op)
    )
    H_curv = eps_0 * (geom["d2A_same"] * np2sp(M_A_same) + geom["d2A_diff"] * np2sp(M_A_diff))
    H_V = (
        geom["d2V"]["same"] * np2sp(C_V_s)
        + geom["d2V"]["adj"] * np2sp(C_V_a)
        + geom["d2V"]["disj"] * np2sp(C_V_d)
    )
    S_R_0 = sp.simplify(len(hinges) * geom["A0"] * eps_0)
    V_0 = sp.simplify(len(simplices) * geom["V0"])
    Lambda_star = sp.simplify((2 * S_R_0) / (4 * V_0))
    H_R = H_flat + H_curv
    H_on = H_R - Lambda_star * H_V

    reps = build_beta5_irrep_vectors(edges)
    # Verify orthogonality of representative vectors
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            dot = (reps[a][2].T * reps[b][2])[0, 0]
            assert dot == 0, f"Non-orthogonal reps {a}, {b}: {dot}"

    for op_name, M in [("H_flat (Schlafli)", H_flat), ("H_R (off-shell)", H_R), ("H_on (on-shell)", H_on)]:
        print(f"\n--- {op_name} ---")
        for rname, mult, v in reps:
            Mv = M * v
            # Exact eigenvalue via first nonzero component
            nz = next(k for k in range(n_e) if v[k, 0] != 0)
            lam = sp.simplify(Mv[nz, 0] / v[nz, 0])
            # Verify EXACT eigenvector relation M*v == lam*v for ALL 40 components!
            diff = Mv - lam * v
            assert all(sp.simplify(diff[k, 0]) == 0 for k in range(n_e)), f"Not eigenvector: {rname}"
            print(f"  {rname:22s}  mult={mult:2d}  lam(S)={str(lam):55s}  = {float(lam.evalf(12)):+12.8f}  (I_E={-float(lam.evalf(12)):+12.8f})")


# =============================================================================
# 2. Refined S^4 triangulations via stellar subdivision of 4-simplices
# =============================================================================

def stellar_subdivide_4d(verts, simplices):
    """Stellarly subdivide every 4-simplex by inserting 1 center vertex per 4-simplex.

    Each original 4-simplex s splits into 5 new 4-simplices obtained by replacing
    one vertex of s with its new center vertex c_s.
    Returns (new_verts, new_edges, new_hinges, new_tets, new_simplices, is_orig_edge).
    """
    n_orig = len(verts)
    new_verts = list(verts) + list(range(n_orig, n_orig + len(simplices)))
    new_simplices = []
    for k, s in enumerate(simplices):
        c = n_orig + k
        for r in range(5):
            sub = tuple(sorted(s[:r] + s[r + 1:] + (c,)))
            new_simplices.append(sub)

    edge_set, hinge_set, tet_set = set(), set(), set()
    for s in new_simplices:
        edge_set.update(combinations(s, 2))
        hinge_set.update(combinations(s, 3))
        tet_set.update(combinations(s, 4))

    new_edges = sorted(edge_set)
    new_hinges = sorted(hinge_set)
    new_tets = sorted(tet_set)
    is_orig_edge = np.array([e[0] < n_orig and e[1] < n_orig for e in new_edges], dtype=bool)
    return new_verts, new_edges, new_hinges, new_tets, new_simplices, is_orig_edge


# Fast numerical geometry engine for arbitrary edge lengths (for exact Hessians
# of stellar subdivisions with 2 edge lengths l_1 = 1, l_2 = r).

def cm_volume_and_dihedrals(l_vec):
    """Given 10 edge lengths of a 4-simplex ordered by combinations(range(5), 2),
    return (V, theta_array[10]) where theta_array[k] is opposite edge k."""
    edges_5 = list(combinations(range(5), 2))
    M = np.ones((6, 6), dtype=np.float64)
    np.fill_diagonal(M, 0.0)
    for k, (i, j) in enumerate(edges_5):
        sq = l_vec[k] * l_vec[k]
        M[i + 1, j + 1] = sq
        M[j + 1, i + 1] = sq
    det = np.linalg.det(M)
    if det >= 0:
        raise ValueError(f"Non-Euclidean 4-simplex: det(CM) = {det:.3e} >= 0")
    V = math.sqrt(-det / 9216.0)
    Minv = np.linalg.inv(M)
    thetas = np.empty(10, dtype=np.float64)
    for k, (u, v) in enumerate(edges_5):
        c = Minv[u + 1, v + 1] / math.sqrt(Minv[u + 1, u + 1] * Minv[v + 1, v + 1])
        c = max(-1.0, min(1.0, c))
        thetas[k] = math.acos(c)
    return V, thetas


def tri_area(a, b, c):
    s = 0.5 * (a + b + c)
    return math.sqrt(max(0.0, s * (s - a) * (s - b) * (s - c)))


def tri_area_derivs(l3):
    """Exact analytical 1st and 2nd derivatives of triangle area A(l0, l1, l2)."""
    a, b, c = l3
    A = tri_area(a, b, c)
    # Using Heron: 16 A^2 = 2(a^2 b^2 + b^2 c^2 + c^2 a^2) - (a^4 + b^4 + c^4) = P
    # Use central finite diff with step 1e-6? Better: exact via algebraic derivative!
    a2, b2, c2 = a * a, b * b, c * c
    x = np.array([a2, b2, c2])
    # dP/dx_i = 2(sum x - 2 x_i)
    P = 16.0 * A * A
    s_x = a2 + b2 + c2
    dP_dx = 2.0 * (s_x - 2.0 * x)
    # d^2 P / (dx_i dx_j) = 2 for i != j, -2 for i == j
    d2P_dx2 = np.full((3, 3), 2.0)
    np.fill_diagonal(d2P_dx2, -2.0)
    # A = sqrt(P) / 4
    dA_dx = dP_dx / (32.0 * A)
    d2A_dx2 = d2P_dx2 / (32.0 * A) - np.outer(dP_dx, dP_dx) / (64.0 * A * P)
    # Convert to l derivatives
    dA_dl = 2.0 * l3 * dA_dx
    d2A_dl2 = 4.0 * np.outer(l3, l3) * d2A_dx2 + 2.0 * np.diag(dA_dx)
    return A, dA_dl, d2A_dl2


def simplex_derivs(l10):
    """Exact analytical (via matrix calculus on CM matrix) V, dV, d2V, theta, dtheta."""
    edges_5 = list(combinations(range(5), 2))
    M = np.ones((6, 6), dtype=np.float64)
    np.fill_diagonal(M, 0.0)
    for k, (i, j) in enumerate(edges_5):
        sq = l10[k] * l10[k]
        M[i + 1, j + 1] = sq
        M[j + 1, i + 1] = sq
    det = np.linalg.det(M)
    if det >= 0:
        raise ValueError(f"Degenerate/non-Euclidean 4-simplex: det(CM)={det:.3e}")
    V = math.sqrt(-det / 9216.0)
    Minv = np.linalg.inv(M)

    # Precompute B_k = Minv @ E_k for k=0..9
    B = np.empty((10, 6, 6), dtype=np.float64)
    trB = np.empty(10, dtype=np.float64)
    for k, (i, j) in enumerate(edges_5):
        # E_k has 1 at (i+1, j+1) and (j+1, i+1)
        Bk = np.zeros((6, 6), dtype=np.float64)
        Bk[:, j + 1] = Minv[:, i + 1]
        Bk[:, i + 1] += Minv[:, j + 1]
        B[k] = Bk
        trB[k] = 2.0 * Minv[i + 1, j + 1]

    # Volume derivatives wrt x_k = l_k^2
    # dV/dx_k = (1/2) V trB[k]
    dV_dx = 0.5 * V * trB
    # d^2V/(dx_i dx_j) = (1/2) V [0.5 trB_i trB_j - tr(B_i B_j)]
    trBB = np.einsum("iab,jba->ij", B, B)
    d2V_dx2 = 0.5 * V * (0.5 * np.outer(trB, trB) - trBB)
    dV_dl = 2.0 * l10 * dV_dx
    d2V_dl2 = 4.0 * np.outer(l10, l10) * d2V_dx2 + 2.0 * np.diag(dV_dx)

    # Dihedral angles and first derivatives wrt l_k
    # c_h = Minv[u, v] / sqrt(Minv[u, u] * Minv[v, v])
    # dMinv/dx_k = -B_k @ Minv
    dMinv = -np.einsum("kab,bc->kac", B, Minv)
    thetas = np.empty(10, dtype=np.float64)
    dtheta_dl = np.empty((10, 10), dtype=np.float64)
    for h_idx, (u, v) in enumerate(edges_5):
        uu, vv = u + 1, v + 1
        a0, b0, g0 = Minv[uu, uu], Minv[vv, vv], Minv[uu, vv]
        denom = math.sqrt(a0 * b0)
        c = max(-1.0, min(1.0, g0 / denom))
        s = math.sqrt(max(0.0, 1.0 - c * c))
        thetas[h_idx] = math.acos(c)
        da = dMinv[:, uu, uu]
        db = dMinv[:, vv, vv]
        dg = dMinv[:, uu, vv]
        dcos_dx = dg / denom - g0 * (da * b0 + a0 * db) / (2.0 * denom * a0 * b0)
        dtheta_dl[h_idx] = 2.0 * l10 * (-dcos_dx / s)

    return V, dV_dl, d2V_dl2, thetas, dtheta_dl


def assemble_complex_regge(edges, hinges, simplices, l_edges):
    """Assemble full Regge action, deficit angles, gradient, H_flat, H_curv, H_V."""
    n_e = len(edges)
    edge_idx = {e: i for i, e in enumerate(edges)}
    hinge_idx = {h: i for i, h in enumerate(hinges)}
    edges_5 = list(combinations(range(5), 2))
    # Map local opposite edge index -> local hinge (3 vertices)
    local_hinges = [tuple(v for v in range(5) if v not in opp) for opp in edges_5]

    eps = np.full(len(hinges), 2.0 * math.pi, dtype=np.float64)
    A = np.zeros(len(hinges), dtype=np.float64)
    dA_list = []
    d2A_list = []
    h_edge_idxs = []
    for h in hinges:
        he = [edge_idx[e] for e in combinations(h, 2)]
        h_edge_idxs.append(he)
        a_h, da_h, d2a_h = tri_area_derivs(l_edges[he])
        A[hinge_idx[h]] = a_h
        dA_list.append(da_h)
        d2A_list.append(d2a_h)

    V_tot = 0.0
    grad_V = np.zeros(n_e, dtype=np.float64)
    H_V = np.zeros((n_e, n_e), dtype=np.float64)
    H_flat = np.zeros((n_e, n_e), dtype=np.float64)

    for s in simplices:
        se = [edge_idx[(s[i], s[j])] for i, j in edges_5]
        V_s, dV_s, d2V_s, th_s, dth_s = simplex_derivs(l_edges[se])
        V_tot += V_s
        grad_V[se] += dV_s
        H_V[np.ix_(se, se)] += d2V_s

        for h_loc in range(10):
            hg = tuple(s[v] for v in local_hinges[h_loc])
            hi = hinge_idx[hg]
            eps[hi] -= th_s[h_loc]
            he = h_edge_idxs[hi]
            da_h = dA_list[hi]
            # H_flat[i, j] -= (dA_h/dl_i) * (dtheta_{h,s}/dl_j)
            H_flat[np.ix_(he, se)] -= np.outer(da_h, dth_s[h_loc])

    H_curv = np.zeros((n_e, n_e), dtype=np.float64)
    grad_SR = np.zeros(n_e, dtype=np.float64)
    for hi, he in enumerate(h_edge_idxs):
        grad_SR[he] += dA_list[hi] * eps[hi]
        H_curv[np.ix_(he, he)] += d2A_list[hi] * eps[hi]

    S_R = float(np.dot(A, eps))
    H_R = H_flat + H_curv
    return {
        "S_R": S_R, "V_tot": V_tot, "eps": eps, "A": A,
        "grad_SR": grad_SR, "grad_V": grad_V,
        "H_flat": H_flat, "H_curv": H_curv, "H_R": H_R, "H_V": H_V,
    }


def solve_stellar_onshell(edges, hinges, simplices, is_orig_edge, r_init=0.80):
    """Find exact (l_2*, Lambda*) solving d(S_R - Lambda* V)/dl_e = 0 for ALL edges
    simultaneously (with l_1 = 1 fixed by overall scale invariance).

    Because all original edges are equivalent and all spoke edges are equivalent,
    there are exactly 2 equations in 2 unknowns (r = l_2, Lambda):
      g_1(r) / v_1(r) == Lambda == g_2(r) / v_2(r)
    => f(r) = g_1(r)/v_1(r) - g_2(r)/v_2(r) = 0.
    """
    i1 = int(np.argmax(is_orig_edge))
    i2 = int(np.argmax(~is_orig_edge))

    def residual(r):
        l_e = np.where(is_orig_edge, 1.0, r)
        res = assemble_complex_regge(edges, hinges, simplices, l_e)
        L1 = res["grad_SR"][i1] / res["grad_V"][i1]
        L2 = res["grad_SR"][i2] / res["grad_V"][i2]
        return L1 - L2, 0.5 * (L1 + L2)

    # Scan admissible range r > sqrt(2/5) = 0.6324555... (flatness threshold of 4-simplex)
    r_grid = np.linspace(0.65, 1.80, 116)
    vals = []
    for r in r_grid:
        try:
            f, _ = residual(r)
            vals.append((r, f))
        except ValueError:
            pass
    brackets = []
    for k in range(len(vals) - 1):
        r0, f0 = vals[k]
        r1, f1 = vals[k + 1]
        if f0 * f1 <= 0:
            brackets.append((r0, r1))
    if not brackets:
        return None

    # Refine first bracket by bisection to 1e-14
    a, b = brackets[0]
    fa, _ = residual(a)
    for _ in range(60):
        m = 0.5 * (a + b)
        fm, Lam = residual(m)
        if abs(fm) < 1e-13 or (b - a) < 1e-14:
            return m, Lam
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5 * (a + b), Lam


def summarize_spectrum(label, M, u_conf, dip_basis, tol=1e-7):
    evals, evecs = np.linalg.eigh(M)
    n_neg = int(np.sum(evals < -tol))
    n_zero = int(np.sum(np.abs(evals) <= tol))
    n_pos = int(np.sum(evals > tol))
    print(f"  {label:24s}  S:({n_neg:3d}, {n_zero:2d}, {n_pos:3d})  I_E:({n_pos:3d}, {n_zero:2d}, {n_neg:3d})  "
          f"min(I_E)={-evals[-1]:+10.5f}  max(I_E)={-evals[0]:+10.5f}  conf_E={-float(u_conf @ M @ u_conf):+10.5f}")
    return (n_neg, n_zero, n_pos), (n_pos, n_zero, n_neg)


def analyze_stellar(name, base_fn):
    print("=" * 80)
    print(f"REFINED S^4 TRIANGULATION: {name}")
    v0, e0, h0, t0, s0 = base_fn()
    verts, edges, hinges, tets, simplices, is_orig = stellar_subdivide_4d(v0, s0)
    chi = len(verts) - len(edges) + len(hinges) - len(tets) + len(simplices)
    print(f"f-vector: ({len(verts)}, {len(edges)}, {len(hinges)}, {len(tets)}, {len(simplices)})  chi = {chi}")
    print(f"Edges: {int(is_orig.sum())} original (l_1=1), {int((~is_orig).sum())} radial spokes (l_2)")
    assert chi == 2

    # Conformal and dipole subspaces
    n_v, n_e = len(verts), len(edges)
    u_conf = np.ones(n_e) / math.sqrt(n_e)
    D = np.zeros((n_e, n_v))
    for i, e in enumerate(edges):
        for v in e:
            D[i, v] = 1.0
    D_c = D - np.outer(u_conf, u_conf @ D)
    U, s, _ = np.linalg.svd(D_c, full_matrices=False)
    dip_basis = U[:, s > 1e-10]

    # 1. Off-shell equilateral point l_1 = l_2 = 1.0
    l_eq = np.ones(n_e)
    res_eq = assemble_complex_regge(edges, hinges, simplices, l_eq)
    sym_err = float(np.max(np.abs(res_eq["H_flat"] - res_eq["H_flat"].T)))
    eps_u = np.unique(np.round(res_eq["eps"], 10))
    print(f"\n[A] Off-shell equilateral (l_1 = l_2 = 1.0):")
    print(f"  Symmetry max |H_flat - H_flat^T| = {sym_err:.3e}")
    print(f"  Distinct deficit angles (rad): {eps_u.tolist()}")
    print(f"  S_R = {res_eq['S_R']:.12f}  V_tot = {res_eq['V_tot']:.12f}")
    summarize_spectrum("H_flat (Schlafli)", res_eq["H_flat"], u_conf, dip_basis)
    summarize_spectrum("H_R (off-shell)", res_eq["H_R"], u_conf, dip_basis)

    # 2. Exact on-shell discrete de Sitter S^4 solution (l_1 = 1, l_2 = r*, Lambda = Lambda*)
    sol = solve_stellar_onshell(edges, hinges, simplices, is_orig)
    if sol is None:
        print("\n[B] No uniform on-shell (l_2*, Lambda*) root found in r in [0.65, 1.80].")
    else:
        r_star, Lam_star = sol
        l_on = np.where(is_orig, 1.0, r_star)
        res_on = assemble_complex_regge(edges, hinges, simplices, l_on)
        grad_tot = res_on["grad_SR"] - Lam_star * res_on["grad_V"]
        H_on = res_on["H_R"] - Lam_star * res_on["H_V"]
        eps_u_on = np.unique(np.round(res_on["eps"], 10))
        print(f"\n[B] EXACT ON-SHELL discrete de Sitter S^4:")
        print(f"  l_2* = {r_star:.14f}  Lambda* = {Lam_star:.14f}")
        print(f"  max |d(S_R - Lambda* V)/dl_e| = {float(np.max(np.abs(grad_tot))):.3e}")
        print(f"  Distinct deficit angles (rad): {eps_u_on.tolist()}")
        print(f"  S_R = {res_on['S_R']:.12f}  V_tot = {res_on['V_tot']:.12f}")
        summarize_spectrum("H_flat (at l_2*)", res_on["H_flat"], u_conf, dip_basis)
        summarize_spectrum("H_R (at l_2*)", res_on["H_R"], u_conf, dip_basis)
        summarize_spectrum("H_on (S_R - Lam* V)", H_on, u_conf, dip_basis)


def main():
    print("GEOMETRY CHECK: 600-cell {3,3,5} vs 5-polytopes")
    chi_600 = 120 - 720 + 1200 - 600
    print(f"  600-cell {{3,3,5}}: f-vector = (120, 720, 1200, 600) -> 3-manifold boundary S^3 (chi = {chi_600}), NOT S^4!")
    print(f"  Only 3 regular convex 5-polytopes exist (boundary S^4, chi = 2): alpha_5, beta_5, gamma_5 (cubic).")
    print()

    geom = exact_regular_4simplex_derivatives()
    analyze_beta5_b5_irreps(geom)
    print()
    analyze_stellar("stellar(alpha_5)", build_alpha5)
    print()
    analyze_stellar("stellar(beta_5)", build_beta5)


if __name__ == "__main__":
    main()
