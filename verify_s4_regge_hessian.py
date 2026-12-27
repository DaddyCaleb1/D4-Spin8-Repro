"""Exact Regge action Hessian, deficit angles, zero modes, and inertia on S^4.

Computes exact SymPy rational/algebraic quantities and high-precision numerical
verification for the two maximally symmetric regular triangulations of S^4
(Euler characteristic chi = 2):

  1. alpha_5: boundary of the regular 5-simplex
     (N0=6, N1=15, N2=20, N3=15, N4=6, chi=2)
  2. beta_5:  boundary of the regular 5-orthoplex / 5-cross-polytope
     (N0=10, N1=40, N2=80, N3=80, N4=32, chi=2)

Action convention (matching Lorentzian/Regge convention S_R = +sum_h A_h eps_h):
  S_R(l)  = sum_{h in H} A_h(l) * eps_h(l)
  eps_h   = 2*pi - sum_{sigma supset h} theta_{h, sigma}(l)
  S_CC(l) = -Lambda * sum_{sigma in Sigma} V_sigma(l)
  S_tot   = S_R + S_CC

For the Euclidean action I_E = -S_R + Lambda * sum V_sigma = -S_tot, every
eigenvalue simply negates (n_neg <-> n_pos).

All geometric derivatives for a regular 4-simplex at unit edge lengths l_e = 1
are computed symbolically via exact Cayley-Menger determinants (zero floating-
point approximation in the building blocks).
"""

from __future__ import annotations

from itertools import combinations
import math
import numpy as np
import sympy as sp


# =============================================================================
# 1. Exact single-simplex geometry via Cayley-Menger determinants
# =============================================================================

def exact_regular_4simplex_derivatives():
    """Return exact symbolic derivatives at l_e = 1 for a single regular 4-simplex.

    Vertices are labeled 0, 1, 2, 3, 4. Edges are the 10 pairs (i, j), i < j.
    Because of S_5 symmetry, all derivatives depend only on the edge-pair
    incidence relation:
      - Triangle area A_h (3 edges):
          * dA / dl_e          for e in h
          * d^2A / (dl_i dl_j) for i == j in h, or i != j both in h
      - 4-simplex volume V_sigma (10 edges):
          * dV / dl_e
          * d^2V / (dl_i dl_j) for:
              'same'    : i == j
              'adj'     : |i cap j| == 1 (share 1 vertex)
              'disj'    : |i cap j| == 0 (disjoint / opposite edges)
      - Dihedral angle theta_{h, sigma} at hinge h = (0,1,2) opposite edge o = (3,4):
          * theta_0 = arccos(1/4)
          * dtheta / dl_e for 3 edge classes relative to h = {0,1,2} and o = {3,4}:
              'in_h'    : e subset h   (3 edges: 01, 02, 12)
              'bridge'  : |e cap h|=1  (6 edges: 03, 04, 13, 14, 23, 24)
              'opp'     : e == o       (1 edge:  34)

    Exact Gram-matrix formula for dihedral angle in a 4-simplex:
      If h is opposite vertices (u, v), let M be the Cayley-Menger matrix
      with rows/cols (border, 0, 1, 2, 3, 4) and off-diagonal entries l_{ij}^2.
      By Jacobi's theorem, the cosine of the interior dihedral angle between the
      two tetrahedra T_u (missing u) and T_v (missing v) meeting at h is:
          cos(theta_{uv}) = -C_{uv} / sqrt(C_{uu} * C_{vv})
      where C_{ab} is the (a, b) cofactor of the Cayley-Menger matrix M.
    """
    # --- Triangle area A(a, b, c) ---
    a, b, c = sp.symbols("a b c", positive=True)
    s_tri = (a + b + c) / 2
    A_expr = sp.sqrt(s_tri * (s_tri - a) * (s_tri - b) * (s_tri - c))
    subs_tri = {a: sp.Integer(1), b: sp.Integer(1), c: sp.Integer(1)}

    A0 = sp.simplify(A_expr.subs(subs_tri))
    dA_in = sp.simplify(sp.diff(A_expr, a).subs(subs_tri))
    d2A_same = sp.simplify(sp.diff(A_expr, a, 2).subs(subs_tri))
    d2A_diff = sp.simplify(sp.diff(A_expr, a, b).subs(subs_tri))

    # --- 4-simplex Cayley-Menger matrix ---
    edges = list(combinations(range(5), 2))
    l_syms = {e: sp.Symbol(f"l_{e[0]}{e[1]}", positive=True) for e in edges}

    M = sp.zeros(6, 6)
    for k in range(1, 6):
        M[0, k] = 1
        M[k, 0] = 1
    for i in range(5):
        for j in range(i + 1, 5):
            sq = l_syms[(i, j)] ** 2
            M[i + 1, j + 1] = sq
            M[j + 1, i + 1] = sq

    subs_one = {v: sp.Integer(1) for v in l_syms.values()}
    x_map = {e: sp.Symbol(f"x_{e[0]}{e[1]}", positive=True) for e in edges}

    # Use x_e = l_e^2 to speed up symbolic differentiation drastically
    x_syms = list(x_map.values())
    M_x = sp.zeros(6, 6)
    for k in range(1, 6):
        M_x[0, k] = 1
        M_x[k, 0] = 1
    for (i, j), x in x_map.items():
        M_x[i + 1, j + 1] = x
        M_x[j + 1, i + 1] = x

    # Evaluate numerical/rational helper via exact Taylor expansion of det(M_x)
    # around x_e = 1. For V_sigma: det(M) = 2^4 * (4!)^2 * V^2 = 9216 * V^2.
    # To get exact 1st and 2nd derivatives wrt x_e with only 2 variables at a time:
    x_val = sp.Integer(1)
    M0 = M_x.subs({x: x_val for x in x_syms})
    det0 = sp.simplify(M0.det())
    V0 = sp.simplify(sp.sqrt(-det0 / sp.Integer(9216)))  # (-1)^(d+1) = -1 for d=4

    # Verify V0 = sqrt(5)/96
    assert sp.simplify(V0 - sp.sqrt(5) / 96) == 0, f"Unexpected V0={V0}"

    # Cofactors of M0 (remember M0 is symmetric)
    # Use M0^{-1} to compute exact derivatives of det(M_x) and cofactors C_{ab}!
    M0_inv = M0.inv()
    # Check d(det M)/dx_e = det(M) * Tr(M^{-1} dM/dx_e)
    # Here dM/dx_{ij} has 1 at (i+1, j+1) and (j+1, i+1).
    def E_mat(e):
        i, j = e
        E = sp.zeros(6, 6)
        E[i + 1, j + 1] = 1
        E[j + 1, i + 1] = 1
        return E

    def ddet_dx(e):
        return sp.simplify(det0 * (M0_inv * E_mat(e)).trace())

    def d2det_dx2(e1, e2):
        # d^2 det / (dx1 dx2) = det * [Tr(M^-1 E1) Tr(M^-1 E2) - Tr(M^-1 E1 M^-1 E2)]
        A = M0_inv * E_mat(e1)
        B = M0_inv * E_mat(e2)
        return sp.simplify(det0 * (A.trace() * B.trace() - (A * B).trace()))

    # Convert derivatives wrt x = l^2 to derivatives wrt l:
    #   dF/dl_i         = 2 l_i dF/dx_i            -> at l=1: 2 F_i
    #   d^2F/(dl_i dl_j) = 4 l_i l_j F_{ij} + 2 delta_{ij} F_i
    #                    -> at l=1: 4 F_{ij} + 2 delta_{ij} F_i
    # For V = sqrt(det / 9216):
    #   V_i  = (1/2) V0 (det_i / det0)
    #   V_ij = (1/2) V0 (det_ij / det0 - (1/2) (det_i / det0)(det_j / det0))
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

    # --- Dihedral angle theta at hinge h = (0,1,2) opposite vertices u=3, v=4 ---
    # Note: In CM matrix, vertex u=3 is index 4, vertex v=4 is index 5.
    # Let adj(M) = det(M) * M^{-1}. Then cofactor C_{ab} = adj(M)_{ab} (symmetric).
    # For u=4, v=5 (1-based CM indices):
    #   c = cos(theta) = -adj_{45} / sqrt(adj_{44} * adj_{55})
    #                    = -(M^{-1})_{45} / sqrt((M^{-1})_{44} * (M^{-1})_{55})
    # (since det(M) > 0 cancels out!)
    # Differentiating M^{-1}: d(M^{-1})/dx_e = -M^{-1} E_e M^{-1}!
    u_idx, v_idx = 4, 5  # vertices 3 and 4
    cos_0 = sp.simplify(M0_inv[u_idx, v_idx] / sp.sqrt(M0_inv[u_idx, u_idx] * M0_inv[v_idx, v_idx]))
    assert cos_0 == sp.Rational(1, 4), f"Unexpected cos(theta_0)={cos_0}"
    sin_0 = sp.simplify(sp.sqrt(1 - cos_0 ** 2))  # sqrt(15)/4
    theta_0 = sp.acos(cos_0)

    dtheta = {}
    for label, e in [("in_h", (0, 1)), ("bridge", (0, 3)), ("opp", (3, 4))]:
        dMinv = -M0_inv * E_mat(e) * M0_inv
        a0, b0, g0 = M0_inv[u_idx, u_idx], M0_inv[v_idx, v_idx], M0_inv[u_idx, v_idx]
        da, db, dg = dMinv[u_idx, u_idx], dMinv[v_idx, v_idx], dMinv[u_idx, v_idx]
        # c = +g / sqrt(a*b) (since det(M) < 0 in d=4, adj = det(M)*M^-1 reverses sign)
        dcos_x = sp.simplify(
            dg / sp.sqrt(a0 * b0)
            - g0 * (da * b0 + a0 * db) / (2 * (a0 * b0) ** sp.Rational(3, 2))
        )
        dtheta_x = sp.simplify(-dcos_x / sin_0)
        dtheta[label] = sp.simplify(2 * dtheta_x)

    # Sanity check: 4D Schlafli identity sum_{h subset sigma} A_h dtheta_{h, sigma}/dl_e == 0
    # For a fixed edge e = (0,1), out of 10 hinges in sigma:
    #   - 3 hinges contain e ('in_h')
    #   - 6 hinges share 1 vertex with e ('bridge')
    #   - 1 hinge is disjoint from e ('opp')
    schlafli_check = sp.simplify(A0 * (3 * dtheta["in_h"] + 6 * dtheta["bridge"] + 1 * dtheta["opp"]))
    assert schlafli_check == 0, f"Schlafli identity failed: {schlafli_check}"

    return {
        "A0": A0,
        "dA_in": dA_in,
        "d2A_same": d2A_same,
        "d2A_diff": d2A_diff,
        "V0": V0,
        "dV": dV,
        "d2V": d2V,
        "cos_0": cos_0,
        "sin_0": sin_0,
        "theta_0": theta_0,
        "dtheta": dtheta,
    }


# =============================================================================
# 2. Build simplicial complexes for alpha_5 and beta_5
# =============================================================================

def build_alpha5():
    """Boundary of the regular 5-simplex: 6 vertices, 15 edges, 20 hinges, 15 tets, 6 4-simplices."""
    verts = list(range(6))
    edges = [tuple(sorted(c)) for c in combinations(verts, 2)]
    hinges = [tuple(sorted(c)) for c in combinations(verts, 3)]
    tets = [tuple(sorted(c)) for c in combinations(verts, 4)]
    simplices = [tuple(sorted(c)) for c in combinations(verts, 5)]
    return verts, edges, hinges, tets, simplices


def build_beta5():
    """Boundary of the regular 5-orthoplex: 10 vertices, 40 edges, 80 hinges, 80 tets, 32 4-simplices.

    Vertices are 2*i (+e_i) and 2*i+1 (-e_i) for i = 0..4.
    A simplex is any subset containing at most one vertex from each antipodal pair.
    """
    verts = list(range(10))

    def valid(s):
        return len({v // 2 for v in s}) == len(s)

    edges = [c for c in combinations(verts, 2) if valid(c)]
    hinges = [c for c in combinations(verts, 3) if valid(c)]
    tets = [c for c in combinations(verts, 4) if valid(c)]
    simplices = [c for c in combinations(verts, 5) if valid(c)]
    return verts, edges, hinges, tets, simplices


# =============================================================================
# 3. Assemble exact Regge action, gradient, Hessian, and spectra
# =============================================================================

def edge_relation_to_hinge(edge, hinge, simplex):
    """Classify edge subset simplex relative to hinge subset simplex."""
    e_set, h_set = set(edge), set(hinge)
    inter = len(e_set & h_set)
    if inter == 2:
        return "in_h"
    elif inter == 1:
        return "bridge"
    else:
        return "opp"


def assemble_exact_hessians(geom, edges, hinges, simplices):
    """Assemble exact SymPy matrices H_flat, H_curv_coeff, H_V and gradient coeff."""
    n_e = len(edges)
    edge_idx = {e: i for i, e in enumerate(edges)}

    # Check uniform valence of hinges (number of 4-simplices per hinge)
    hinge_simplices = {h: [] for h in hinges}
    for s in simplices:
        for h in combinations(s, 3):
            hinge_simplices[h].append(s)
    valences = {len(v) for v in hinge_simplices.values()}
    assert len(valences) == 1, f"Non-uniform hinge valence: {valences}"
    k_h = next(iter(valences))

    eps_0 = sp.simplify(2 * sp.pi - k_h * geom["theta_0"])

    # Exact integer/rational incidence matrices so assembly is instant!
    # 1. H_curv = eps_0 * sum_h d^2 A_h / (dl_i dl_j)
    #    Write d2A_same * M_same + d2A_diff * M_diff
    M_A_same = sp.zeros(n_e, n_e)
    M_A_diff = sp.zeros(n_e, n_e)
    for h in hinges:
        h_edges = [edge_idx[e] for e in combinations(h, 2)]
        for i in h_edges:
            M_A_same[i, i] += 1
            for j in h_edges:
                if i != j:
                    M_A_diff[i, j] += 1

    H_curv = eps_0 * (geom["d2A_same"] * M_A_same + geom["d2A_diff"] * M_A_diff)

    # 2. H_flat = -sum_sigma sum_{h subset sigma} (dA_h / dl_i) * (dtheta_{h, sigma} / dl_j)
    #    Note: dA_h/dl_i = dA_in if i in h else 0.
    #    So factor out dA_in * sum_{sigma} sum_{h subset sigma} I(i in h) * dtheta(rel(j, h, sigma)).
    #    Track integer counts for each of the 3 dtheta classes!
    C_in = np.zeros((n_e, n_e), dtype=int)
    C_br = np.zeros((n_e, n_e), dtype=int)
    C_op = np.zeros((n_e, n_e), dtype=int)

    for s in simplices:
        s_edges = [(edge_idx[e], e) for e in combinations(s, 2)]
        for h in combinations(s, 3):
            h_edge_idxs = [edge_idx[e] for e in combinations(h, 2)]
            for j_idx, e_j in s_edges:
                rel = edge_relation_to_hinge(e_j, h, s)
                target = C_in if rel == "in_h" else (C_br if rel == "bridge" else C_op)
                for i_idx in h_edge_idxs:
                    target[i_idx, j_idx] += 1

    # Verify symmetry of flat Hessian!
    H_flat_num = -(
        float(geom["dA_in"])
        * (
            float(geom["dtheta"]["in_h"]) * C_in
            + float(geom["dtheta"]["bridge"]) * C_br
            + float(geom["dtheta"]["opp"]) * C_op
        )
    )
    sym_err = np.max(np.abs(H_flat_num - H_flat_num.T))
    assert sym_err < 1e-12, f"H_flat not symmetric! max diff={sym_err}"

    # 3. H_V = sum_sigma d^2 V_sigma / (dl_i dl_j)
    C_V_same = np.zeros((n_e, n_e), dtype=int)
    C_V_adj = np.zeros((n_e, n_e), dtype=int)
    C_V_disj = np.zeros((n_e, n_e), dtype=int)
    for s in simplices:
        s_edges = [(edge_idx[e], set(e)) for e in combinations(s, 2)]
        for i_idx, e_i in s_edges:
            for j_idx, e_j in s_edges:
                if i_idx == j_idx:
                    C_V_same[i_idx, j_idx] += 1
                elif len(e_i & e_j) == 1:
                    C_V_adj[i_idx, j_idx] += 1
                else:
                    C_V_disj[i_idx, j_idx] += 1

    # Exact SymPy matrices
    def np_to_sp(arr):
        return sp.Matrix(arr.tolist())

    H_flat = -geom["dA_in"] * (
        geom["dtheta"]["in_h"] * np_to_sp(C_in)
        + geom["dtheta"]["bridge"] * np_to_sp(C_br)
        + geom["dtheta"]["opp"] * np_to_sp(C_op)
    )
    H_V = (
        geom["d2V"]["same"] * np_to_sp(C_V_same)
        + geom["d2V"]["adj"] * np_to_sp(C_V_adj)
        + geom["d2V"]["disj"] * np_to_sp(C_V_disj)
    )

    # Exact counts
    n_h = len(hinges)
    n_s = len(simplices)
    S_R_0 = sp.simplify(n_h * geom["A0"] * eps_0)
    V_tot_0 = sp.simplify(n_s * geom["V0"])

    # Exact uniform first derivatives (all edges equivalent)
    dSR_dl = sp.simplify(2 * S_R_0 / n_e)
    dV_dl = sp.simplify(4 * V_tot_0 / n_e)
    Lambda_star = sp.simplify(dSR_dl / dV_dl)  # solves d(S_R - Lambda V)/dl_e = 0

    H_R = H_flat + H_curv
    H_onshell = H_R - Lambda_star * H_V

    return {
        "k_h": k_h,
        "eps_0": eps_0,
        "S_R_0": S_R_0,
        "V_tot_0": V_tot_0,
        "dSR_dl": dSR_dl,
        "dV_dl": dV_dl,
        "Lambda_star": Lambda_star,
        "H_flat": H_flat,
        "H_curv": H_curv,
        "H_R": H_R,
        "H_V": H_V,
        "H_onshell": H_onshell,
        "sym_err": sym_err,
    }


def group_eigenvalues(evals, tol=1e-9):
    """Group sorted real eigenvalues into (mean_val, mult) clusters."""
    s = np.sort(np.real(evals))
    clusters = []
    for val in s:
        if not clusters or abs(val - clusters[-1][0]) > tol:
            clusters.append([val, 1])
        else:
            prev_mean, count = clusters[-1]
            clusters[-1] = [(prev_mean * count + val) / (count + 1), count + 1]
    return [(val, mult) for val, mult in clusters]


def inertia(evals, tol=1e-9):
    n_neg = int(np.sum(evals < -tol))
    n_zero = int(np.sum(np.abs(evals) <= tol))
    n_pos = int(np.sum(evals > tol))
    return (n_neg, n_zero, n_pos)


def build_conformal_and_diffeo_subspaces(verts, edges):
    """Construct exact unit conformal vector and vertex-diffeomorphism projection.

    On a regular graph of edges with equal lengths l_e = 1:
      - Conformal (breathing) mode: u_conf = (1, 1, ..., 1) / sqrt(N_e)
      - Vertex-degree / dipole modes: for each vertex v, indicator vector d_v
        with (d_v)_e = 1 if v in e else 0. The span of {d_v} decomposes into
        the 1D conformal mode + (N_v - 1)-D traceless vertex-dipole subspace!
        (On a closed graph with S_n or B_n symmetry, these are the exact
        discrete conformal/radial vertex-motion modes; we compute the overlap
        of every eigenspace with this subspace!)
    """
    n_v, n_e = len(verts), len(edges)
    u_conf = np.ones(n_e) / np.sqrt(n_e)
    D = np.zeros((n_e, n_v))
    for i, e in enumerate(edges):
        for v in e:
            D[i, v] = 1.0
    # Orthonormal basis for dipole (vertex-indicator minus conformal)
    # Center columns of D to remove conformal mode
    D_centered = D - np.outer(u_conf, u_conf @ D)
    U, s, _ = np.linalg.svd(D_centered, full_matrices=False)
    dip_basis = U[:, s > 1e-10]
    return u_conf, dip_basis


def analyze_triangulation(name, geom, verts, edges, hinges, tets, simplices):
    print("=" * 80)
    print(f"TRIANGULATION: {name}")
    print(f"f-vector: ({len(verts)}, {len(edges)}, {len(hinges)}, {len(tets)}, {len(simplices)})")
    chi = len(verts) - len(edges) + len(hinges) - len(tets) + len(simplices)
    print(f"Euler characteristic chi = {chi}")

    res = assemble_exact_hessians(geom, edges, hinges, simplices)
    print(f"Hinge valence (4-simplices per triangle): k_h = {res['k_h']}")
    print(f"Exact deficit angle eps_h = {res['eps_0']} = {float(res['eps_0'].evalf(15)):.15f} rad")
    print(f"Sum of deficit angles sum_h eps_h = {len(hinges) * float(res['eps_0'].evalf(15)):.12f} rad")
    print(f"Curvature sum sum_h A_h eps_h = {sp.simplify(res['S_R_0'])} = {float(res['S_R_0'].evalf(15)):.15f}")
    print(f"Total 4-volume V_tot = {sp.simplify(res['V_tot_0'])} = {float(res['V_tot_0'].evalf(15)):.15f}")
    print(f"Exact dS_R/dl_e = {sp.simplify(res['dSR_dl'])} = {float(res['dSR_dl'].evalf(15)):.15f}")
    print(f"Exact dV_tot/dl_e = {sp.simplify(res['dV_dl'])} = {float(res['dV_dl'].evalf(15)):.15f}")
    print(f"Exact critical Lambda* = {sp.simplify(res['Lambda_star'])} = {float(res['Lambda_star'].evalf(15)):.15f}")
    print(f"Flat-Hessian symmetry max |H - H^T| = {res['sym_err']:.3e}")

    # Convert to float64 numpy arrays for spectrum & subspace decomposition
    H_flat = np.array(res["H_flat"].evalf(30), dtype=np.float64)
    H_curv = np.array(res["H_curv"].evalf(30), dtype=np.float64)
    H_R = np.array(res["H_R"].evalf(30), dtype=np.float64)
    H_V = np.array(res["H_V"].evalf(30), dtype=np.float64)
    H_on = np.array(res["H_onshell"].evalf(30), dtype=np.float64)

    # Verify Euler scaling identity: H_R @ 1 = dS_R/dl * 1, H_on @ 1 = -2*S_R/N_e * 1
    ones = np.ones(len(edges))
    print(f"Scaling check max |H_R*1 - (dS_R/dl)*1| = {np.max(np.abs(H_R @ ones - float(res['dSR_dl'].evalf(20)) * ones)):.3e}")
    print(f"Scaling check max |H_V*1 - 3*(dV/dl)*1| = {np.max(np.abs(H_V @ ones - 3.0 * float(res['dV_dl'].evalf(20)) * ones)):.3e}")
    print(f"On-shell breathing eigenvalue check: (1^T H_on 1)/N_e = {(ones @ H_on @ ones)/len(edges):.15f} vs -2*dS_R/dl = {-2*float(res['dSR_dl'].evalf(20)):.15f}")

    u_conf, dip_basis = build_conformal_and_diffeo_subspaces(verts, edges)

    for label, M in [
        ("H_flat (Schlafli part only, S_R = +sum A eps)", H_flat),
        ("H_curv (eps_h * d^2A/dl^2 part)", H_curv),
        ("H_R OFF-SHELL (S_R = +sum A eps)", H_R),
        ("H_on ON-SHELL (S_R - Lambda* V)", H_on),
    ]:
        evals, evecs = np.linalg.eigh(M)
        print(f"\n--- {label} ---")
        print(f"Inertia (n_neg, n_zero, n_pos) = {inertia(evals)}")
        print(f"Euclidean inertia I_E = -S:    {inertia(-evals)}")
        for val, mult in group_eigenvalues(evals):
            # Find indices of this cluster
            idx = np.where(np.abs(evals - val) <= 1e-8)[0]
            V_c = evecs[:, idx]
            ov_conf = float(np.sum((u_conf @ V_c) ** 2))
            ov_dip = float(np.sum((dip_basis.T @ V_c) ** 2))
            print(
                f"  mult={mult:2d}  lambda(S)={val:+.12f}  lambda(I_E)={-val:+.12f}  "
                f"conf_ov={ov_conf:.4f}  dip_ov={ov_dip:.4f}"
            )

    # Exact closed-form eigenvalues for alpha_5 using S_6 symmetry (1D, 5D, 9D irreps)
    if len(verts) == 6:
        print("\n--- EXACT SYMPY S_6 IRREP EIGENVALUES (alpha_5) ---")
        # In alpha_5, any symmetric S_6-invariant 15x15 matrix M has entries:
        #   a = M[e, e], b = M[e, adj], c = M[e, disj]
        # Its exact eigenvalues on the 3 S_6 irreps of Sym^2(V_5) = 1 + 5 + 9 are:
        #   1D (trivial/conformal): lambda_1  = a + 8*b + 6*c
        #   5D (standard/dipole):   lambda_5  = a + 2*b - 3*c
        #   9D (quadrupole/TT):     lambda_9  = a - 2*b + 1*c
        e0 = edges[0]
        i0 = 0
        i_adj = next(k for k, e in enumerate(edges) if len(set(e) & set(e0)) == 1)
        i_disj = next(k for k, e in enumerate(edges) if len(set(e) & set(e0)) == 0)

        for label, M_sp in [
            ("H_R off-shell", res["H_R"]),
            ("H_on on-shell", res["H_onshell"]),
        ]:
            a_sp = sp.simplify(M_sp[i0, i0])
            b_sp = sp.simplify(M_sp[i0, i_adj])
            c_sp = sp.simplify(M_sp[i0, i_disj])
            l1 = sp.simplify(a_sp + 8 * b_sp + 6 * c_sp)
            l5 = sp.simplify(a_sp + 2 * b_sp - 3 * c_sp)
            l9 = sp.simplify(a_sp - 2 * b_sp + c_sp)
            print(f"\n{label}:")
            print(f"  1D (conf):   {l1}  =  {float(l1.evalf(15)):+.15f}")
            print(f"  5D (dipole): {l5}  =  {float(l5.evalf(15)):+.15f}")
            print(f"  9D (TT):     {l9}  =  {float(l9.evalf(15)):+.15f}")

    # Verify exact B_5-symmetric block eigenvalues for beta_5
    if len(verts) == 10:
        print("\n--- EXACT SYMPY EDGE-CLASS COUPLINGS (beta_5) ---")
        # Edge e0 = (0, 2) connects axes 0 (+e0) and 1 (+e1).
        # Under the stabilizer of e0 in B_5, the 40 edges split into orbits by
        # (number of shared vertices with e0, number of antipodal vertices with e0).
        def orbit_key(e, e_ref):
            shared = len(set(e) & set(e_ref))
            axes_e = {v // 2 for v in e}
            axes_r = {v // 2 for v in e_ref}
            shared_axes = len(axes_e & axes_r)
            return (shared, shared_axes)

        e0 = edges[0]
        orbits = {}
        for k, e in enumerate(edges):
            ok = orbit_key(e, e0)
            orbits.setdefault(ok, []).append(k)
        print("Edge-pair orbits relative to e0 =", e0)
        for ok, idxs in sorted(orbits.items()):
            print(f"  orbit (shared_verts={ok[0]}, shared_axes={ok[1]}): count={len(idxs):2d}  "
                  f"H_R={float(res['H_R'][0, idxs[0]].evalf(10)):+.8f}  "
                  f"H_on={float(res['H_onshell'][0, idxs[0]].evalf(10)):+.8f}")

    return res


def main():
    print("Computing exact regular 4-simplex geometric derivatives via Cayley-Menger...")
    geom = exact_regular_4simplex_derivatives()
    print(f"  A0        = {geom['A0']}")
    print(f"  dA_in     = {geom['dA_in']}")
    print(f"  d2A_same  = {geom['d2A_same']}")
    print(f"  d2A_diff  = {geom['d2A_diff']}")
    print(f"  V0        = {geom['V0']}")
    print(f"  dV        = {geom['dV']}")
    print(f"  d2V_same  = {geom['d2V']['same']}")
    print(f"  d2V_adj   = {geom['d2V']['adj']}")
    print(f"  d2V_disj  = {geom['d2V']['disj']}")
    print(f"  cos(th0)  = {geom['cos_0']}  (th0 = arccos(1/4) = {float(geom['theta_0'].evalf(15)):.15f} rad)")
    print(f"  dth_in_h  = {geom['dtheta']['in_h']} = {float(geom['dtheta']['in_h'].evalf(15)):+.15f}")
    print(f"  dth_bridg = {geom['dtheta']['bridge']} = {float(geom['dtheta']['bridge'].evalf(15)):+.15f}")
    print(f"  dth_opp   = {geom['dtheta']['opp']} = {float(geom['dtheta']['opp'].evalf(15)):+.15f}")
    print()

    v_a, e_a, h_a, t_a, s_a = build_alpha5()
    analyze_triangulation("alpha_5 (boundary of regular 5-simplex)", geom, v_a, e_a, h_a, t_a, s_a)

    print()
    v_b, e_b, h_b, t_b, s_b = build_beta5()
    analyze_triangulation("beta_5 (boundary of regular 5-orthoplex)", geom, v_b, e_b, h_b, t_b, s_b)


if __name__ == "__main__":
    main()
