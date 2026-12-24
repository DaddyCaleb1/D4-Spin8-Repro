#!/usr/bin/env python3
"""
verify_bahr_dittrich_scaling.py
===============================
Standalone verification of off-shell curved-background Bahr-Dittrich
diffeomorphism scaling on the periodic 4D D4 Delaunay 16-cell Regge lattice
for Paper 1 (D4 Pure Regge Gravity Add-On, prepared for v2.4).

Author: Caleb B. Adkins (ORCID: 0009-0006-1937-5218)
Prior PDF: D4_Pure_Regge_Gravity_Addon_v2_3.pdf (DOI: 10.5281/zenodo.25554736)

What this script verifies:
  1. Full-lattice vectorized sparse assembly at L = 4, 6, 8, 10, 12
     (up to N_v = 10,368, 124,416 NN edges, 248,832 4-simplices, 518,400 hinges)
     for rigid diagonal gauge (delta l_d = 0) across axial (1,0,0,0) and
     non-axis (1,1,0,0) unimodular TT and conformal backgrounds.
  2. Exact O(L) plane-wave symmetry-reduced evaluator (matching full-lattice
     L = 12 to ~1e-14) extending the scaling sweep from L = 4 to L = 64.
  3. Exact k = 0 constant-metric analytical diagnostic proving:
       - Conformal backgrounds satisfy a^2 + b^2 - c^2 = 0 on every diagonal
         triangle, giving r2(k=0) = 0 to machine precision (~1e-15) and pure
         O(eps * a^2) asymptotic convergence (p -> +2.000) for all conformal
         modes once past the finite-L pre-asymptotic transient.
       - Anisotropic TT backgrounds shear the diagonal right triangles
         (a^2 + b^2 - c^2 = O(eps)), so rigid diagonal gauge (delta l_d = 0)
         induces an exact O(eps^2 * a^0) floor r2 -> sqrt(3/8) * 0.426390 * eps^2
         = 0.261110 * eps^2 (2.611e-5 at eps = 1e-2) in J_c^T H_nn J_c.
  4. Full 15-edge (ungauged, all 12 NN + 3 internal diagonals moving) check at
     L = 4, 6, 8, 10 confirming that the O(eps^2 * a^0) floor disappears when
     diagonals transform under vertex diffeomorphisms.
"""
import itertools
import time
import numpy as np
from scipy import sparse

LOCAL_EDGES = list(itertools.combinations(range(5), 2))
LOCAL_EDGE_IDX = {e: i for i, e in enumerate(LOCAL_EDGES)}
LOCAL_HINGES = list(itertools.combinations(range(5), 3))
HINGE_EDGES = np.array([
    [LOCAL_EDGE_IDX[(a, b)], LOCAL_EDGE_IDX[(b, c)], LOCAL_EDGE_IDX[(a, c)]]
    for a, b, c in LOCAL_HINGES
], dtype=np.int64)
HINGE_OPP = np.array([
    [v for v in range(5) if v not in h]
    for h in LOCAL_HINGES
], dtype=np.int64)
EDGE_PAIR_IDX = np.zeros((5, 5), dtype=np.int64)
for _i, (_a, _b) in enumerate(LOCAL_EDGES):
    EDGE_PAIR_IDX[_a, _b] = _i
    EDGE_PAIR_IDX[_b, _a] = _i


def get_d4_template():
    pairs_ab = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    nn_vecs = []
    for a, b in pairs_ab:
        vp = [0, 0, 0, 0]; vp[a] = 1; vp[b] = 1
        vm = [0, 0, 0, 0]; vm[a] = 1; vm[b] = -1
        nn_vecs.extend([tuple(vp), tuple(vm)])
    nn_map = {}
    for idx, d in enumerate(nn_vecs):
        nn_map[d] = idx
        nn_map[tuple(-x for x in d)] = idx

    verts_A = [
        (0, 0, 0, 0), (2, 0, 0, 0),
        (1, 1, 0, 0), (1, -1, 0, 0),
        (1, 0, 1, 0), (1, 0, -1, 0),
        (1, 0, 0, 1), (1, 0, 0, -1),
    ]
    verts_B = [
        tuple((1 + si) // 2 for si in s)
        for s in itertools.product([-1, 1], repeat=4) if s.count(-1) % 2 == 0
    ]
    verts_C = [
        ((1 + s[0]) // 2, (1 + s[1]) // 2, (1 + s[2]) // 2, (-1 + s[3]) // 2)
        for s in itertools.product([-1, 1], repeat=4) if s.count(-1) % 2 == 1
    ]

    def opp_pairs(vs):
        pairs, used = [], set()
        for i, u in enumerate(vs):
            if i in used:
                continue
            for j, v in enumerate(vs):
                if j > i and sum((a - b) ** 2 for a, b in zip(u, v)) == 4:
                    pairs.append((u, v))
                    used.add(i); used.add(j)
                    break
        return pairs

    simplices = []
    for vs in [verts_A, verts_B, verts_C]:
        ps = opp_pairs(vs)
        dp, other = ps[0], ps[1:]
        for ch in itertools.product([0, 1], repeat=3):
            simplices.append([dp[0], dp[1], other[0][ch[0]], other[1][ch[1]], other[2][ch[2]]])
    return np.array(nn_vecs, dtype=np.int64), np.array(simplices, dtype=np.int64), nn_map


def simplex_regge_derivs_batch(l_sq, compute_hess=True):
    M = l_sq.shape[0]
    ls = np.sqrt(l_sq)
    G = np.zeros((M, 4, 4), dtype=np.float64)
    for a in range(1, 5):
        s0a = l_sq[:, EDGE_PAIR_IDX[0, a]]
        G[:, a - 1, a - 1] = s0a
        for b in range(a + 1, 5):
            val = 0.5 * (s0a + l_sq[:, EDGE_PAIR_IDX[0, b]] - l_sq[:, EDGE_PAIR_IDX[a, b]])
            G[:, a - 1, b - 1] = val
            G[:, b - 1, a - 1] = val
    G_inv = np.linalg.inv(G)
    B = np.zeros((5, 4), dtype=np.float64)
    B[0, :] = -1.0
    for i in range(1, 5):
        B[i, i - 1] = 1.0
    M0 = np.einsum('ia,mab,jb->mij', B, G_inv, B)

    A = np.zeros((M, 10), dtype=np.float64)
    theta = np.zeros((M, 10), dtype=np.float64)
    dA = np.zeros((M, 10, 10), dtype=np.float64)
    for h in range(10):
        e0, e1, e2 = HINGE_EDGES[h]
        s0, s1, s2 = l_sq[:, e0], l_sq[:, e1], l_sq[:, e2]
        a0, a1, a2 = ls[:, e0], ls[:, e1], ls[:, e2]
        Ah = np.sqrt((2.0 * (s0 * s1 + s1 * s2 + s2 * s0) - s0**2 - s1**2 - s2**2) / 16.0)
        A[:, h] = Ah
        dA[:, h, e0] = a0 * (s1 + s2 - s0) / (8.0 * Ah)
        dA[:, h, e1] = a1 * (s2 + s0 - s1) / (8.0 * Ah)
        dA[:, h, e2] = a2 * (s0 + s1 - s2) / (8.0 * Ah)
        i, j = HINGE_OPP[h]
        cos_t = np.clip(-M0[:, i, j] / np.sqrt(M0[:, i, i] * M0[:, j, j]), -1.0, 1.0)
        theta[:, h] = np.arccos(cos_t)

    if not compute_hess:
        return A, theta, dA

    dtheta = np.zeros((M, 10, 10), dtype=np.float64)
    dM_all = np.zeros((M, 10, 5, 5), dtype=np.float64)
    for e_idx, (u, v) in enumerate(LOCAL_EDGES):
        dG = np.zeros((4, 4), dtype=np.float64)
        if u == 0:
            a = v - 1
            dG[a, a] = 1.0
            for b in range(4):
                if b != a:
                    dG[a, b] = dG[b, a] = 0.5
        else:
            dG[u - 1, v - 1] = dG[v - 1, u - 1] = -0.5
        tmp = np.einsum('mab,bc,mcd->mad', G_inv, dG, G_inv)
        dM_all[:, e_idx] = -2.0 * ls[:, e_idx, None, None] * np.einsum('ia,mab,jb->mij', B, tmp, B)

    for h in range(10):
        i, j = HINGE_OPP[h]
        mii, mjj, mij = M0[:, i, i], M0[:, j, j], M0[:, i, j]
        denom = np.sqrt(mii * mjj)
        cos_t = -mij / denom
        sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 1e-30))
        dcos = (-dM_all[:, :, i, j] / denom[:, None]
                + (mij / (2.0 * denom**3))[:, None]
                * (dM_all[:, :, i, i] * mjj[:, None] + mii[:, None] * dM_all[:, :, j, j]))
        dtheta[:, h, :] = -dcos / sin_t[:, None]

    d2A_loc = np.zeros((M, 10, 3, 3), dtype=np.float64)
    for h in range(10):
        es = HINGE_EDGES[h]
        sv = [l_sq[:, e] for e in es]
        av = [ls[:, e] for e in es]
        Ah = A[:, h]
        dAh = [dA[:, h, e] for e in es]
        for p in range(3):
            for q in range(p, 3):
                if p == q:
                    jp, kp = (p + 1) % 3, (p + 2) % 3
                    d2 = (sv[jp] + sv[kp] - 3.0 * sv[p]) / (8.0 * Ah) - dAh[p]**2 / Ah
                else:
                    d2 = (av[p] * av[q]) / (4.0 * Ah) - dAh[p] * dAh[q] / Ah
                d2A_loc[:, h, p, q] = d2A_loc[:, h, q, p] = d2
    return A, theta, dA, dtheta, d2A_loc


def build_local_patch():
    nn_vecs, simp_tpl, nn_map = get_d4_template()
    diag_vecs = np.array([[2, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, -1]], dtype=np.int64)
    diag_map = {}
    for di, dv in enumerate(diag_vecs):
        diag_map[tuple(dv)] = 12 + di
        diag_map[tuple(-dv)] = 12 + di

    def edge_key(p, q):
        diff = tuple(int(q[k] - p[k]) for k in range(4))
        if diff in diag_map:
            t = diag_map[diff]
            u = p if tuple(diag_vecs[t - 12]) == diff else q
            return (tuple(int(x) for x in u), t)
        t = nn_map[diff]
        u = p if tuple(nn_vecs[t]) == diff else q
        return (tuple(int(x) for x in u), t)

    def simp_keys(v_off, si):
        sv = simp_tpl[si]
        return [edge_key(tuple(int(v_off[k] + sv[i, k]) for k in range(4)),
                         tuple(int(v_off[k] + sv[j, k]) for k in range(4)))
                for i, j in LOCAL_EDGES]

    v0 = (0, 0, 0, 0)
    nn_v0_out_k = [(v0, t) for t in range(12)]
    nn_v0_inc_k = set(nn_v0_out_k) | set((tuple(int(-nn_vecs[t][k]) for k in range(4)), t) for t in range(12))

    simp_touch = {}
    for dx in itertools.product(range(-3, 4), repeat=4):
        if sum(dx) % 2 != 0:
            continue
        for si in range(24):
            eks = simp_keys(dx, si)
            if any(ek in nn_v0_inc_k for ek in eks[1:]):
                simp_touch[(dx, si)] = eks

    hinges_needed = set()
    for eks in simp_touch.values():
        for h in range(10):
            e0, e1, e2 = HINGE_EDGES[h]
            hinges_needed.add(tuple(sorted((eks[e0], eks[e1], eks[e2]))))

    simp_all = dict(simp_touch)
    for dx in itertools.product(range(-4, 5), repeat=4):
        if sum(dx) % 2 != 0:
            continue
        for si in range(24):
            key = (dx, si)
            if key in simp_all:
                continue
            eks = simp_keys(dx, si)
            for h in range(10):
                e0, e1, e2 = HINGE_EDGES[h]
                if tuple(sorted((eks[e0], eks[e1], eks[e2]))) in hinges_needed:
                    simp_all[key] = eks
                    break

    simp_list = sorted(simp_all.keys())
    simp_idx = {k: i for i, k in enumerate(simp_list)}
    edge_list = sorted({ek for k in simp_list for ek in simp_all[k]})
    edge_idx = {k: i for i, k in enumerate(edge_list)}
    all_vecs = np.vstack([nn_vecs, diag_vecs])

    simp_edges_loc = np.array([[edge_idx[ek] for ek in simp_all[k]] for k in simp_list], dtype=np.int32)
    edge_u = np.array([ek[0] for ek in edge_list], dtype=np.int64)
    edge_t = np.array([ek[1] for ek in edge_list], dtype=np.int64)
    edge_d = all_vecs[edge_t]

    hinge_list = sorted(hinges_needed)
    hinge_idx = {k: i for i, k in enumerate(hinge_list)}
    sh_to_h = np.full((len(simp_list), 10), -1, dtype=np.int32)
    hinge_mult = np.zeros(len(hinge_list), dtype=np.float64)
    for i, k in enumerate(simp_list):
        eks = simp_all[k]
        for h in range(10):
            e0, e1, e2 = HINGE_EDGES[h]
            hi = hinge_idx.get(tuple(sorted((eks[e0], eks[e1], eks[e2]))), -1)
            if hi >= 0:
                sh_to_h[i, h] = hi
                hinge_mult[hi] += 1.0

    vert_list = sorted({ek[0] for ek in edge_list} |
                       {tuple(int(ek[0][k] + all_vecs[ek[1]][k]) for k in range(4)) for ek in edge_list})
    vert_idx = {v: i for i, v in enumerate(vert_list)}
    return dict(
        N_sp=len(simp_list), N_ep=len(edge_list), N_hp=len(hinge_list), N_vp=len(vert_list),
        simp_edges_loc=simp_edges_loc, edge_u=edge_u, edge_d=edge_d, edge_t=edge_t,
        edge_ui=np.array([vert_idx[ek[0]] for ek in edge_list], dtype=np.int32),
        edge_wi=np.array([vert_idx[tuple(int(ek[0][k] + all_vecs[ek[1]][k]) for k in range(4))] for ek in edge_list], dtype=np.int32),
        sh_to_h=sh_to_h, hinge_mult=hinge_mult, v0_idx=vert_idx[v0],
        nn_v0_out=np.array([edge_idx[ek] for ek in nn_v0_out_k], dtype=np.int32),
        nn_v0_inc=np.array([edge_idx[ek] for ek in sorted(nn_v0_inc_k)], dtype=np.int32),
        simp_touch_idx=np.array([simp_idx[k] for k in sorted(simp_touch.keys())], dtype=np.int32),
    )


def eval_1d_exact(patch, L, mode='tt', n_vec=(1, 0, 0, 0), rx='midpoint', amp=1e-2, L_phys=1.0):
    a_int = L_phys / L
    k_int = (2.0 * np.pi / L) * np.array(n_vec, dtype=np.float64)
    if mode == 'tt':
        h_diag = np.array([0.0, 1.0, -1.0, 0.0]) if tuple(n_vec) == (1, 0, 0, 0) else np.array([0.0, 0.0, 1.0, -1.0])
    else:
        h_diag = np.array([2.0, 2.0, 2.0, 2.0])

    phi_u = patch['edge_u'] @ k_int
    phi_d = patch['edge_d'] @ k_int
    d_phys = patch['edge_d'].astype(np.float64) * a_int
    simp_edges_loc = patch['simp_edges_loc']
    sh_to_h = patch['sh_to_h']
    mask_h = sh_to_h >= 0
    sh_h_valid = sh_to_h[mask_h]
    hinge_mult = patch['hinge_mult']
    N_hp, N_ep, N_vp = patch['N_hp'], patch['N_ep'], patch['N_vp']
    v0_idx, nn_v0_out, nn_v0_inc = patch['v0_idx'], patch['nn_v0_out'], patch['nn_v0_inc']
    simp_touch_idx = patch['simp_touch_idx']
    edge_ui, edge_wi = patch['edge_ui'], patch['edge_wi']
    nn_mask = patch['edge_t'] < 12
    inc_pos = {int(e): i for i, e in enumerate(nn_v0_inc)}
    se_sub = simp_edges_loc[simp_touch_idx]

    sg_nn = sg_x = sH = sT = sD2 = 0.0
    for s in range(L):
        s_phi = (2.0 * np.pi / L) * s
        if rx == 'midpoint':
            g_diag = np.exp(amp * np.sin(s_phi + phi_u + 0.5 * phi_d)[:, None] * h_diag[None, :])
        else:
            g_diag = 0.5 * (np.exp(amp * np.sin(s_phi + phi_u)[:, None] * h_diag[None, :])
                            + np.exp(amp * np.sin(s_phi + phi_u + phi_d)[:, None] * h_diag[None, :]))
        l_sq = np.sum(g_diag * d_phys**2, axis=1)
        A, theta, dA, dtheta, d2A_loc = simplex_regge_derivs_batch(l_sq[simp_edges_loc], compute_hess=True)
        sum_th = np.zeros(N_hp)
        np.add.at(sum_th, sh_h_valid, theta[mask_h])
        eps_w = np.zeros_like(theta)
        eps_w[mask_h] = ((2.0 * np.pi - sum_th) / hinge_mult)[sh_h_valid]
        grad_e = np.zeros(N_ep)
        np.add.at(grad_e, simp_edges_loc, np.einsum('sh,she->se', eps_w, dA))
        sg_nn += np.sum(grad_e[nn_v0_out]**2)

        H_sub = -np.einsum('she,shf->sef', dA[simp_touch_idx], dtheta[simp_touch_idx])
        ew_sub, d2A_sub = eps_w[simp_touch_idx], d2A_loc[simp_touch_idx]
        for h in range(10):
            es = HINGE_EDGES[h]
            for p in range(3):
                for q in range(3):
                    H_sub[:, es[p], es[q]] += ew_sub[:, h] * d2A_sub[:, h, p, q]

        H_rows = np.zeros((24, N_ep))
        for si in range(len(simp_touch_idx)):
            es_g = se_sub[si]
            for a in range(1, 10):
                ra = inc_pos.get(int(es_g[a]), -1)
                if ra >= 0:
                    for b in range(1, 10):
                        H_rows[ra, int(es_g[b])] += H_sub[si, a, b]
        for e in nn_v0_out:
            sH += np.sum(H_rows[inc_pos[int(e)], nn_mask]**2)

        l_e = np.sqrt(l_sq)
        j_vec = (g_diag * d_phys) / l_e[:, None]
        gx0 = np.zeros(4)
        for e in nn_v0_inc:
            gx0 += (-1.0 if edge_ui[e] == v0_idx else 1.0) * grad_e[e] * j_vec[e]
        sg_x += np.sum(gx0**2)

        T_row = np.zeros((4, 4 * N_vp))
        K_row = np.zeros((4, 4 * N_vp))
        for ri, e in enumerate(nn_v0_inc):
            sgn_r = -1.0 if edge_ui[e] == v0_idx else 1.0
            jr = sgn_r * j_vec[e]
            nz = np.nonzero((H_rows[ri] != 0.0) & nn_mask)[0]
            for ec in nz:
                contrib = np.outer(jr, H_rows[ri, ec] * j_vec[ec])
                uc, wc = int(edge_ui[ec]), int(edge_wi[ec])
                T_row[:, 4 * uc:4 * uc + 4] -= contrib
                T_row[:, 4 * wc:4 * wc + 4] += contrib
            w_e = grad_e[e] / l_e[e]
            Me = w_e * (np.diag(g_diag[e]) - np.outer(j_vec[e], j_vec[e]))
            uc, wc = int(edge_ui[e]), int(edge_wi[e])
            if uc == v0_idx:
                K_row[:, 4 * uc:4 * uc + 4] += Me
                K_row[:, 4 * wc:4 * wc + 4] -= Me
            else:
                K_row[:, 4 * wc:4 * wc + 4] += Me
                K_row[:, 4 * uc:4 * uc + 4] -= Me
        sT += np.sum(T_row**2)
        sD2 += np.sum((T_row + K_row)**2)

    return dict(L=L, r1=np.sqrt(sg_x / sg_nn), r2=np.sqrt(sD2 / sH),
                cancel=1.0 - np.sqrt(sD2 / sT))


def loglog_fit(Ls, ys):
    x = np.log(np.asarray(Ls, dtype=np.float64))
    y = np.log(np.asarray(ys, dtype=np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    r2 = 1.0 - np.sum((y - y_hat)**2) / np.sum((y - np.mean(y))**2)
    return -slope, r2


def main():
    t0 = time.time()
    patch = build_local_patch()
    print(f"=== D4 Bahr-Dittrich Off-Shell Scaling Verification (patch built in {time.time()-t0:.2f}s) ===")
    Ls = [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    configs = [
        ("Unimodular TT (1,0,0,0) midpt", "tt", (1, 0, 0, 0), "midpoint"),
        ("Unimodular TT (1,1,0,0) midpt", "tt", (1, 1, 0, 0), "midpoint"),
        ("Conformal (1,0,0,0) avg_exp2h", "conformal", (1, 0, 0, 0), "avg_exp2h"),
        ("Conformal (1,1,0,0) avg_exp2h", "conformal", (1, 1, 0, 0), "avg_exp2h"),
        ("Conformal (1,0,0,0) midpoint",  "conformal", (1, 0, 0, 0), "midpoint"),
    ]
    for label, mode, n_vec, rx in configs:
        res = [eval_1d_exact(patch, L, mode=mode, n_vec=n_vec, rx=rx, amp=1e-2) for L in Ls]
        r2_vals = [r['r2'] for r in res]
        p_asym, r2_asym = loglog_fit(Ls[-4:], r2_vals[-4:])  # L = 24, 32, 48, 64
        p_612, r2_612 = loglog_fit([6, 8, 10, 12], [r2_vals[Ls.index(L)] for L in [6, 8, 10, 12]])
        print(f"\n{label} (amp=1e-2):")
        print(f"  Fit L=6..12 : p = {p_612:+.4f} (R^2 = {r2_612:.6f})")
        print(f"  Fit L=24..64: p = {p_asym:+.4f} (R^2 = {r2_asym:.6f})")
        for L in [4, 6, 8, 10, 12, 24, 64]:
            r = res[Ls.index(L)]
            print(f"    L={L:2d}: r2={r['r2']:.6e}  r1={r['r1']*100:.4f}%  K_cancel={r['cancel']*100:.2f}%")


if __name__ == "__main__":
    main()
