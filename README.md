# D4 / Spin(8) Lattice Reproducibility Bundle (`d4_spin8_repro`)

Standalone Python verification suite accompanying `D4_Chiral_Fermion_Gauge_Addon_v3.pdf` and `D4_Pure_Regge_Gravity_Addon_v2.pdf`. All scripts run offline using standard Python 3 (`numpy`, `sympy`).

## Quick Start

```bash
python3 d4_spin8_repro/run_all.py
```

## Scripts

1. `01_d4_geometry_and_symanzik.py` — D4 nearest-neighbor root geometry (24 roots), planar Wilson-loop translation-class counts per site, exact SymPy Taylor expansion of `Tr Pi(q*n)` to `O(k^6)`, and honest audit of the `H_1` loop-normalization discrepancy.
2. `02_d5_causal_operators_and_dw.py` — 5D D5 orbit moments (`S_1, S_{2,4c}, S_{2,ax}, S_3`), exact rational isotropy verification for `L_{6-design}` and `L_{2-shell}`, global analytical Cauchy-Schwarz bound for the non-negative scalar Euclidean Laplacian, sampled Wick-rotated BZ scan, and `N_5 = 81` open-boundary domain-wall chirality check.
3. `03_regge_schur_and_gauge_fix.py` — Unit-bond D4 scale anchor (`a_eq = 1/sqrt(2) l_P`, `d_nn = 1.0000 l_P`, `M_UV = 1.7266e19 GeV`), F4 root-weight sum (`48`), and instanton action (`S_inst = 96*pi`).
4. `04_csd3_flavor_sensitivity.py` — S4 CSD(3) benchmark (`r = 0.1000, eta = 120.00 deg`) with NuFIT 6.0 3-sigma scans reporting **both** the angle-only `eta` window (`[109.61, 128.48]` deg) and the combined `eta` window with the `Delta m^2_21 / Delta m^2_31 in [0.02684, 0.03284]` gate (`[116.93, 124.02]` deg).
5. `05_spin10_no_go_checks.py` — Exact checks for the 3-part `Spin(10) 16_L` no-go theorem (anomaly traces `(+8, +2, +2)`, coset count `16`, and finite-separation `exp(-m_eff * d)` overlap scaling).

## Reconciled Note on Symanzik `H_1` Loop Normalization

- **Read-only PDF audit:** `D4_Spin8_Lattice_Revised_35pp_v2.pdf` does not specify `T_1`, `S_1`, `H_1`, `98`, `22/387`, `7/774`, or `41/336`. `D4_Chiral_Fermion_Gauge_Addon_v3.pdf` Eq. (11) quotes `T_1 - (22/387) S_1 - (7/774) H_1` as a 98-loop-per-site action without giving an explicit vertex list for `H_1`, and Remark 4.1 flags the discrepancy with `T_1 - (41/336) S_1 - (1/336) H_1`.
- **Exact planar D4 translation-class counts per site:**
  - `T_1` (equilateral triangles, `|S|^2 = 3/4`): **32**
  - `S_1` (planar squares, `|S|^2 = 4`): **18**
  - `R_1` (planar 60°–120° rhombi, `|S|^2 = 3`): **48** (`32 + 18 + 48 = 98` loops/site)
  - `H_1` (planar regular `A_2` hexagons, `|S|^2 = 27`): **16** (`32 + 18 + 16 = 66` loops/site)
- **Exact SymPy results on `Tr Pi(q*n)`:**
  - Unnormalized 66-loop `(T_1, S_1, H_1)` solution (`c_4 = 0, c_6(1000) - c_6(1100) = 0`): `T_1 - (13/12) S_1 + (1/18) H_1`.
  - Unnormalized 98-loop `(T_1, S_1, R_1)` solution (`c_4 = 0, c_6(1000) - c_6(1100) = 0`): `T_1 - (17/60) S_1 + (1/10) R_1`.
  - `T_1 - (22/387) S_1 - (7/774) H_1` hits the exact integer `c_2 = 8` in the 66-loop `(T_1, S_1, H_1)` basis (`c_4 = 211/516`), with coefficient ratio `a/b = 44/7`.
  - `T_1 - (41/336) S_1 - (1/336) H_1` gives `c_2 = 195/28` and `c_4 = 31/112` in the same 66-loop basis, with coefficient ratio `a/b = 41`.
  - Because `44/7 != 41`, the two quoted actions are **not** simply a multiplicative `H_1` rescaling of each other; resolving which exact loop/operator convention produced Eq. (11) requires the original unprinted derivation of `H_1`.

## Global Analytical Cauchy-Schwarz Bound (Scalar Lattice Laplacian)

For any isotropic scalar lattice Laplacian with non-negative weights `w_s >= 0` and inversion-symmetric shells `S_s`,
$$L(k) = \sum_s w_s \sum_{v \in S_s} \bigl(1 - \cos(k \cdot v)\bigr), \qquad m_2 = \sum_s w_s \sum_{v \in S_s} v_\mu^2,$$
define the continuum-normalized Euclidean dispersion $\omega_E^2(k) = \frac{2}{m_2} L(k) = |k|^2 + O(k^4)$. For any unit vector $\hat{n}$ and any $k$ with $L(k) > 0$, Cauchy-Schwarz and the identity $\sin^2 x = (1 - \cos x)(1 + \cos x) \le 2(1 - \cos x)$ give:
$$|\hat{n}\cdot \nabla L(k)|^2 \le \Bigl(\sum_{s,v} w_s (\hat{n}\cdot v)^2\Bigr)\Bigl(\sum_{s,v} w_s \sin^2(k\cdot v)\Bigr) \le m_2 \cdot 2 L(k) = m_2^2 \omega_E^2(k).$$
Since $\nabla \omega_E = \nabla L / (m_2 \omega_E)$, dividing by $m_2^2 \omega_E^2(k)$ proves $|\nabla \omega_E(k)| \le 1$ globally across the Brillouin zone.

**Scope distinction:** This proof applies strictly to the continuous-energy Euclidean scalar Laplacian $\omega_E(k)$ with $w_s \ge 0$. Under Wick rotation $k_0 = i\omega$ of the discrete 5D pole equation $L(i\omega, k_\perp) = 0$, $\sin^2 x \le 2(1 - \cos x)$ does not directly govern $\sinh^2(\omega v_0)$; therefore, Wick-rotated causality of `L_{6-design}` and `L_{2-shell}` (and the full Wilson/gauge operator spectrum) remains verified by numerical BZ sampling.
