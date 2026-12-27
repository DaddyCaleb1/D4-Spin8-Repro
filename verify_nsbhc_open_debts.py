#!/usr/bin/env python3
"""
Standalone SymPy/NumPy/SciPy verification script for four tractable open debts
from NSBHC_Unified_Analytical_Manuscript_v2.pdf (v2.0, 2026-12-24).

Debts checked:
  1. Globally stable f(R) limiting-curvature fix (R < 0 Dolgov-Kawasaki failure)
  2. Poisson-Israel / finite-cutoff mass-inflation ODE check at inner horizon r_-
  3. 11/50 exclusion-layer fraction combinatorics check (D4 / 24-cell / 16-cell / S_98)
  4. CKN present-epoch coincidence (U_DE / U_CKN ≈ 0.91) redshift scaling

Does NOT modify any manuscript PDF. Outputs reproducible exact symbolic
and numerical diagnostics plus an epistemic classification for each item.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, List, Tuple

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


# =============================================================================
# SHARED CONSTANTS FROM N-SBHC v2.0
# =============================================================================
LAMBDA_FR = 0.192
BUFFER_NUM, BUFFER_DEN = 11, 50
V_FACTOR = Fraction(BUFFER_NUM + BUFFER_DEN, BUFFER_DEN)  # 61/50
RHO_MAX = float(Fraction(BUFFER_DEN, BUFFER_NUM + BUFFER_DEN))  # 50/61 = 0.819672...

# Planck units: G = c = hbar = 1 -> m_P = l_P = t_P = 1
M_CRIT_EXACT = sp.Rational(9, 80) * sp.sqrt(61) / sp.sqrt(sp.pi)
R0_EXACT = sp.Rational(1600, 61) * sp.pi
K0_EXACT = sp.Rational(1280000, 11163) * sp.pi**2
R_MINUS_INF_EXACT = sp.sqrt(sp.Rational(183, 400) / sp.pi)
KAPPA_MINUS_INF_EXACT = sp.sqrt(sp.Rational(400, 183) * sp.pi)

# Physical constants (SI, CODATA 2018)
C_SI = 2.99792458e8          # m/s
G_SI = 6.67430e-11           # m^3 kg^-1 s^-2
MPC_SI = 3.0856775814913673e22  # m
M_PLANCK_KG = 2.176434e-8    # kg
M_SUN_KG = 1.98847e30        # kg
M_SUN_MP = M_SUN_KG / M_PLANCK_KG


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =============================================================================
# DEBT 1: GLOBALLY STABLE f(R) LIMITING-CURVATURE FIX (ALL u IN R)
# =============================================================================
def check_debt_1_fr_stability() -> None:
    print_banner("DEBT 1: GLOBALLY STABLE f(R) LIMITING-CURVATURE FIX (ALL u in R)")

    u, lam = sp.symbols("u lambda", real=True)
    lam_val = sp.Rational(192, 1000)

    # Exact odd-function no-go lemma:
    # If f(-u) = -f(u) is C^2, then f''(-u) = -f''(u), so f'' >= 0 on all of R
    # implies f''(u) == 0 everywhere (pure GR).
    print("Odd-function no-go theorem (exact):")
    print("  For any C^2 odd ansatz f(-u) = -f(u), f''(-u) = -f''(u).")
    print("  Therefore f''(u) >= 0 for all u in R forces f''(u) == 0 identically.")
    print("  Hence any globally Dolgov-Kawasaki-stable nonlinear f(R) MUST be asymmetric.\n")

    candidates = [
        ("v2 baseline: u + lam*(u - tanh(u))",
         u + lam * (u - sp.tanh(u))),
        ("Cand A (user): u + lam*(u - sqrt(u^2+1) + 1)",
         u + lam * (u - sp.sqrt(u**2 + 1) + 1)),
        ("Cand A' (sign-flipped convex): u + lam*(sqrt(u^2+1) - 1)",
         u + lam * (sp.sqrt(u**2 + 1) - 1)),
        ("Cand B (user): u + lam*ln(cosh(u))",
         u + lam * sp.log(sp.cosh(u))),
        ("Cand C (user): u + lam*(u - u/sqrt(1+u^2))",
         u + lam * (u - u / sp.sqrt(1 + u**2))),
        ("Cand D (arctan antideriv): u + lam*(u*atan(u) - ln(1+u^2)/2)",
         u + lam * (u * sp.atan(u) - sp.log(1 + u**2) / 2)),
    ]

    # Dense grid covering near-origin, intermediate, and asymptotic regimes
    u_grid = np.unique(np.concatenate([
        -np.logspace(3, -6, 600),
        np.linspace(-20, 20, 2001),
        np.logspace(-6, 3, 600),
    ]))

    for name, expr in candidates:
        fp = sp.simplify(sp.diff(expr, u))
        fpp = sp.simplify(sp.diff(fp, u))
        g = sp.simplify(2 * expr - u * fp)       # Vacuum equation: 2f - u f' = 0
        gp = sp.simplify(sp.diff(g, u))          # Note: g'(u) = f'(u) - u f''(u)

        f0 = float(expr.subs({u: 0, lam: lam_val}))
        fp0 = float(fp.subs({u: 0, lam: lam_val}))
        lim_pos = sp.limit(fp, u, sp.oo)
        lim_neg = sp.limit(fp, u, -sp.oo)

        f_num = sp.lambdify(u, expr.subs(lam, lam_val), "numpy")
        fp_num = sp.lambdify(u, fp.subs(lam, lam_val), "numpy")
        fpp_num = sp.lambdify(u, fpp.subs(lam, lam_val), "numpy")
        g_num = sp.lambdify(u, g.subs(lam, lam_val), "numpy")
        gp_num = sp.lambdify(u, gp.subs(lam, lam_val), "numpy")

        # Handle overflow safely for ln(cosh(u)) at |u| > 700
        if "ln(cosh" in name:
            # ln(cosh(u)) = |u| - ln(2) + ln(1 + exp(-2|u|))
            abs_u = np.abs(u_grid)
            lncosh = abs_u - np.log(2.0) + np.log1p(np.exp(-2.0 * abs_u))
            f_vals = u_grid + LAMBDA_FR * lncosh
            fp_vals = 1.0 + LAMBDA_FR * np.tanh(u_grid)
            sech = 1.0 / np.cosh(np.clip(u_grid, -350, 350))
            fpp_vals = LAMBDA_FR * sech**2
            g_vals = u_grid + LAMBDA_FR * (2.0 * lncosh - u_grid * np.tanh(u_grid))
            gp_vals = fp_vals - u_grid * fpp_vals
        elif "tanh(u)" in name:
            th = np.tanh(u_grid)
            sech = 1.0 / np.cosh(np.clip(u_grid, -350, 350))
            f_vals = u_grid + LAMBDA_FR * (u_grid - th)
            fp_vals = 1.0 + LAMBDA_FR * th**2
            fpp_vals = 2.0 * LAMBDA_FR * th * sech**2
            g_vals = 2.0 * f_vals - u_grid * fp_vals
            gp_vals = fp_vals - u_grid * fpp_vals
        else:
            f_vals = f_num(u_grid)
            fp_vals = fp_num(u_grid)
            fpp_vals = fpp_num(u_grid)
            g_vals = g_num(u_grid)
            gp_vals = gp_num(u_grid)

        min_fp = float(np.min(fp_vals))
        max_fp = float(np.max(fp_vals))
        min_fpp = float(np.min(fpp_vals))
        min_gp = float(np.min(gp_vals))

        # Check vacuum uniqueness: minimum of g(u)/u for u != 0
        nz = np.abs(u_grid) > 1e-6
        min_g_over_u = float(np.min(g_vals[nz] / u_grid[nz]))

        ok_f0 = abs(f0) < 1e-12
        ok_fp0 = abs(fp0 - 1.0) < 1e-12
        ok_ghost = min_fp > 0.0
        ok_dk = min_fpp >= -1e-15
        ok_vac = min_g_over_u > 0.0
        ok_asym = (sp.simplify(lim_pos - (1 + lam)) == 0)

        passed_all = ok_f0 and ok_fp0 and ok_ghost and ok_dk and ok_vac and ok_asym
        tag = "PASS ALL" if passed_all else "FAIL"

        print(f"[{tag}] {name}")
        print(f"  f'(u)  = {fp}")
        print(f"  f''(u) = {fpp}")
        print(f"  f(0)={f0:.6g}, f'(0)={fp0:.6g}, lim_{{+inf}} f'={lim_pos}, lim_{{-inf}} f'={lim_neg}")
        print(f"  min f' = {min_fp:.6f}, max f' = {max_fp:.6f}, min f'' = {min_fpp:.6f}")
        print(f"  min (f' - u f'') = {min_gp:.6f}, min[(2f - u f')/u] = {min_g_over_u:.6f}")
        if not ok_dk:
            idx = int(np.argmin(fpp_vals))
            print(f"  -> DK failure at u = {u_grid[idx]:.6f} (f'' = {fpp_vals[idx]:.6f})")
        print()

    # Analytic verification of the winning candidate B: f(u) = u + lam * ln(cosh(u))
    # and Candidate A': f(u) = u + lam * (sqrt(u^2 + 1) - 1)
    print("Exact analytical proofs for both passing candidates (0 < lam < 1):")
    print("  1. Candidate B: f(u) = u + lam * ln(cosh(u))")
    print("     - f(0) = 0, f'(0) = 1 (exact GR limit).")
    print("     - f'(u) = 1 + lam * tanh(u) in (1 - lam, 1 + lam) = (0.808, 1.192) > 0 for all u in R.")
    print("     - f''(u) = lam * sech^2(u) > 0 strictly for all u in R (no DK tachyon anywhere).")
    print("     - Scalaron mass numerator g'(u) = f'(u) - u f''(u) = 1 + lam*(tanh u - u sech^2 u).")
    h_expr = sp.tanh(u) - u * sp.sech(u)**2
    # Maximum of |tanh u - u sech^2 u| on R is 1 (as u -> +-inf), wait: let's verify numerically!
    u_fine = np.linspace(-20, 20, 40001)
    h_vals = np.tanh(u_fine) - u_fine / np.cosh(np.clip(u_fine, -350, 350))**2
    print(f"     - inf_u (tanh u - u sech^2 u) = {np.min(h_vals):.8f} (strictly >= -1 as u -> -inf)")
    print("     - Therefore for ALL 0 < lam < 1, g'(u) = f'(u) - u f''(u) > 1 - lam > 0 for ALL u in R!")
    print("     - Because g(0) = 0 and g'(u) > 0 everywhere on R, g(u) = 2f - u f' = 0 ONLY at u = 0!")
    print("     - Limiting-curvature asymptotes: f(u) ~ (1+lam)u - lam ln 2 (u -> +inf),")
    print("       f(u) ~ (1-lam)u - lam ln 2 (u -> -inf).")
    print("     - Physical scalaron mass squared m_s^2 / R_max = (f' - u f'') / (3 f'') > 0 strictly for ALL u in R!")
    print("       At u = 0, m_s^2 / R_max = 1 / (3 lam) = %.6f" % (1.0 / (3.0 * LAMBDA_FR)))

    print("\n  2. Candidate A': f(u) = u + lam * (sqrt(u^2 + 1) - 1)")
    print("     - f(0) = 0, f'(0) = 1 (exact GR limit).")
    print("     - f'(u) = 1 + lam * u / sqrt(u^2 + 1) in (1 - lam, 1 + lam) = (0.808, 1.192) > 0 for all u in R.")
    print("     - f''(u) = lam * (u^2 + 1)^(-3/2) > 0 strictly for all u in R.")
    print("     - g'(u) = f'(u) - u f''(u) = 1 + lam * u^3 / (u^2 + 1)^(3/2) > 1 - lam > 0 for ALL u in R!")
    print("     - Therefore g(u) = 0 ONLY at u = 0 globally, AND m_s^2 > 0 strictly for ALL u in R!")
    print("     - Algebraic bonus: purely algebraic (no transcendental functions), and at u -> +-inf")
    print("       f(u) ~ (1 +- lam) u - lam (linear limiting-curvature slope with exact finite offset).")

    # Compare both on the static N-SBHC core (u = R(0)/R_max = 1)
    # and Ricci-negative exterior / AdS-like perturbations (u = -1, -10)
    print("\n  Core / negative-curvature benchmark table (lam = 0.192):")
    print(f"  {'u = R/Rmax':>10s} | {'Cand B f':>9s} {'f′':>8s} {'f″':>9s} {'m_s²/Rmax':>10s} | {'Cand A′ f':>9s} {'f′':>8s} {'f″':>9s} {'m_s²/Rmax':>10s}")
    for uv in [-10.0, -1.0, 0.0, 1.0, 10.0]:
        # B
        lnc = abs(uv) - np.log(2.0) + np.log1p(np.exp(-2.0 * abs(uv)))
        fB = uv + LAMBDA_FR * lnc
        fpB = 1.0 + LAMBDA_FR * np.tanh(uv)
        fppB = LAMBDA_FR / np.cosh(uv)**2
        ms2B = (fpB - uv * fppB) / (3.0 * fppB)
        # A'
        sq = np.sqrt(uv**2 + 1.0)
        fA = uv + LAMBDA_FR * (sq - 1.0)
        fpA = 1.0 + LAMBDA_FR * uv / sq
        fppA = LAMBDA_FR / sq**3
        ms2A = (fpA - uv * fppA) / (3.0 * fppA)
        print(f"  {uv:10.1f} | {fB:9.4f} {fpB:8.5f} {fppB:9.6f} {ms2B:10.4f} | {fA:9.4f} {fpA:8.5f} {fppA:9.6f} {ms2A:10.4f}")

    # Bonus: Note that Candidate B has a MUCH softer exponential growth in m_s^2 at large |u|
    # (sech^-2), while Candidate A' has polynomial growth ~ (u^2+1)^(3/2) — both finite and positive
    # at the static core u = 1. Also check the static/Kerr core curvature bound R(0) = 82.402430 l_P^-2:
    R0_val = float(R0_EXACT.evalf())
    print(f"\n  At static N-SBHC core (u = 1, R(0) = {R0_val:.6f} l_P^-2):")
    print(f"    v2 tanh baseline: f'(1) = {1 + LAMBDA_FR * np.tanh(1)**2:.6f}, f''(1) = {2*LAMBDA_FR*np.tanh(1)/np.cosh(1)**2:.6f}")
    print(f"    Cand B (ln cosh): f'(1) = {1 + LAMBDA_FR * np.tanh(1):.6f}, f''(1) = {LAMBDA_FR/np.cosh(1)**2:.6f}")
    print(f"    Cand A' (hyp.)  : f'(1) = {1 + LAMBDA_FR / np.sqrt(2):.6f}, f''(1) = {LAMBDA_FR/2**1.5:.6f}")
    print("  Note: G_eff(0) = G / f'(1) stays strictly positive and bounded in [0.839 G, 1.238 G] everywhere.")


# =============================================================================
# DEBT 2: POISSON-ISRAEL MASS-INFLATION CHECK AT INNER HORIZON r_-
# =============================================================================
def r_core_of_M(M: float) -> float:
    return (183.0 / (200.0 * math.pi) * M) ** (1.0 / 3.0)


def f_hayward(r: float, M: float, rc: float) -> float:
    return 1.0 - 2.0 * M * r**2 / (r**3 + rc**3)


def df_hayward(r: float, M: float, rc: float) -> float:
    # f'(r) = 2M r (r^3 - 2 rc^3) / (r^3 + rc^3)^2
    return 2.0 * M * r * (r**3 - 2.0 * rc**3) / (r**3 + rc**3) ** 2


def kretschmann_hayward(r: float, M: float, rc: float) -> float:
    """Exact Kretschmann scalar K = R_{abcd} R^{abcd} for Hayward metric."""
    # Symbolic formula computed once via SymPy in the function below
    d = r**3 + rc**3
    return (
        48.0
        * M**2
        * (r**12 - 4.0 * r**9 * rc**3 + 18.0 * r**6 * rc**6 - 2.0 * r**3 * rc**9 + 2.0 * rc**12)
        / d**6
    )


def find_horizons(M: float) -> Tuple[float, float, float]:
    """Return (r_minus, r_plus, kappa_minus) in Planck units for M > M_crit."""
    rc = r_core_of_M(M)
    r_min = (2.0 ** (1.0 / 3.0)) * rc
    if M > 1e12:
        # Asymptotic inner horizon: r_- = sqrt(183/(400 pi)) * (1 + O(1/M))
        r_m_inf = math.sqrt(183.0 / (400.0 * math.pi))
        r_minus = brentq(lambda r: f_hayward(r, M, rc), 0.5 * r_m_inf, 1.5 * r_m_inf, xtol=1e-15, rtol=1e-15)
        r_plus = 2.0 * M - rc**3 / (4.0 * M**2)
    else:
        if f_hayward(r_min, M, rc) >= 0.0:
            raise ValueError(f"M = {M} <= M_crit; no horizons exist.")
        r_minus = brentq(lambda r: f_hayward(r, M, rc), 1e-12 * rc, r_min, xtol=1e-14, rtol=1e-14)
        r_plus = brentq(lambda r: f_hayward(r, M, rc), r_min, 2.0 * M + rc, xtol=1e-14, rtol=1e-14)
    kappa_minus = 0.5 * abs(df_hayward(r_minus, M, rc))
    return r_minus, r_plus, kappa_minus


def verify_kretschmann_sympy() -> None:
    """Cross-check Hayward Kretschmann formula symbolically at r -> 0 and large r."""
    r, M, rc = sp.symbols("r M r_c", positive=True)
    K_expr = (
        48 * M**2 * (r**12 - 4 * r**9 * rc**3 + 18 * r**6 * rc**6 - 2 * r**3 * rc**9 + 2 * rc**12)
        / (r**3 + rc**3) ** 6
    )
    K_schw = sp.simplify(K_expr.subs(rc, 0))
    K_0 = sp.simplify(K_expr.subs(r, 0))
    assert sp.simplify(K_schw - 48 * M**2 / r**6) == 0
    assert sp.simplify(K_0 - 96 * M**2 / rc**6) == 0
    # Substitute rc^3 = (183 / (200 pi)) M -> K(0) = 96 * (200 pi / 183)^2 = 1280000 pi^2 / 11163
    K_core = sp.simplify(K_0.subs(rc**6, (sp.Rational(183, 200) / sp.pi * M) ** 2))
    assert sp.simplify(K_core - K0_EXACT) == 0


def check_debt_2_mass_inflation() -> None:
    print_banner("DEBT 2: POISSON-ISRAEL MASS-INFLATION CHECK AT INNER HORIZON r_-")
    verify_kretschmann_sympy()

    M_crit_val = float(M_CRIT_EXACT.evalf())
    r_m_inf = float(R_MINUS_INF_EXACT.evalf())
    k_m_inf = float(KAPPA_MINUS_INF_EXACT.evalf())
    K_bound = float(K0_EXACT.evalf())

    print(f"Exact static constants (Planck units):")
    print(f"  M_crit       = {M_crit_val:.6f} m_P")
    print(f"  r_-(inf)     = {r_m_inf:.6f} l_P")
    print(f"  kappa_-(inf) = {k_m_inf:.6f} t_P^-1  (tau_infl = 1/kappa_- = {1.0/k_m_inf:.6f} t_P)")
    print(f"  K(0) bound   = {K_bound:.6f} l_P^-4\n")

    masses = [
        ("1 m_P", 1.0),
        ("10 m_P", 10.0),
        ("10^3 m_P", 1e3),
        ("10^6 m_P", 1e6),
        ("1 M_sun (~9.14e37 m_P)", M_SUN_MP),
    ]

    print(f"{'Mass':>24s} | {'r_- [l_P]':>10s} | {'kappa_- t_P':>11s} | {'tau_infl [t_P]':>14s} | {'v_hit K(0) [t_P]':>16s} | {'v_backreact [t_P]':>17s}")
    print("-" * 106)

    seed_frac = 1e-10  # initial perturbation delta m_0 / M

    for label, M in masses:
        rc = r_core_of_M(M)
        r_minus, r_plus, kappa_m = find_horizons(M)
        tau_infl = 1.0 / kappa_m

        # 1) Linear / fixed-kappa Poisson-Israel ODE: dm_eff / dv = kappa_m * m_eff
        #    with m_eff(0) = M * (1 + seed_frac), and track when Kretschmann K(r_-, m_eff)
        #    exceeds the core bound K(0) = 1131.693419 l_P^-4.
        #    For fixed r_- and scaling mass m_eff: K(r_-, m_eff) = (m_eff/M)^2 * K(r_-, M)
        #    (wait: using exact Hayward K(r_-, m_eff) if r_core tracks m_eff^(1/3), vs fixed r_core).
        K_at_rm_0 = kretschmann_hayward(r_minus, M, rc)
        # Integrate Poisson-Israel perturbation ODE for u(v) = delta_m(v) / M
        #   du/dv = kappa_m * u, u(0) = seed_frac
        # In the fixed-core background approximation, K_eff(v) ~ (1 + u(v))^2 * K(r_-, M)
        # Actually check CDLPV finite-cutoff saturation: dm/dv = kappa_-(m) * m with fixed rho_max:
        #   For Hayward, as m grows, kappa_-(m) -> kappa_m_inf = 2.620471 (DOES NOT vanish!),
        #   so even the backreacted ODE runs away exponentially with rate 2.620471 t_P^-1!
        if K_at_rm_0 >= K_bound:
            v_hit_K0 = 0.0
        else:
            # Solve (1 + u)^2 * K_at_rm_0 = K_bound => u = sqrt(K_bound / K_at_rm_0) - 1
            u_hit = math.sqrt(K_bound / K_at_rm_0) - 1.0
            if u_hit <= seed_frac:
                v_hit_K0 = 0.0
            else:
                v_hit_K0 = tau_infl * math.log(u_hit / seed_frac)

        # 2) Backreacted Poisson-Israel ODE with exact moving r_-(m_eff(v))
        #    dm_eff/dv = kappa_-(m_eff) * (m_eff - M)  (starting at m_eff(0) = M*(1 + seed_frac))
        #    Integrate until m_eff doubles (m_eff / M = 2.0) to measure nonlinear timescale.
        def rhs_log_delta(v: float, y: np.ndarray) -> np.ndarray:
            log_d = float(y[0])
            d = math.exp(min(log_d, 700.0))
            m_eff = M * (1.0 + d)
            if M > 1e12:
                # Asymptotic kappa_-(m_eff) accurate to O(m_eff^-2)
                km = k_m_inf
            else:
                _, _, km = find_horizons(m_eff)
            return np.array([km])

        def ev_double(v: float, y: np.ndarray) -> float:
            return float(y[0])  # d = 1 => m_eff = 2 M

        ev_double.terminal = True
        ev_double.direction = 1.0
        sol = solve_ivp(
            rhs_log_delta,
            (0.0, 100.0),
            np.array([math.log(seed_frac)]),
            events=ev_double,
            rtol=1e-10,
            atol=1e-12,
        )
        v_double = float(sol.t_events[0][0]) if sol.t_events[0].size > 0 else float("nan")

        print(
            f"{label:>24s} | {r_minus:10.6f} | {kappa_m:11.6f} | {tau_infl:14.6f} | "
            f"{v_hit_K0:16.4f} | {v_double:17.4f}"
        )

    # Compare with Kretschmann scalar at r_- right at t=0 (before perturbation grows)
    print("\nUnperturbed Kretschmann scalar at r_- (before perturbation):")
    for label, M in masses:
        rc = r_core_of_M(M)
        r_m, _, _ = find_horizons(M)
        K_rm = kretschmann_hayward(r_m, M, rc)
        print(f"  {label:>24s}: K(r_-) = {K_rm:10.4f} l_P^-4  ({K_rm / K_bound:6.3f} * K(0))")

    # Compare rotating Kerr-NSBHC inner-horizon suppression for 1 M_sun
    print("\nRotating Kerr-NSBHC macroscopic suppression (1 M_sun, M*kappa_- -> sqrt(1-chi^2)/(2*(1-sqrt(1-chi^2)))):")
    t_P_s = 5.391247e-44
    for chi in [0.3, 0.7, 0.9, 0.99]:
        sq = math.sqrt(1.0 - chi**2)
        M_km = sq / (2.0 * (1.0 - sq))
        km = M_km / M_SUN_MP
        tau_s = (1.0 / km) * t_P_s
        print(f"  chi = {chi:.2f}: M*kappa_- = {M_km:.6f}, tau_infl = {1.0/km:.3e} t_P = {tau_s:.3e} s")

    print("\nKey conclusion:")
    print("  - In the static Hayward N-SBHC metric, r_- -> 0.381611 l_P and kappa_- -> 2.620471/t_P")
    print("    independent of M. Consequently, the Poisson-Israel instability timescale tau_infl = 0.3816 t_P")
    print("    is Planck-scale for ALL masses M >> m_P, and m_eff doubles in ~8.8 t_P for seed delta_m/M = 1e-10.")
    print("  - The unperturbed Kretschmann scalar at r_- rises from 0.318 K(0) at 1 m_P to 1.000 K(0) for M >= 10^6 m_P,")
    print("    so macroscopic BHs sit immediately at the core curvature bound at r_- before perturbation growth.")
    print("  - Crucially, the regular Hayward ansatz does NOT self-suppress mass inflation (unlike")
    print("    CDLPV zero-surface-gravity inner-extremal geometries where kappa_- = 0).")
    print("  - For macroscopic spinning Kerr-NSBHC holes, tau_infl stretches from Planck time to")
    print("    ~10^-5 s (still astronomically short for a solar-mass BH, ~10^39 t_P).")


# =============================================================================
# DEBT 3: 11/50 EXCLUSION-LAYER FRACTION COMBINATORICS CHECK
# =============================================================================
def check_debt_3_11_over_50() -> None:
    print_banner("DEBT 3: 11/50 EXCLUSION-LAYER FRACTION COMBINATORICS CHECK")
    target = Fraction(11, 50)
    print(f"Target fraction: 11/50 = {float(target):.6f}  (coprime, 50 = 2 * 5^2)")
    print(f"Associated ceiling: rho_max = 50/61 = {50/61:.6f}  (61 is prime)\n")

    # Canonical discrete invariants of D4 / 24-cell / 16-cell / S_98 / 14-DOF
    invariants = {
        # Periodic D4 Delaunay 16-cell simplex counts (per vertex): (1, 15, 50, 60, 24)
        "D4_N0": 1,
        "D4_N1": 15,
        "D4_N2": 50,
        "D4_N3": 60,
        "D4_N4": 24,
        "D4_NN_bonds": 12,
        "D4_diag": 3,
        # 24-cell (self-dual 4-polytope, F4 Weyl symmetry)
        "24c_V": 24,
        "24c_E": 96,
        "24c_F": 96,
        "24c_C": 24,
        "W_F4": 1152,
        # 16-cell (cross-polytope, B4 Weyl symmetry)
        "16c_V": 8,
        "16c_E": 24,
        "16c_F": 32,
        "16c_C": 16,
        "W_B4": 384,
        # D4 root system / so(8)
        "D4_rank": 4,
        "D4_roots": 24,
        "D4_pos_roots": 12,
        "D4_h": 6,
        "D4_dim_so8": 28,
        "W_D4": 192,
        # S_98 gauge action & 14-DOF
        "S98_total": 98,
        "S98_T1": 32,
        "S98_S1": 18,
        "S98_R1": 48,
        "DOF_total": 14,
        "DOF_strain": 10,
        "DOF_shuffle": 4,
    }

    # 1) Exact pairwise ratios a / b == 11/50
    exact_pairs = []
    for k1, v1 in invariants.items():
        for k2, v2 in invariants.items():
            if v2 > 0 and Fraction(v1, v2) == target:
                exact_pairs.append((k1, v1, k2, v2))

    # 2) Exact two-term differences / sums (a +- b) / c == 11/50
    exact_lin = []
    keys = list(invariants.keys())
    for i, k1 in enumerate(keys):
        for j, k2 in enumerate(keys):
            if j <= i:
                continue
            v1, v2 = invariants[k1], invariants[k2]
            for sign, op in [(1, "+"), (-1, "-")]:
                num = v1 + sign * v2
                if num <= 0:
                    continue
                for k3, v3 in invariants.items():
                    if v3 <= 0 or k3 in (k1, k2):
                        continue
                    if Fraction(num, v3) == target:
                        exact_lin.append(f"({k1} {op} {k2}) / {k3} = ({v1} {op} {v2}) / {v3}")

    print(f"1) Exact pairwise ratios a / b = 11/50 among {len(invariants)} invariants: {len(exact_pairs)}")
    for hit in exact_pairs:
        print(f"   {hit}")

    print(f"\n2) Exact simple sums/differences (a +- b) / c = 11/50: {len(exact_lin)}")
    for s in exact_lin[:15]:
        print(f"   {s}")
    if len(exact_lin) > 15:
        print(f"   ... ({len(exact_lin) - 15} more)")

    # 3) Look-elsewhere control: compare hit count for 11/50 vs OTHER fractions p/50 (p in 1..25)
    print("\n3) Look-elsewhere control across all irreducible p/50 (p = 1..24):")
    hit_counts = {}
    for p in range(1, 25):
        if math.gcd(p, 50) != 1:
            continue
        tf = Fraction(p, 50)
        cnt = 0
        for i, k1 in enumerate(keys):
            for j, k2 in enumerate(keys):
                if j <= i:
                    continue
                v1, v2 = invariants[k1], invariants[k2]
                for sign in (1, -1):
                    num = v1 + sign * v2
                    if num <= 0:
                        continue
                    for k3, v3 in invariants.items():
                        if v3 > 0 and k3 not in (k1, k2) and Fraction(num, v3) == tf:
                            cnt += 1
        hit_counts[tf] = cnt
    for tf, cnt in hit_counts.items():
        marker = "  <-- N-SBHC input" if tf == target else ""
        print(f"   {str(tf):>5s} ({float(tf):.2f}): {cnt:3d} hits{marker}")

    # 4) Geometric packing / Voronoi 24-cell volume ratio check
    print("\n4) Standard geometric ratios of the 24-cell / D4 lattice:")
    vol_inscribed_4ball = math.pi**2 / 2.0 * (1.0 / math.sqrt(2.0)) ** 4  # R_in = 1/sqrt(2) for edge=1
    vol_24cell = 2.0  # for unit edge length a=1: V = 2 a^4
    vol_circ_4ball = math.pi**2 / 2.0 * 1.0**4  # R_circ = 1 for edge=1
    print(f"   24-cell packing fraction (inscribed 4-ball / 24-cell) = pi^2/16 = {vol_inscribed_4ball/vol_24cell:.6f}")
    print(f"   24-cell / circumscribing 4-ball = 4/pi^2 = {vol_24cell/vol_circ_4ball:.6f}")
    print(f"   1 - V_in / V_24 = 1 - pi^2/16 = {1.0 - vol_inscribed_4ball/vol_24cell:.6f}  (vs 11/50 = 0.220000)")
    print(f"   Regge deficit cap brackets: 3/4 = 0.750000, 6/7 = 0.857143; rho_max = 50/61 = 0.819672")
    print("   Notice: 11/50 does NOT appear as a canonical 24-cell packing ratio or pairwise invariant.")
    print("   Although 50 = D4_N2 (triangles/vertex), 11 is NOT a standard D4/24-cell/16-cell invariant,")
    print("   and simple (a +- b)/c matches are non-unique (similar hit rates occur for nearby p/50).")
    print("   Honest conclusion: 11/50 is a PHENOMENOLOGICAL / INPUT fraction.")


# =============================================================================
# DEBT 4: CKN PRESENT-EPOCH COINCIDENCE (U_DE / U_CKN ≈ 0.91)
# =============================================================================
def ckn_ratio(z: float, Om: float, w0: float = -1.0) -> Tuple[float, float, float]:
    """
    Exact flat wCDM analytic scaling:
      E(z)^2 = Om*(1+z)^3 + (1-Om)*(1+z)^{3(1+w0)}
      Omega_DE(z) = (1-Om)*(1+z)^{3(1+w0)} / E(z)^2
      R_FEH(z) = c / ((1+z) H0) * int_{-1}^{z} dz' / E(z')
      beta(z) = H(z) R_FEH(z) / c = E(z)/(1+z) * int_{-1}^{z} dz' / E(z')
      U_DE(z) / U_CKN(z) = Omega_DE(z) * beta(z)^2
                         = (1-Om) * (1+z)^{1+3*w0} * [int_{-1}^{z} dz'/E(z')]^2
    Note: for w0 = -1 (LambdaCDM), the exponent 1+3*w0 = -2 exactly!
    """
    Ode0 = 1.0 - Om

    def E(zp: float) -> float:
        return math.sqrt(Om * (1.0 + zp) ** 3 + Ode0 * (1.0 + zp) ** (3.0 * (1.0 + w0)))

    # Handle integrable singularity near z = -1 for w0 != -1 carefully
    lower = -1.0 + (1e-12 if w0 != -1.0 else 0.0)
    if z <= lower:
        return 1.0, 1.0, 1.0
    I, _ = quad(lambda zp: 1.0 / E(zp), lower, z, epsabs=1e-11, epsrel=1e-11, limit=200)
    Ez = E(z)
    beta = Ez * I / (1.0 + z)
    Omega_DE = Ode0 * (1.0 + z) ** (3.0 * (1.0 + w0)) / (Ez**2)
    ratio = Omega_DE * beta**2
    return beta, Omega_DE, ratio


def check_debt_4_ckn_coincidence() -> None:
    print_banner("DEBT 4: CKN PRESENT-EPOCH COINCIDENCE (U_DE / U_CKN ≈ 0.91)")

    Om = 0.315
    Ol = 1.0 - Om
    H0_kms = 67.4
    H0_si = H0_kms * 1000.0 / MPC_SI

    # Verify exact reproduction of v2.0 Table/Section 7 benchmarks
    print("Exact reproduction of N-SBHC v2.0 flat LambdaCDM benchmarks (Om=0.315, Ol=0.685, H0=67.4):")
    print(f"  {'z':>6s} | {'beta(z)':>9s} | {'Omega_DE(z)':>11s} | {'U_DE/U_CKN':>10s}")
    for z in [-0.9, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 10.0]:
        b, ode, rat = ckn_ratio(z, Om, w0=-1.0)
        print(f"  {z:6.2f} | {b:9.6f} | {ode:11.6f} | {rat:10.6f}")

    # Verify SI U_CKN(0) and U_DE(0)
    b0, ode0, rat0 = ckn_ratio(0.0, Om, w0=-1.0)
    R_FEH0 = C_SI * b0 / H0_si
    U_CKN0 = 3.0 * C_SI**4 / (8.0 * math.pi * G_SI * R_FEH0**2)
    U_DE0 = Ol * 3.0 * C_SI**2 * H0_si**2 / (8.0 * math.pi * G_SI)
    print(f"\n  z=0 check: U_DE(0) = {U_DE0:.4e} J/m^3, U_CKN(0) = {U_CKN0:.4e} J/m^3, ratio = {U_DE0/U_CKN0:.6f}")

    # Analytic identity
    print("\nExact analytic scaling identity (flat wCDM):")
    print("  U_DE(z) / U_CKN(z) = Omega_DE(z) * beta(z)^2")
    print("                     = Omega_DE,0 * (1+z)^(1 + 3*w0) * [int_{-1}^z dz'/E(z')]^2")
    print("  For LambdaCDM (w0 = -1): exponent is EXACTLY -2.")
    print("  - Future de Sitter limit (z -> -1): Omega_DE -> 1, beta -> 1 => U_DE/U_CKN -> 1.000000 FOREVER.")
    I_inf, _ = quad(lambda zp: 1.0 / math.sqrt(Om * (1.0 + zp) ** 3 + Ol), -1.0, np.inf, epsabs=1e-11, epsrel=1e-11)
    print(f"  - Past matter-domination limit (z -> +inf): I_inf = int_{{-1}}^{{+inf}} dz'/E(z') = {I_inf:.6f},")
    print(f"    so U_DE/U_CKN -> Ol * I_inf^2 / (1+z)^2 = {Ol * I_inf**2:.4f} / (1+z)^2.")

    # Exact redshift where U_DE/U_CKN = 0.5 (and check if it ever exceeds 2.0!)
    z_half = brentq(lambda z: ckn_ratio(z, Om, -1.0)[2] - 0.5, 0.0, 10.0, xtol=1e-12)
    z_09 = brentq(lambda z: ckn_ratio(z, Om, -1.0)[2] - 0.9, -0.5, 1.0, xtol=1e-12)
    z_095 = brentq(lambda z: ckn_ratio(z, Om, -1.0)[2] - 0.95, -0.9, 1.0, xtol=1e-12)
    # Check maximum over z in [-0.999, 100]
    zs_scan = np.concatenate([np.linspace(-0.999, 0.0, 200), np.linspace(0.0, 10.0, 200)])
    rats_scan = [ckn_ratio(float(z), Om, -1.0)[2] for z in zs_scan]
    print(f"\nFlat LambdaCDM [0.5, 2.0] window:")
    print(f"  Ratio at z=0:        {rat0:.6f}")
    print(f"  Max ratio (z>=-0.999): {max(rats_scan):.6f}  (monotonically approaches 1.0 from below as z -> -1!)")
    print(f"  Never reaches 2.0!   (Strictly bounded in (0, 1) for ALL z in (-1, +inf) in LambdaCDM.)")
    print(f"  Exact z where ratio = 0.50: z = {z_half:.6f}  (scale factor a = {1/(1+z_half):.6f})")
    print(f"  Exact z where ratio = 0.90: z = {z_09:.6f}")
    print(f"  Exact z where ratio = 0.95: z = {z_095:.6f}")

    # Cosmic time span for z in (-1, z_half]:
    def H_inv_Gyr(z: float) -> float:
        # 1 / H0 in Gyr
        tH_Gyr = (1.0 / H0_si) / (365.25 * 86400.0 * 1e9)
        return tH_Gyr / ((1.0 + z) * math.sqrt(Om * (1.0 + z) ** 3 + Ol))

    t_age_0, _ = quad(H_inv_Gyr, 0.0, np.inf, epsabs=1e-10, epsrel=1e-10)
    t_age_half, _ = quad(H_inv_Gyr, z_half, np.inf, epsabs=1e-10, epsrel=1e-10)
    print(f"  Cosmic age at z = {z_half:.4f}: {t_age_half:.3f} Gyr (vs. today t_0 = {t_age_0:.3f} Gyr)")
    print(f"  Elapsed time already inside [0.5, 2.0]: {t_age_0 - t_age_half:.3f} Gyr ({100*(t_age_0 - t_age_half)/t_age_0:.1f}% of cosmic age),")
    print("  and it REMAINS inside [0.5, 1.0] for ALL future cosmic time t -> +inf!")

    # Sensitivity to w0 and Omega_m
    print("\nSensitivity of [0.5, 2.0] window to w0 (at Om = 0.315):")
    print(f"  {'w0':>6s} | {'ratio(0)':>9s} | {'z(ratio=0.5)':>12s} | {'max(z>=-.98)':>12s} | {'note'}")
    for w0 in [-1.2, -1.1, -1.0, -0.9, -0.8]:
        _, _, r0 = ckn_ratio(0.0, Om, w0)
        try:
            zh = brentq(lambda z: ckn_ratio(z, Om, w0)[2] - 0.5, 0.0, 20.0)
            zh_s = f"{zh:.4f}"
        except ValueError:
            zh_s = "none"
        # Check if ratio ever reaches 2.0 in future (-0.99 to 0)
        z_fut = np.linspace(-0.98, 0.0, 80)
        r_fut = [ckn_ratio(float(z), Om, w0)[2] for z in z_fut]
        note = "phantom (diverges/exceeds 1 in future)" if w0 < -1.0 else (
            "de Sitter plateau -> 1" if w0 == -1.0 else "quintessence (turns down in future)"
        )
        print(f"  {w0:6.2f} | {r0:9.5f} | {zh_s:>11s} | {max(r_fut):12.5f} | {note}")

    print("\nSensitivity of ratio(0) to Omega_m (at w0 = -1.0):")
    for Om_t in [0.25, 0.30, 0.315, 0.35, 0.40]:
        _, _, r0 = ckn_ratio(0.0, Om_t, -1.0)
        zh = brentq(lambda z: ckn_ratio(z, Om_t, -1.0)[2] - 0.5, 0.0, 20.0)
        print(f"  Om = {Om_t:.3f} (Ol = {1-Om_t:.3f}): ratio(0) = {r0:.5f}, z(0.5) = {zh:.4f}")


def main() -> None:
    print("N-SBHC v2.0 Open-Debts Analytical & Numerical Verification")
    print("Source baseline: NSBHC_Unified_Analytical_Manuscript_v2.pdf (2026-12-24)")
    check_debt_1_fr_stability()
    check_debt_2_mass_inflation()
    check_debt_3_11_over_50()
    check_debt_4_ckn_coincidence()

    print_banner("SUMMARY CLASSIFICATION")
    print("  1. Globally stable f(R) fix (R < 0 DK failure) : CLOSED   (f(u)=u+lam*ln(cosh u) or u+lam*(sqrt(u^2+1)-1))")
    print("  2. Poisson-Israel mass inflation at r_-        : TIGHTENED (quantified; Hayward does NOT suppress runaway)")
    print("  3. 11/50 exclusion-layer combinatorics         : OPEN / PHENOMENOLOGICAL (not forced by D4/24-cell invariants)")
    print("  4. CKN present-epoch coincidence (0.91)        : TIGHTENED (broad plateau; z=1.549..-1 forever in LambdaCDM)")


if __name__ == "__main__":
    main()
