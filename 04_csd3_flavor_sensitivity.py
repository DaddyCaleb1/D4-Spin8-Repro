#!/usr/bin/env python3
"""
04_csd3_flavor_sensitivity.py
S4 CSD(3) neutrino mixing benchmark and NuFIT 6.0 3-sigma sensitivity bands,
explicitly reporting both the angle-only eta band and the combined eta band
with the Delta m^2_21 / Delta m^2_31 3-sigma gate ([0.02684, 0.03284]).
"""
import numpy as np

# NuFIT 6.0 (Normal Ordering) 3-sigma windows
NUFIT6_3SIG = {
    "s12_2": (0.275, 0.345),
    "s23_2": (0.430, 0.596),
    "s13_2": (0.02030, 0.02388),
    "R": (0.02684, 0.03284),  # Delta m^2_21 / Delta m^2_31
}


def csd3_observables(r, eta_deg):
    """Exact Takagi observables for S4 CSD(3) with ua=(0,1,1)^T, ub=(1,3,1)^T."""
    eta = np.deg2rad(eta_deg)
    ua = np.array([0.0, 1.0, 1.0])
    ub = np.array([1.0, 3.0, 1.0])
    M = np.outer(ua, ua) + r * np.exp(1j * eta) * np.outer(ub, ub)
    U, s, _ = np.linalg.svd(M)
    idx = np.argsort(s)
    s = s[idx]
    U = U[:, idx]
    m1, m2, m3 = s
    R = (m2**2 - m1**2) / (m3**2 - m1**2)
    s13_2 = float(np.abs(U[0, 2]) ** 2)
    c13_2 = 1.0 - s13_2
    s12_2 = float(np.abs(U[0, 1]) ** 2 / c13_2)
    s23_2 = float(np.abs(U[1, 2]) ** 2 / c13_2)
    J = float(np.imag(U[0, 1] * U[1, 2] * np.conj(U[0, 2]) * np.conj(U[1, 1])))
    return dict(s12_2=s12_2, s23_2=s23_2, s13_2=s13_2, R=float(R), J=J)


def in_bounds(val, lo_hi):
    return lo_hi[0] <= val <= lo_hi[1]


def main():
    print("=== 04: S4 CSD(3) Flavor Sensitivity & NuFIT 6.0 3-sigma Gates ===")
    b = csd3_observables(0.1000, 120.0)
    print(f"Benchmark (r=0.1000, eta=120.00 deg):")
    print(f"  sin^2 theta_12 = {b['s12_2']:.5f}  (3-sig: {NUFIT6_3SIG['s12_2']})")
    print(f"  sin^2 theta_23 = {b['s23_2']:.5f}  (3-sig: {NUFIT6_3SIG['s23_2']})")
    print(f"  sin^2 theta_13 = {b['s13_2']:.5f}  (3-sig: {NUFIT6_3SIG['s13_2']})")
    print(f"  R = dm21/dm31  = {b['R']:.5f}  (3-sig: {NUFIT6_3SIG['R']})")
    print(f"  J_CP           = {b['J']:+.5f}")

    # 1. Scan eta at fixed r = 0.1000
    etas = np.linspace(90.0, 150.0, 60001)
    eta_angle_only = []
    eta_combined = []
    for eta in etas:
        o = csd3_observables(0.1000, eta)
        a_ok = (
            in_bounds(o["s12_2"], NUFIT6_3SIG["s12_2"])
            and in_bounds(o["s23_2"], NUFIT6_3SIG["s23_2"])
            and in_bounds(o["s13_2"], NUFIT6_3SIG["s13_2"])
        )
        r_ok = in_bounds(o["R"], NUFIT6_3SIG["R"])
        if a_ok:
            eta_angle_only.append(eta)
        if a_ok and r_ok:
            eta_combined.append(eta)

    print(f"\nNuFIT 6.0 3-sigma eta bands at fixed r = 0.1000:")
    print(f"  Angle-only window (s12^2, s23^2, s13^2):     [{min(eta_angle_only):.2f}, {max(eta_angle_only):.2f}] deg")
    print(f"  Combined (+ dm^2_21/dm^2_31 in [0.02684, 0.03284]): [{min(eta_combined):.2f}, {max(eta_combined):.2f}] deg")

    # 2. Scan r at fixed eta = 120.00 deg
    rs = np.linspace(0.080, 0.120, 4001)
    r_angle_only = []
    r_combined = []
    for r in rs:
        o = csd3_observables(r, 120.0)
        a_ok = (
            in_bounds(o["s12_2"], NUFIT6_3SIG["s12_2"])
            and in_bounds(o["s23_2"], NUFIT6_3SIG["s23_2"])
            and in_bounds(o["s13_2"], NUFIT6_3SIG["s13_2"])
        )
        r_ok = in_bounds(o["R"], NUFIT6_3SIG["R"])
        if a_ok:
            r_angle_only.append(r)
        if a_ok and r_ok:
            r_combined.append(r)

    print(f"\nNuFIT 6.0 3-sigma r bands at fixed eta = 120.00 deg:")
    print(f"  Angle-only window: [{min(r_angle_only):.4f}, {max(r_angle_only):.4f}]")
    print(f"  Combined (+ R gate): [{min(r_combined):.4f}, {max(r_combined):.4f}] (binding: sin^2 theta_13)")

    assert abs(min(eta_combined) - 116.93) < 0.05 and abs(max(eta_combined) - 124.02) < 0.05
    print("PASS: 04_csd3_flavor_sensitivity.py")


if __name__ == "__main__":
    main()
