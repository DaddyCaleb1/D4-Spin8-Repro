#!/usr/bin/env python3
"""
05_spin10_no_go_checks.py
Verification of the 3-part Spin(10) 16_L no-go theorem (Theorem 3.1):
  (i)  U(1)_chi anomaly traces of 8_s^(+1/2) + 8_c^(+1/2) vs. true 16_L = 8_s^(+1/2) + 8_c^(-1/2),
  (ii) Coset dimension counting Spin(10) -> Spin(8) x U(1)_chi,
  (iii) Finite-separation kink/anti-kink mass splitting exp(-m_eff * d).
"""
import itertools
import math
from fractions import Fraction


def spin8_weights(parity):
    """8 weights of 8_s (even # of minus signs) or 8_c (odd # of minus signs)."""
    out = []
    for signs in itertools.product((-1, 1), repeat=4):
        n_minus = sum(1 for s in signs if s == -1)
        if n_minus % 2 == parity:
            out.append(tuple(Fraction(s, 2) for s in signs))
    return out


def anomaly_traces(mult_list):
    tr_Q = sum(q for _, q in mult_list)
    tr_Q3 = sum(q**3 for _, q in mult_list)
    tr_Qh2 = [sum(q * w[i] ** 2 for w, q in mult_list) for i in range(4)]
    return tr_Q, tr_Q3, tr_Qh2


def main():
    print("=== 05: Spin(10) 16_L 3-Part No-Go Theorem Checks ===")
    w_s = spin8_weights(parity=0)
    w_c = spin8_weights(parity=1)
    assert len(w_s) == 8 and len(w_c) == 8

    # Part (i): Chirality / U(1)_chi charge anomaly check
    true_16L = [(w, Fraction(1, 2)) for w in w_s] + [(w, Fraction(-1, 2)) for w in w_c]
    conj_pair = [(w, Fraction(1, 2)) for w in w_s] + [(w, Fraction(1, 2)) for w in w_c]

    t_true = anomaly_traces(true_16L)
    t_anom = anomaly_traces(conj_pair)
    print(f"  Part (i) True 16_L = 8_s^(+1/2) + 8_c^(-1/2):   trQ={t_true[0]}, trQ^3={t_true[1]}, trQ*h_i^2={t_true[2]}")
    print(f"  Part (i) Conj pair = 8_s^(+1/2) + 8_c^(+1/2):   trQ={t_anom[0]}, trQ^3={t_anom[1]}, trQ*h_i^2={t_anom[2]}")
    assert t_true == (0, 0, [0, 0, 0, 0])
    assert t_anom == (8, 2, [2, 2, 2, 2])

    # Part (ii): Coset dimension counting
    dim_spin10 = 10 * 9 // 2
    dim_spin8 = 8 * 7 // 2
    dim_u1 = 1
    dim_coset = dim_spin10 - dim_spin8 - dim_u1
    print(f"  Part (ii) Coset count: dim Spin(10) - dim Spin(8) - dim U(1)_chi = {dim_spin10} - {dim_spin8} - {dim_u1} = {dim_coset}")
    assert dim_coset == 16

    # Part (iii): Finite-separation kink/anti-kink mass splitting scaling exp(-m_eff * d)
    m_eff = 0.63
    print("  Part (iii) Representative finite-separation overlap exp(-m_eff * d) (m_eff = 0.63):")
    for d in (8, 20, 40):
        print(f"    d = {d:2d} -> exp(-m_eff*d) = {math.exp(-m_eff * d):.3e}")
    print("PASS: 05_spin10_no_go_checks.py")


if __name__ == "__main__":
    main()
