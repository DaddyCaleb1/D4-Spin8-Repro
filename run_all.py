#!/usr/bin/env python3
"""Run all 5 D4/Spin(8) reproducibility scripts and report runtimes & exit status."""
import os
import subprocess
import sys
import time

SCRIPTS = [
    "01_d4_geometry_and_symanzik.py",
    "02_d5_causal_operators_and_dw.py",
    "03_regge_schur_and_gauge_fix.py",
    "04_csd3_flavor_sensitivity.py",
    "05_spin10_no_go_checks.py",
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    t_total_0 = time.perf_counter()
    results = []
    all_ok = True
    for s in SCRIPTS:
        path = os.path.join(here, s)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, path], check=False)
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        all_ok = all_ok and ok
        results.append((s, proc.returncode, dt))
        print(f"--- Finished {s}: exit={proc.returncode}, elapsed={dt:.3f}s ---\n")

    t_total = time.perf_counter() - t_total_0
    print("=== Summary ===")
    for s, rc, dt in results:
        print(f"  {s:36s}  exit={rc}  time={dt:.3f}s")
    print(f"  {'TOTAL':36s}  exit={0 if all_ok else 1}  time={t_total:.3f}s")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
