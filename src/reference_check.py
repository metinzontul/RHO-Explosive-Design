"""
Check of the grid-based reference pressure (revision 6).

The reference value used in the manuscript is the highest direct K-J pressure observed on a
501 x 501 grid of the TNT and HTPB bounds (21.0368 GPa at 75.00/10.00/15.00% RDX/TNT/HTPB).
It is a numerical reference obtained by discretization, not a mathematically proven global
maximum. This script records three additional numerical checks:
  1. a finer 2001 x 2001 grid of the same box;
  2. the signs of the finite differences of P along the TNT and HTPB grid directions
     (if P decreases along both directions at every grid point, the grid maximum lies at
     the low-TNT/low-HTPB vertex);
  3. bounded L-BFGS-B and Nelder-Mead searches from 200 random starts.
Output: reference_check.txt
"""

import os
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
BOUNDS = [(0.10, 0.20), (0.15, 0.25)]


def calculate_KJ(w_rdx, w_tnt, w_htpb):
    # Same implementation as PBX_RHO_optimizer.py (Section 2.1 of the manuscript)
    total = w_rdx + w_tnt + w_htpb
    w_rdx, w_tnt, w_htpb = w_rdx / total, w_tnt / total, w_htpb / total
    rho_mix = 1.0 / (w_rdx / 1.80 + w_tnt / 1.65 + w_htpb / 0.92)
    hf_mix = w_rdx * 66.18 + w_tnt * (-70.44) + w_htpb * (-350.0)
    C_g = w_rdx * (3.0 / 222.12) + w_tnt * (7.0 / 227.13) + w_htpb * (7.3 / 99.0)
    H_g = w_rdx * (6.0 / 222.12) + w_tnt * (5.0 / 227.13) + w_htpb * (10.9 / 99.0)
    N_g = w_rdx * (6.0 / 222.12) + w_tnt * (3.0 / 227.13)
    O_g = w_rdx * (6.0 / 222.12) + w_tnt * (6.0 / 227.13) + w_htpb * (0.05 / 99.0)
    H2O = min(H_g / 2.0, O_g)
    H2 = max(0.0, (H_g - 2.0 * H2O) / 2.0)
    O_rem = O_g - H2O
    CO0 = min(C_g, O_rem)
    O_rem2 = O_rem - CO0
    CO2 = min(CO0, O_rem2)
    CO = CO0 - CO2
    N2 = N_g / 2.0
    N_gas = H2O + H2 + CO + CO2 + N2
    M_gas = (H2O * 18.015 + H2 * 2.016 + CO * 28.010 + CO2 * 44.010 + N2 * 28.013) / N_gas
    Q = max(0.0, -((H2O * -57790.0 + CO * -26420.0 + CO2 * -94050.0) - hf_mix))
    P = 1.558 * rho_mix ** 2 * N_gas * np.sqrt(M_gas * Q)
    return P


def p_of(t, h):
    return calculate_KJ(1.0 - t - h, t, h)


lines = []
# 1. Grids
for n in (501, 2001):
    gt = np.linspace(*BOUNDS[0], n)
    gh = np.linspace(*BOUNDS[1], n)
    P = np.array([[p_of(t, h) for h in gh] for t in gt])
    i, j = np.unravel_index(np.argmax(P), P.shape)
    lines.append(f"{n} x {n} grid: max P = {P[i, j]:.6f} GPa at RDX/TNT/HTPB = "
                 f"{(1 - gt[i] - gh[j]) * 100:.3f}/{gt[i] * 100:.3f}/{gh[j] * 100:.3f}%")
    if n == 2001:
        dT = np.diff(P, axis=0)     # change of P when TNT increases at fixed HTPB
        dH = np.diff(P, axis=1)     # change of P when HTPB increases at fixed TNT
        lines.append(f"  finite differences along TNT:  all negative = {bool(np.all(dT < 0))} "
                     f"(max {dT.max():.3e} GPa per step)")
        lines.append(f"  finite differences along HTPB: all negative = {bool(np.all(dH < 0))} "
                     f"(max {dH.max():.3e} GPa per step)")
        lines.append(f"  P range on the grid: {P.min():.4f} to {P.max():.4f} GPa")

# 3. Multistart bounded local searches
rng = np.random.default_rng(0)
best = (-np.inf, None, None)
for method in ("L-BFGS-B", "Nelder-Mead"):
    for _ in range(200):
        x0 = [rng.uniform(*BOUNDS[0]), rng.uniform(*BOUNDS[1])]
        r = minimize(lambda x: -p_of(x[0], x[1]), x0, method=method, bounds=BOUNDS)
        if -r.fun > best[0]:
            best = (-r.fun, r.x, method)
lines.append(f"Multistart (200 L-BFGS-B + 200 Nelder-Mead, bounded): best P = {best[0]:.6f} GPa at "
             f"TNT/HTPB = {best[1][0] * 100:.4f}/{best[1][1] * 100:.4f}% ({best[2]})")
lines.append(f"Vertex value P(TNT=10%, HTPB=15%) = {p_of(0.10, 0.15):.6f} GPa")

txt = "\n".join(lines)
open(os.path.join(HERE, "reference_check.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
