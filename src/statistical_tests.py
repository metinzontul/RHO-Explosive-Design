"""
Between-configuration statistical tests on the run-level records (revision 6).

Reads run_level_candidates.csv and equal_budget_runs.csv (written by PBX_RHO_optimizer.py)
and writes statistical_tests.csv and statistical_tests_summary.txt.

Outcome: direct K-J pressure of the candidate returned by each run (common outcome), or the
RF-predicted search score for the comparisons that concern Supplementary Table S2.

Test: two-sided Mann-Whitney U test (unpaired; runs of different configurations do not
share a common realization, so seeds do not create paired observations).
Multiplicity: Holm step-down correction within each family of comparisons.
Effect sizes: difference in means (A - B) with a percentile bootstrap 95% CI
(10,000 resamples, seed 0) and the Vargha-Delaney A12 statistic
(probability that a run of A exceeds a run of B, ties counted as one half).

In the equal-budget comparison, the 50 surrogate-assisted runs at each budget come from
five training sets (ten search seeds each); they are not fully independent, so these
p-values are approximate and are reported together with the effect sizes.
"""

import os
import itertools
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05
N_BOOT = 10000
RNG = np.random.default_rng(0)

SOLVERS = [
    "DE (polish=False)",
    "Dual Annealing (L-BFGS-B)",
    "Dual Annealing (No Local)",
    "Basin-Hopping (L-BFGS-B)",
    "Basin-Hopping (Nelder-Mead)",
]
SHORT = {
    "DE (polish=False)": "DE",
    "Dual Annealing (L-BFGS-B)": "DA (L-BFGS-B)",
    "Dual Annealing (No Local)": "DA (none)",
    "Basin-Hopping (L-BFGS-B)": "BH (L-BFGS-B)",
    "Basin-Hopping (Nelder-Mead)": "BH (N-M)",
}
ARMS = ["RF", "MLP", "Direct K-J"]


def a12(a, b):
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def boot_ci(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ia = RNG.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = RNG.integers(0, len(b), size=(N_BOOT, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mwu(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if np.ptp(np.concatenate([a, b])) == 0.0:      # all values identical: no difference
        return np.nan, 1.0
    res = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    return float(res.statistic), float(res.pvalue)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[idx]))
        adj[idx] = running
    return adj


def compare(family, outcome, label_a, a, label_b, b, context):
    u, p = mwu(a, b)
    lo, hi = boot_ci(a, b)
    return {
        "family": family, "outcome": outcome, "context": context,
        "A": label_a, "B": label_b, "n_A": len(a), "n_B": len(b),
        "mean_A": float(np.mean(a)), "mean_B": float(np.mean(b)),
        "diff_mean_A_minus_B": float(np.mean(a) - np.mean(b)),
        "boot95_lo": lo, "boot95_hi": hi,
        "A12": a12(a, b), "U": u, "p_raw": p,
    }


runs = pd.read_csv(os.path.join(HERE, "run_level_candidates.csv"))
eb = pd.read_csv(os.path.join(HERE, "equal_budget_runs.csv"))
rows = []


def sel(arm, solver, col="KJ_P_GPa"):
    return runs[(runs.arm == arm) & (runs.solver == solver)][col].values


# Family 1: search objectives compared within each solver (common outcome)
for s in SOLVERS:
    for a_arm, b_arm in itertools.combinations(ARMS, 2):
        rows.append(compare("F1 objectives within solver", "direct K-J P at returned candidate",
                            a_arm, sel(a_arm, s), b_arm, sel(b_arm, s), SHORT[s]))

# Family 2: solvers compared within each search objective (common outcome)
for arm in ARMS:
    for s_a, s_b in itertools.combinations(SOLVERS, 2):
        rows.append(compare("F2 solvers within objective", "direct K-J P at returned candidate",
                            SHORT[s_a], sel(arm, s_a), SHORT[s_b], sel(arm, s_b), arm))

# Family 3: solvers compared on the RF-predicted search score (Supplementary Table S2)
for s_a, s_b in itertools.combinations(SOLVERS, 2):
    rows.append(compare("F3 solvers on RF search score", "RF-predicted P (search score)",
                        SHORT[s_a], sel("RF", s_a, "search_score_GPa"),
                        SHORT[s_b], sel("RF", s_b, "search_score_GPa"), "RF"))

# Family 4: equal-budget comparison, surrogate-assisted versus direct search (gap to reference)
for s in ["DE (polish=False)", "Basin-Hopping (L-BFGS-B)"]:
    for B in sorted(eb.budget.unique()):
        d = eb[(eb.budget == B) & (eb.solver == s)]
        direct = d[d.arm == "Direct K-J"].gap_GPa.values
        for arm in ["RF", "MLP"]:
            rows.append(compare("F4 budget levels: surrogate vs direct", "gap to grid reference",
                                arm, d[d.arm == arm].gap_GPa.values, "Direct K-J", direct,
                                f"{SHORT[s]}, B={B}"))

res = pd.DataFrame(rows)
res["p_holm"] = np.nan
for fam, idx in res.groupby("family").groups.items():
    res.loc[idx, "p_holm"] = holm(res.loc[idx, "p_raw"].values)
res["significant_holm_0.05"] = res.p_holm < ALPHA
res.to_csv(os.path.join(HERE, "statistical_tests.csv"), index=False, float_format="%.6g")

with open(os.path.join(HERE, "statistical_tests_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("Two-sided Mann-Whitney U tests; Holm correction within each family; alpha = 0.05\n")
    for fam, g in res.groupby("family"):
        fh.write(f"\n=== {fam}: {len(g)} tests, {int(g['significant_holm_0.05'].sum())} significant after Holm ===\n")
        for _, r in g.iterrows():
            fh.write(
                f"{r.context:22s} | {r.A:14s} vs {r.B:14s} | diff {r.diff_mean_A_minus_B:+.4f} "
                f"[{r.boot95_lo:+.4f}, {r.boot95_hi:+.4f}] | A12 {r.A12:.2f} | "
                f"p {r.p_raw:.2e} | p_Holm {r.p_holm:.2e}\n"
            )
print(open(os.path.join(HERE, "statistical_tests_summary.txt"), encoding="utf-8").read())


# ---------------------------------------------------------------------------------------
# LaTeX for Supplementary Tables S6 and S7 (written to statistical_tables.tex)
# ---------------------------------------------------------------------------------------
def _fp(p):
    if p < 1e-4:
        e = int(np.floor(np.log10(p)))
        return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def _sg(x):
    s = f"{x:+.4f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def _fix(t):
    t = t.replace("N-M", "N--M").replace("Direct K-J", "Direct K--J")
    return t.replace("BH (L-BFGS-B), B=", "BH, B=")


def _row(x):
    star = r"$^{*}$" if x["significant_holm_0.05"] else ""
    ctx = _fix(x.context)
    if ", B=" in ctx:
        head, b = ctx.split(", B=")
        ctx = f"{head}, $B={b}$"
    return (f"{ctx} & {_fix(x.A)} & {_fix(x.B)} & {x.mean_A:.4f} & {x.mean_B:.4f} & "
            f"{_sg(x.diff_mean_A_minus_B)} & [{_sg(x.boot95_lo)}, {_sg(x.boot95_hi)}] & {x.A12:.2f} & "
            f"{_fp(x.p_raw)} & {_fp(x.p_holm)}{star}\\\\")


def _block(fam):
    g = res[res.family == fam]
    lines, prev = [], None
    for _, x in g.iterrows():
        if prev is not None and x.context != prev:
            lines.append(r"\midrule")
        lines.append(_row(x))
        prev = x.context
    return "\n".join(lines)


HDR = (r"\begin{tabularx}{\textwidth}{@{}l l l r r r c c c c@{}}" "\n" r"\toprule" "\n"
       r"\textbf{Group} & \textbf{A} & \textbf{B} & \textbf{Mean A} & \textbf{Mean B} & \textbf{A$-$B} & "
       r"\textbf{95\% CI} & $\boldsymbol{A_{12}}$ & $\boldsymbol{p}$ & $\boldsymbol{p_{\mathrm{Holm}}}$\\" "\n"
       r"\midrule" "\n")


def _table(caption, label, parts):
    body = []
    for title, fam in parts:
        body.append(r"\multicolumn{10}{@{}l}{\textit{" + title + r"}}\\" + "\n" + r"\midrule" + "\n" + _block(fam))
    return ("\\begin{table}[H]\n\\color{blue}\n\\caption{\\rev{" + caption + "}\\label{" + label + "}}\n"
            "\\centering\\scriptsize\n\\setlength{\\tabcolsep}{1.5pt}\n" + HDR
            + ("\n" + r"\midrule" + "\n").join(body) + "\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n")


CAP_S6 = (r"Between-configuration tests on the direct K--J pressure (GPa) at the candidate returned by each of the 30 runs "
          r"(Table~2 of the main text). Two-sided Mann--Whitney U tests; Holm correction within each family (15 and 30 tests). "
          r"A$-$B: difference in means; 95\% CI: percentile bootstrap (10,000 resamples); $A_{12}$: Vargha--Delaney probability "
          r"that a run of A returns a higher value than a run of B (ties count one half). Identical samples give $p=1$. "
          r"$^{*}$, $p_{\mathrm{Holm}}<0.05$. DA, Dual Annealing; BH, Basin-Hopping; N--M, Nelder--Mead; DE, Differential "
          r"Evolution (\texttt{polish=False}).")
CAP_S7 = (r"Between-configuration tests on the RF-predicted search score (GPa; Table~S2) and on the gap (GPa) between the "
          r"grid-based reference pressure and the direct K--J pressure at the returned candidate across budget levels $B$ "
          r"(Table~3 of the main text). Tests, effect sizes and symbols as in Table~S6; Holm correction within each family "
          r"(10 and 28 tests). In the budget comparison, BH denotes Basin-Hopping with L-BFGS-B; A has 50 runs from five "
          r"training sets and B has 30 runs; because runs that share a training set are not independent, these $p$-values "
          r"are approximate. A smaller gap is better.")
tex = _table(CAP_S6, "tab:stat1", [
    ("Family 1: search objectives compared within each solver configuration", "F1 objectives within solver"),
    ("Family 2: solver configurations compared within each search objective", "F2 solvers within objective")])
tex += "\n" + _table(CAP_S7, "tab:stat2", [
    ("Family 3: solver configurations on the RF surface, RF-predicted search score", "F3 solvers on RF search score"),
    ("Family 4: surrogate-assisted versus direct search across budget levels, gap to the grid-based reference",
     "F4 budget levels: surrogate vs direct")])
with open(os.path.join(HERE, "statistical_tables.tex"), "w", encoding="utf-8") as fh:
    fh.write(tex)
print("Saved statistical_tables.tex (Supplementary Tables S6 and S7)")
