
# ADDED (Claude, 2026-10-30): Step 11, saves the diagnostics that Steps 4 and
# 6 only print. step_4_assumption.py and step_6_hc3.py are not modified.
#
# Definitions are kept exactly as in the original scripts:
#   Step 4 (synthetic): GLRT type-I error on null features 3-7 under gaussian,
#     heavy_tail (t3), hetero (sd = 0.3 + X3^2) and censored (cap at the 90th
#     percentile of y) errors; p = 8, rho = 0.5, beta = [1, .5, .3, 0 x 5],
#     reps = 2000, alpha = 0.05, rng seed 1, n in (100, 500, 2000). The same
#     RNG calls are made in the same order, so the rates equal Step 4's print.
#   Step 6 B1: Breusch-Pagan on the full OLS residuals with the design
#     [1, X]; White test on the same residuals with standardized predictors,
#     recorded as skipped if statsmodels raises its rank AssertionError.
#   Step 6 B2: OLS leverage; mean, max, count of h > 10 * mean, top 10 rows.
# Steps 4/6 only used the full California data; here B1 and B2 are run for
# both the full data and row id 18397 removed. Every California output
# carries scenario, n and the MD5 of train.csv. Step 4 outputs are labelled
# as synthetic.
#
# Usage (run from anywhere):
#   python3 step_11_save_diagnostics.py check   # checks, ~1 min
#   python3 step_11_save_diagnostics.py smoke   # Step 4 with 50 reps, nothing saved
#   python3 step_11_save_diagnostics.py         # full run, a few minutes

import hashlib
import io
import os
import re
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.diagnostic import het_breuschpagan, het_white

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "train.csv")
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"
SUSPECT_ID = 18397


# ---------------------------------------------------------------
# Step 4 (synthetic), copied from step_4_assumption.py
# ---------------------------------------------------------------
S4_P, S4_ALPHA, S4_SEED = 8, 0.05, 1
S4_BETA = np.array([1.0, 0.5, 0.3, 0, 0, 0, 0, 0])
S4_RHO = 0.5
S4_MODES = ["gaussian", "heavy_tail", "hetero", "censored"]
S4_SAMPLE_SIZES = [100, 500, 2000]


def step4_type1_rates(reps):
    rng = np.random.default_rng(S4_SEED)
    p = S4_P
    cov = S4_RHO * np.ones((p, p)) + (1 - S4_RHO) * np.eye(p)
    L = np.linalg.cholesky(cov)

    def rss(X, y):
        coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ coefficients
        return residuals @ residuals

    def simulate(n, mode):
        X = rng.standard_normal((n, p)) @ L.T
        if mode == "gaussian":
            errors = rng.standard_normal(n)
        elif mode == "heavy_tail":
            errors = rng.standard_t(3, n)
        elif mode == "hetero":
            errors = rng.standard_normal(n) * (0.3 + X[:, 3] ** 2)
        elif mode == "censored":
            errors = rng.standard_normal(n)
        y = X @ S4_BETA + errors
        if mode == "censored":
            cap = np.quantile(y, 0.90)
            y = np.minimum(y, cap)
        return X, y

    def glrt_pvalues(X, y):
        n = len(y)
        X_full = np.column_stack([np.ones(n), X])
        rss_full = rss(X_full, y)
        pvalues = []
        for j in range(p):
            X_restricted = np.delete(X_full, j + 1, axis=1)
            statistic = n * np.log(rss(X_restricted, y) / rss_full)
            pvalues.append(chi2.sf(statistic, df=1))
        return np.array(pvalues)

    rows = []
    for mode in S4_MODES:
        for n in S4_SAMPLE_SIZES:
            rejection_counts = np.zeros(5)
            for _ in range(reps):
                X, y = simulate(n, mode)
                rejection_counts += glrt_pvalues(X, y)[3:] < S4_ALPHA
            rates = rejection_counts / reps
            for k, rate in enumerate(rates):
                rows.append({
                    "dataset": "synthetic (Step 4 design)", "error_mode": mode,
                    "n": n, "null_feature": k + 3, "reps": reps,
                    "seed": S4_SEED, "alpha": S4_ALPHA, "type1_rate": rate,
                    "mc_se": np.sqrt(rate * (1 - rate) / reps),
                })
            print(f"{mode:11s} n={n:5d} Type-I rates={np.round(rates, 3)}",
                  flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Step 6 B1/B2 (California), for both scenarios
# ---------------------------------------------------------------
def load_scenarios():
    with open(DATA_FILE, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    df = pd.read_csv(DATA_FILE)
    scenarios = {
        "Full data": df.reset_index(drop=True),
        "Row 18397 removed": df[df["id"] != SUSPECT_ID].reset_index(drop=True),
    }
    return scenarios, md5


def heteroscedasticity_tests(data, scenario, md5):
    X, y = data[FEATURES], data[TARGET]
    Xc = sm.add_constant(X)
    fit = sm.OLS(y, Xc).fit()
    meta = {"scenario": scenario, "n": len(y), "data_file": "train.csv",
            "data_md5": md5}

    bp = het_breuschpagan(fit.resid, Xc)
    bp_row = {**meta, "LM": bp[0], "LM_p": bp[1], "F": bp[2], "F_p": bp[3],
              "aux_regressors": Xc.shape[1] - 1}

    # Same as Step 6: standardized predictors for the auxiliary regression.
    Xs = sm.add_constant((X - X.mean()) / X.std())
    try:
        wh = het_white(fit.resid, Xs)
        white_row = {**meta, "status": "ok", "LM": wh[0], "LM_p": wh[1],
                     "F": wh[2], "F_p": wh[3]}
    except AssertionError:
        white_row = {**meta, "status": "skipped: numerical rank issue",
                     "LM": np.nan, "LM_p": np.nan, "F": np.nan, "F_p": np.nan}
    return fit, bp_row, white_row


def leverage_table(data, fit, scenario, md5, top=10):
    h = fit.get_influence().hat_matrix_diag
    summary = {"scenario": scenario, "n": len(h), "data_file": "train.csv",
               "data_md5": md5, "mean_leverage": h.mean(),
               "max_leverage": h.max(),
               "n_rows_h_above_10x_mean": int((h > 10 * h.mean()).sum())}
    tab = data.assign(leverage=h).nlargest(top, "leverage")
    tab = tab[["id", "leverage"] + FEATURES].reset_index(drop=True)
    tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    for k, v in reversed(list(summary.items())):
        tab.insert(0, k, v)
    return h, tab


def run_diagnostics():
    scenarios, md5 = load_scenarios()
    bp_rows, white_rows, lev_tabs, fits = [], [], [], {}
    for scenario, data in scenarios.items():
        fit, bp_row, white_row = heteroscedasticity_tests(data, scenario, md5)
        h, tab = leverage_table(data, fit, scenario, md5)
        bp_rows.append(bp_row)
        white_rows.append(white_row)
        lev_tabs.append(tab)
        fits[scenario] = (fit, h)
    return (pd.DataFrame(bp_rows), pd.DataFrame(white_rows),
            pd.concat(lev_tabs, ignore_index=True), scenarios, fits)


# ---------------------------------------------------------------
# Checks
# ---------------------------------------------------------------
def run_step4_original(reps):
    """Run step_4_assumption.py's own source with reps replaced; parse its print."""
    with open(os.path.join(HERE, "step_4_assumption.py")) as fh:
        src = fh.read()
    src, count = re.subn(r"^reps = 2000$", f"reps = {reps}", src, flags=re.M)
    assert count == 1, "could not find 'reps = 2000' in step_4_assumption.py"
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(src, "step_4_assumption.py", "exec"), {"__name__": "s4"})
    pattern = re.compile(r"^(\w+)\s+n=\s*(\d+) Type-I rates=\[([^\]]*)\]", re.M)
    return {(m, int(n)): np.array(v.split(), dtype=float)
            for m, n, v in pattern.findall(buf.getvalue())}


def run_checks():
    failures = []

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failures.append(name)

    reps = 50
    original = run_step4_original(reps)
    with redirect_stdout(io.StringIO()):
        ours = step4_type1_rates(reps)
    same = len(original) == len(S4_MODES) * len(S4_SAMPLE_SIZES) and all(
        np.array_equal(
            np.round(ours[(ours.error_mode == m) & (ours.n == n)]
                     .type1_rate.to_numpy(), 3), original[(m, n)])
        for m, n in original)
    check(f"Step 4 copy reproduces step_4_assumption.py exactly (reps={reps})",
          same)

    bp, white, lev, scenarios, fits = run_diagnostics()
    for scenario, data in scenarios.items():
        fit, h = fits[scenario]
        Xc = sm.add_constant(data[FEATURES])

        aux = sm.OLS(fit.resid ** 2, Xc).fit()
        lm = bp.set_index("scenario").loc[scenario, "LM"]
        check(f"{scenario}: Breusch-Pagan LM equals n * R^2 of e^2 on [1, X]",
              np.isclose(lm, len(data) * aux.rsquared, rtol=1e-8))

        Q, _ = np.linalg.qr(Xc.to_numpy(float), mode="reduced")
        check(f"{scenario}: leverage equals row sums of Q^2 and sums to k = 9",
              np.allclose(h, np.sum(Q ** 2, axis=1), atol=1e-8)
              and np.isclose(h.sum(), Xc.shape[1]))

        row = white.set_index("scenario").loc[scenario]
        check(f"{scenario}: White test {row.status}; p-value valid if run",
              row.status != "ok" or 0 <= row.LM_p <= 1)

    full_top = lev[(lev.scenario == "Full data") & (lev["rank"] == 1)]
    check("Full data: row 18397 has the highest leverage",
          int(full_top["id"].iloc[0]) == SUSPECT_ID)
    check("Row-removed data: row 18397 absent",
          SUSPECT_ID not in scenarios["Row 18397 removed"]["id"].to_numpy())
    check("every California output carries scenario, n and data_md5",
          all({"scenario", "n", "data_md5"} <= set(t.columns)
              for t in (bp, white, lev)))

    print("\nALL CHECKS PASSED" if not failures
          else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return not failures


# ---------------------------------------------------------------
# Main run
# ---------------------------------------------------------------
def run(reps, save):
    print(f"=== Step 4 (synthetic): GLRT type-I error, reps = {reps} ===")
    assumptions = step4_type1_rates(reps)

    bp, white, lev, _, _ = run_diagnostics()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    fmt = lambda v: f"{v:.4g}"
    print("\n=== Breusch-Pagan ===")
    print(bp.drop(columns=["data_file", "data_md5"]).to_string(
        index=False, float_format=fmt))
    print("\n=== White ===")
    print(white.drop(columns=["data_file", "data_md5"]).to_string(
        index=False, float_format=fmt))
    print("\n=== Leverage (summary columns repeat within each scenario) ===")
    print(lev.drop(columns=["data_file", "data_md5"]).to_string(
        index=False, float_format=fmt))
    print(f"\ntrain.csv MD5: {bp.data_md5.iloc[0]}")

    if save:
        outputs = {"step11_assumption_checks.csv": assumptions,
                   "step11_breusch_pagan.csv": bp,
                   "step11_white_test.csv": white,
                   "step11_leverage_diagnostics.csv": lev}
        for name, table in outputs.items():
            table.to_csv(os.path.join(HERE, name), index=False)
        print("\nSaved " + ", ".join(outputs))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        sys.exit(0 if run_checks() else 1)
    elif mode == "smoke":
        run(reps=50, save=False)
    else:
        run(reps=2000, save=True)
