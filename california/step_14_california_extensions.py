
# ADDED (Claude, 2026-11-24): Step 14 (California Housing), three extensions
# that bring parts of the project aim tested only on synthetic data onto the
# real data. No existing script is modified. Data: row id 18397 removed.
#
# Part A: semi-synthetic ground truth on the real data.
#   Three columns with a known zero effect are added to the real features
#   (fresh draws in every repetition); the real target is unchanged, so the
#   true coefficient of each added column is exactly 0:
#     Noise_Normal        independent N(0, 1) noise
#     Noise_ShuffledPop   Population values shuffled across rows (a real,
#                         heavy-tailed distribution, unrelated to y)
#     AveRooms_copy       AveRooms + noise (correlation ~0.96 with AveRooms):
#                         redundant, and related to y only through AveRooms
#   On 200 subsamples at n = 100, 500, 2000 we measure how often each method
#   selects an added column (a measured false-alarm rate on real data),
#   compare with a marginal-correlation screen, and measure how the copy
#   changes the individual and joint tests of AveRooms. A full-sample check
#   (n = 37,136, asymptotic tests only) uses 200 fresh draws of the columns.
# Part B: naive selection vs hypothesis tests, judged on held-out data.
#   10,000 rows are held out once. In each repetition a selection set of
#   n_sel rows is drawn from the rest (augmented data, 11 features). Rules:
#     keep all 11; naive validation (70/30 split, keep a feature if dropping
#     it raises validation MSE); partial F; HC3; HC3 + Holm.
#   The chosen model is refitted on the selection set and scored on the
#   holdout, relative to the model with the 8 original features.
# Part C: joint (group) tests on the full cleaned data.
#   AveRooms + AveBedrms (correlated real features), and AveRooms +
#   AveRooms_copy (one draw), each with classical F, HC3 Wald and
#   cluster-robust Wald (2 df), next to the individual tests and VIFs.
#
# Usage (run from anywhere):
#   python3 step_14_california_extensions.py check   # correctness checks, ~1 min
#   python3 step_14_california_extensions.py smoke   # small run, nothing saved
#   python3 step_14_california_extensions.py         # full run, roughly 5-15 min

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, f as f_dist
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from step_12_permutation_real import (                      # noqa: E402
    load_data, permutation_tests, wild_bootstrap_hc3,
)
from step_10_wild_bootstrap_real import (                   # noqa: E402
    FEATURES, TARGET, SUSPECT_ID, classical_and_hc3,
)
from step_13_effect_size import cluster_groups              # noqa: E402

ALPHA = 0.05
ADDED = ["Noise_Normal", "Noise_ShuffledPop", "AveRooms_copy"]
AUG = FEATURES + ADDED
COPY_NOISE = 0.3          # copy = AveRooms + 0.3 * sd(AveRooms) * N(0,1)
SIZES = (100, 500, 2000)
N_SUB = 200
B = 999
N_FULL_DRAWS = 200
SEL_SIZES = (200, 1000, 5000)
N_SEL_REPS = 100
HOLDOUT = 10_000
SEEDS = {"A_sub": 2041, "A_aug": 2042, "A_perm": 2043, "A_wild": 2044,
         "A_full": 2045, "B": 2046, "C": 2047}
TESTED = ADDED + ["AveRooms"]
METHODS_A = ["Asymptotic GLRT", "Exact F", "Freedman-Lane GLRT",
             "Asymptotic HC3", "Freedman-Lane HC3", "Wild-bootstrap HC3 (raw)",
             "Marginal correlation"]


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def augment(data, rng):
    """Real features plus the three zero-effect columns (fresh draw)."""
    X = data[FEATURES].to_numpy(float)
    n = len(X)
    ar = data["AveRooms"].to_numpy(float)
    return np.column_stack([
        X,
        rng.standard_normal(n),
        rng.permutation(data["Population"].to_numpy(float)),
        ar + COPY_NOISE * ar.std() * rng.standard_normal(n),
    ])


def design(X):
    return np.column_stack([np.ones(len(X)), X])


def rss(X, y):
    D = design(X)
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ coef
    return float(r @ r)


def joint_F_p(X, y, cols):
    """Classical F test that all coefficients in cols are zero."""
    n, k = len(y), X.shape[1] + 1
    rss1, rss0 = rss(X, y), rss(np.delete(X, cols, axis=1), y)
    F = ((rss0 - rss1) / len(cols)) / (rss1 / (n - k))
    return float(f_dist.sf(F, len(cols), n - k))


def fit_mse(Xtr, ytr, Xte, yte):
    coef, *_ = np.linalg.lstsq(design(Xtr), ytr, rcond=None)
    r = yte - design(Xte) @ coef
    return float(r @ r / len(r))


def naive_select(X, y, rng, train_frac=0.7):
    """Keep feature j if dropping it raises validation MSE (70/30 split)."""
    idx = rng.permutation(len(y))
    tr, va = idx[: int(train_frac * len(y))], idx[int(train_frac * len(y)):]
    base = fit_mse(X[tr], y[tr], X[va], y[va])
    keep = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        Xd = np.delete(X, j, axis=1)
        keep[j] = fit_mse(Xd[tr], y[tr], Xd[va], y[va]) > base
    return keep, tr, va


def test_pvalues(X, y):
    ids = np.arange(len(y))
    out = [classical_and_hc3(X, y, j, ids) for j in range(X.shape[1])]
    return np.array([o["F_p"] for o in out]), np.array([o["HC3_p"] for o in out])


# ---------------------------------------------------------------
# Part A
# ---------------------------------------------------------------
def part_a(clean, sizes, n_sub, B):
    rng_sub = np.random.default_rng(SEEDS["A_sub"])
    rng_aug = np.random.default_rng(SEEDS["A_aug"])
    rng_perm = np.random.default_rng(SEEDS["A_perm"])
    rng_wild = np.random.default_rng(SEEDS["A_wild"])
    i_ar, i_copy = AUG.index("AveRooms"), AUG.index("AveRooms_copy")
    rec, red = [], []
    for n in sizes:
        print(f"\n=== Part A: n = {n}, {n_sub} subsamples, B = {B} ===", flush=True)
        for rep in range(n_sub):
            data = clean.iloc[rng_sub.choice(len(clean), n, replace=False)]
            X, y = augment(data, rng_aug), data[TARGET].to_numpy(float)
            ids = data["id"].to_numpy()
            for feat in TESTED:
                j = AUG.index(feat)
                p = permutation_tests(X, y, j, B, rng_perm)
                p.update(wild_bootstrap_hc3(X, y, j, B, rng_wild))
                p["Exact F"] = classical_and_hc3(X, y, j, ids)["F_p"]
                p["Marginal correlation"] = pearsonr(X[:, j], y)[1]
                for m in METHODS_A:
                    rec.append({"n": n, "rep": rep, "feature": feat, "method": m, "p": p[m]})
            no_copy = np.delete(X, i_copy, axis=1)
            red.append({"n": n, "rep": rep,
                        "AveRooms_F_with_copy": classical_and_hc3(X, y, i_ar, ids)["F_p"],
                        "AveRooms_F_without_copy": classical_and_hc3(no_copy, y, i_ar, ids)["F_p"],
                        "Joint_F_AveRooms_and_copy": joint_F_p(X, y, [i_ar, i_copy]),
                        "corr_AveRooms_copy": np.corrcoef(X[:, i_ar], X[:, i_copy])[0, 1]})
            if (rep + 1) % max(1, n_sub // 5) == 0:
                print(f"  {rep + 1}/{n_sub} subsamples done", flush=True)
    return pd.DataFrame(rec), pd.DataFrame(red)


def part_a_full(clean, draws):
    rng = np.random.default_rng(SEEDS["A_full"])
    y, ids = clean[TARGET].to_numpy(float), clean["id"].to_numpy()
    rows = []
    for d in range(draws):
        X = augment(clean, rng)
        for feat in ADDED:
            s = classical_and_hc3(X, y, AUG.index(feat), ids)
            rows.append({"draw": d, "feature": feat, "GLRT_p": s["GLRT_p"],
                         "F_p": s["F_p"], "HC3_p": s["HC3_p"],
                         "marginal_p": pearsonr(X[:, AUG.index(feat)], y)[1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Part B
# ---------------------------------------------------------------
RULES = ["Keep all 11", "Naive (validation)", "Partial F", "HC3", "HC3 + Holm"]


def part_b(clean, sel_sizes, reps):
    rng = np.random.default_rng(SEEDS["B"])
    order = rng.permutation(len(clean))
    hold, pool = order[:HOLDOUT], order[HOLDOUT:]
    y_all = clean[TARGET].to_numpy(float)
    rows = []
    for n_sel in sel_sizes:
        print(f"\n=== Part B: selection n = {n_sel}, {reps} repetitions ===", flush=True)
        for rep in range(reps):
            X_all = augment(clean, rng)
            sel = rng.choice(pool, n_sel, replace=False)
            Xs, ys, Xh, yh = X_all[sel], y_all[sel], X_all[hold], y_all[hold]
            F_p, H_p = test_pvalues(Xs, ys)
            masks = {
                "Keep all 11": np.ones(len(AUG), dtype=bool),
                "Naive (validation)": naive_select(Xs, ys, rng)[0],
                "Partial F": F_p <= ALPHA,
                "HC3": H_p <= ALPHA,
                "HC3 + Holm": multipletests(H_p, alpha=ALPHA, method="holm")[0],
            }
            ref = fit_mse(Xs[:, :8], ys, Xh[:, :8], yh)
            for rule, m in masks.items():
                mse = fit_mse(Xs[:, m], ys, Xh[:, m], yh)
                rows.append({"n_sel": n_sel, "rep": rep, "rule": rule,
                             "holdout_mse": mse, "ref_mse": ref,
                             "excess_pct": 100 * (mse / ref - 1),
                             **{f"keep_{f}": bool(k) for f, k in zip(AUG, m)}})
            if (rep + 1) % max(1, reps // 5) == 0:
                print(f"  {rep + 1}/{reps} repetitions done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Part C
# ---------------------------------------------------------------
def part_c(clean):
    rng = np.random.default_rng(SEEDS["C"])
    y = clean[TARGET]
    aug = pd.DataFrame(augment(clean, rng), columns=AUG, index=clean.index)
    rows = []
    for label, Xdf, pair in [
        ("Real data", clean[FEATURES], ["AveRooms", "AveBedrms"]),
        ("With AveRooms_copy", aug, ["AveRooms", "AveRooms_copy"]),
    ]:
        Xc = sm.add_constant(Xdf)
        groups = cluster_groups(clean)
        fits = {"classical": sm.OLS(y, Xc).fit(),
                "HC3": sm.OLS(y, Xc).fit(cov_type="HC3"),
                "cluster": sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": groups})}
        hyp = ", ".join(f"{c} = 0" for c in pair)
        vif = {c: variance_inflation_factor(Xc.to_numpy(float), list(Xc.columns).index(c)) for c in pair}
        row = {"design": label, "pair": " + ".join(pair),
               "corr": float(np.corrcoef(Xdf[pair[0]], Xdf[pair[1]])[0, 1]),
               **{f"VIF_{c}": v for c, v in vif.items()}}
        for name, fit in fits.items():
            for c in pair:
                row[f"{name}_p_{c}"] = float(fit.pvalues[c])
            if name == "classical":
                row["classical_joint_p"] = float(np.squeeze(fit.f_test(hyp).pvalue))
            else:
                row[f"{name}_joint_p"] = float(fit.wald_test(hyp, use_f=False, scalar=True).pvalue)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Checks
# ---------------------------------------------------------------
def run_checks():
    failures = []

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failures.append(name)

    _, clean = load_data()
    rng = np.random.default_rng(0)
    check("row 18397 absent from the data used", SUSPECT_ID not in clean["id"].to_numpy())

    X = augment(clean, rng)
    y = clean[TARGET].to_numpy(float)
    c = np.corrcoef(X, rowvar=False)
    i_ar, i_copy = AUG.index("AveRooms"), AUG.index("AveRooms_copy")
    check(f"AveRooms_copy correlation with AveRooms = {c[i_ar, i_copy]:.3f} (expected ~0.96)",
          0.94 < c[i_ar, i_copy] < 0.98)
    check("noise columns nearly uncorrelated with y and real features (|r| < 0.03)",
          all(abs(c[AUG.index(a), b]) < 0.03 for a in ["Noise_Normal", "Noise_ShuffledPop"]
              for b in range(8)) and
          all(abs(np.corrcoef(X[:, AUG.index(a)], y)[0, 1]) < 0.03 for a in ["Noise_Normal", "Noise_ShuffledPop"]))
    check("ShuffledPop has exactly the Population values",
          np.array_equal(np.sort(X[:, AUG.index("Noise_ShuffledPop")]), np.sort(clean["Population"].to_numpy(float))))

    # Asymptotic p-values on augmented data match Statsmodels.
    sub = clean.iloc[rng.choice(len(clean), 300, replace=False)]
    Xs, ys = augment(sub, rng), sub[TARGET].to_numpy(float)
    full = sm.OLS(ys, sm.add_constant(Xs)).fit()
    hc3 = sm.OLS(ys, sm.add_constant(Xs)).fit(cov_type="HC3")
    F_p, H_p = test_pvalues(Xs, ys)
    check("augmented-data F and HC3 p-values match Statsmodels (all 11 columns)",
          np.allclose(F_p, full.pvalues[1:], rtol=1e-6) and np.allclose(H_p, hc3.pvalues[1:], rtol=1e-6))
    ok = all(np.isclose(permutation_tests(Xs, ys, j, 9, np.random.default_rng(1))["Asymptotic GLRT"],
                        classical_and_hc3(Xs, ys, j, sub["id"].to_numpy())["GLRT_p"], rtol=1e-8)
             for j in range(len(AUG)))
    check("imported permutation code gives the same asymptotic GLRT on augmented data", ok)

    # Joint F matches Statsmodels f_test.
    jp = joint_F_p(Xs, ys, [i_ar, i_copy])
    sp = float(np.squeeze(full.f_test(np.eye(len(AUG) + 1)[[i_ar + 1, i_copy + 1]]).pvalue))
    check("joint F (AveRooms, copy) matches Statsmodels f_test", np.isclose(jp, sp, rtol=1e-6))

    # Naive rule matches explicit Statsmodels refits on the same split.
    keep, tr, va = naive_select(Xs, ys, np.random.default_rng(2))
    ok = True
    base = np.mean((ys[va] - sm.OLS(ys[tr], sm.add_constant(Xs[tr])).fit()
                    .predict(sm.add_constant(Xs[va]))) ** 2)
    for j in range(len(AUG)):
        Xd = np.delete(Xs, j, axis=1)
        mse = np.mean((ys[va] - sm.OLS(ys[tr], sm.add_constant(Xd[tr])).fit()
                       .predict(sm.add_constant(Xd[va]))) ** 2)
        ok &= keep[j] == (mse > base)
    check("naive validation decisions match explicit Statsmodels refits", ok)
    check("train/validation split is disjoint and complete",
          len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(ys))

    # Part B holdout is disjoint from the selection pool.
    order = np.random.default_rng(SEEDS["B"]).permutation(len(clean))
    check("holdout and selection pool are disjoint and cover the data",
          len(np.intersect1d(order[:HOLDOUT], order[HOLDOUT:])) == 0 and len(order) == len(clean))

    # Part C: HC3 joint Wald matches a hand-computed b' V^-1 b.
    Xc = sm.add_constant(clean[FEATURES])
    fit = sm.OLS(clean[TARGET], Xc).fit(cov_type="HC3")
    idx = [list(Xc.columns).index(cn) for cn in ["AveRooms", "AveBedrms"]]
    b = fit.params.to_numpy()[idx]
    V = fit.cov_params().to_numpy()[np.ix_(idx, idx)]
    W = float(b @ np.linalg.solve(V, b))
    sw = float(fit.wald_test("AveRooms = 0, AveBedrms = 0", use_f=False, scalar=True).statistic)
    check("HC3 joint Wald statistic equals b' V^-1 b", np.isclose(W, sw, rtol=1e-8))

    print("\nALL CHECKS PASSED" if not failures
          else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return not failures


# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------
STYLE = {
    "Asymptotic GLRT": ("tab:blue", "-", "o"),
    "Exact F": ("tab:purple", "-", "D"),
    "Freedman-Lane GLRT": ("tab:blue", "--", "s"),
    "Asymptotic HC3": ("tab:orange", "-", "o"),
    "Freedman-Lane HC3": ("tab:orange", "--", "s"),
    "Wild-bootstrap HC3 (raw)": ("tab:green", ":", "^"),
    "Marginal correlation": ("tab:red", "-.", "x"),
}


def plot_a(rates, red_rates, path):
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.6))
    for ax, feat in zip(axes[:4], TESTED):
        d = rates[rates.feature == feat]
        for m in METHODS_A:
            col, ls, mk = STYLE[m]
            s = d[d.method == m].sort_values("n")
            ax.plot(s.n, 100 * s.rate, color=col, ls=ls, marker=mk, lw=2, ms=6, label=m)
        ax.axhline(5, color="grey", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_ylim(-3, 103); ax.grid(alpha=0.3)
        kind = "true effect 0" if feat in ADDED else "real feature"
        ax.set_title(f"{feat} ({kind})", fontsize=10)
        ax.set_xlabel("Subsample size n")
    axes[0].set_ylabel("Selected (% of subsamples)")
    axes[0].legend(fontsize=7)
    ax = axes[4]
    for col, lab, c, mk in [("AveRooms_F_without_copy", "AveRooms alone (no copy)", "tab:blue", "o"),
                            ("AveRooms_F_with_copy", "AveRooms, copy present", "tab:red", "s"),
                            ("Joint_F_AveRooms_and_copy", "Joint test: AveRooms + copy", "tab:green", "^")]:
        ax.plot(red_rates.n, 100 * red_rates[col], color=c, marker=mk, lw=2, ms=6, label=lab)
    ax.set_xscale("log"); ax.set_ylim(-3, 103); ax.grid(alpha=0.3)
    ax.set_title("Redundancy: partial F for AveRooms", fontsize=10)
    ax.set_xlabel("Subsample size n"); ax.legend(fontsize=7)
    fig.suptitle("Semi-synthetic California: added columns with a known zero effect "
                 "(row 18397 removed; dotted line = 5%)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_b(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = dict(zip(RULES, ["tab:grey", "tab:red", "tab:purple", "tab:orange", "tab:green"]))
    for rule in RULES:
        s = summary[summary.rule == rule].sort_values("n_sel")
        axes[0].plot(s.n_sel, 100 * s.false_alarm_added, marker="o", lw=2, color=colors[rule], label=rule)
        axes[1].plot(s.n_sel, s.excess_pct_mean, marker="o", lw=2, color=colors[rule], label=rule)
    axes[0].axhline(5, color="grey", lw=0.6, ls=":")
    axes[0].set_title("Share of zero-effect columns kept (%)")
    axes[1].axhline(0, color="grey", lw=0.6)
    axes[1].set_title("Holdout MSE vs model with the 8 original features (%)")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Selection sample size"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("California: naive validation selection vs hypothesis tests "
                 f"(10,000-row holdout, {summary.reps.iloc[0]} repetitions per size)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------
# Main run
# ---------------------------------------------------------------
def run(sizes, n_sub, B, full_draws, sel_sizes, sel_reps, save):
    _, clean = load_data()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    pv, red = part_a(clean, sizes, n_sub, B)
    rates = (pv.assign(sel=pv.p <= ALPHA).groupby(["feature", "n", "method"])["sel"]
             .mean().rename("rate").reset_index())
    print(f"\n--- Part A: selection rate (%), alpha = {ALPHA}; for the added columns this is the false-alarm rate ---")
    print((100 * rates.pivot_table(index=["feature", "method"], columns="n", values="rate")
           .reindex(pd.MultiIndex.from_product([TESTED, METHODS_A]))).round(1).to_string())
    red_rates = (red.drop(columns=["rep", "corr_AveRooms_copy"]).set_index("n") <= ALPHA).groupby("n").mean().reset_index()
    print("\n--- Part A: redundancy, partial F selection rate for AveRooms (%) ---")
    print((100 * red_rates.set_index("n")).round(1).to_string())
    print(f"mean corr(AveRooms, copy) = {red.corr_AveRooms_copy.mean():.3f}")

    full = part_a_full(clean, full_draws)
    full_rates = full.groupby("feature")[["GLRT_p", "F_p", "HC3_p", "marginal_p"]].apply(lambda d: (d <= ALPHA).mean())
    print(f"\n--- Part A: full data (n = {len(clean)}), {full_draws} draws, selection rate (%) ---")
    print((100 * full_rates).round(1).to_string())

    nb = part_b(clean, sel_sizes, sel_reps)
    summary = []
    for (n_sel, rule), d in nb.groupby(["n_sel", "rule"]):
        summary.append({"n_sel": n_sel, "rule": rule, "reps": len(d),
                        "false_alarm_added": float(d[[f"keep_{a}" for a in ADDED]].to_numpy().mean()),
                        "keep_Population": float(d["keep_Population"].mean()),
                        "power_other_7": float(d[[f"keep_{f}" for f in FEATURES if f != "Population"]].to_numpy().mean()),
                        "excess_pct_mean": float(d.excess_pct.mean()),
                        "worse_than_ref_pct": float(100 * (d.excess_pct > 0).mean())})
    summary = pd.DataFrame(summary)
    print("\n--- Part B: naive vs tests (rates as fractions; excess = holdout MSE vs 8-feature model, %) ---")
    print(summary.set_index(["n_sel", "rule"]).loc[:, ["false_alarm_added", "keep_Population",
          "power_other_7", "excess_pct_mean", "worse_than_ref_pct"]].round(4).to_string())

    jt = part_c(clean)
    print("\n--- Part C: joint tests on the full cleaned data ---")
    print(jt.T.to_string())

    if save:
        out = {"step14_semisynthetic_pvalues.csv": pv,
               "step14_semisynthetic_rates.csv": rates,
               "step14_redundancy_subsamples.csv": red,
               "step14_semisynthetic_fulldata.csv": full,
               "step14_naive_vs_tests.csv": nb,
               "step14_naive_vs_tests_summary.csv": summary,
               "step14_joint_tests.csv": jt}
        for name, table in out.items():
            table.to_csv(os.path.join(HERE, name), index=False)
        plot_a(rates, red_rates, os.path.join(HERE, "step14_semisynthetic.png"))
        plot_b(summary, os.path.join(HERE, "step14_naive_vs_tests.png"))
        print("\nSaved " + ", ".join(out) + ", step14_semisynthetic.png, step14_naive_vs_tests.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        sys.exit(0 if run_checks() else 1)
    elif mode == "smoke":
        run(sizes=(100, 500), n_sub=5, B=199, full_draws=5, sel_sizes=(200, 1000),
            sel_reps=5, save=False)
    else:
        run(sizes=SIZES, n_sub=N_SUB, B=B, full_draws=N_FULL_DRAWS,
            sel_sizes=SEL_SIZES, sel_reps=N_SEL_REPS, save=True)
