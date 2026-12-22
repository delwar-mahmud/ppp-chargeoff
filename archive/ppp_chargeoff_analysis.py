"""
PPP charge-off analysis: corrected pipeline for the working paper
"Default on Forgivable Loans: What Predicted Charge-Offs Among 11.2 Million
Paycheck Protection Program Loans?"

Author: Delwar Mahmud. Replaces Draft.py, Temp.py, untitled0/1/2.py, Froom Google.py.

What it fixes compared with the dissertation code
- Outcome: LoanStatus 'Exemption 4' means "disbursed, not yet paid in full or charged
  off" (a loan still running). It is NOT forgiveness. The outcome here is
  charge-off (1) vs paid in full (0) among resolved loans; active loans are
  reported separately.
- No resampling before the train/test split. Class imbalance is handled by
  reporting ROC AUC, PR AUC and top-decile capture instead of raw accuracy.
- Only information known at application is used as a predictor
  (ForgivenessAmount, ForgivenessDate and LoanStatusDate are never features).
- Coefficients are reported as odds ratios with 95% intervals.
- A temporal test (train on 2020 loans, test on 2021 loans) is included.

Usage (Windows example)
    python ppp_chargeoff_analysis.py --data "E:\\Coventry University\\Semester 3\\Data" --out results
Options
    --cache cache     save each finished file, so a stopped run resumes (recommended on a laptop)
    --read-only       write the descriptive tables only, skip the models
    --sample 0.10     share of loans used for the models (descriptive tables always use all loans)
    --max-files N     read only the first N CSV files (quick test)
    --replicate       also re-run the dissertation's upsample-before-split pipeline to show the leak

Requires: pandas, numpy, scikit-learn, statsmodels, matplotlib
    pip install pandas numpy scikit-learn statsmodels matplotlib
"""
import argparse
import glob
import json
import os
import time
import zlib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# FinTech lenders.
# Main list: lenders classified as FinTech by Griffin, Kruger and Mahajan (2023, Journal of
# Finance 78(3)), Internet Appendix Table IA.IX and text (August 2021 version), matched by
# lower-case name fragment. "Legacy Bank" is matched exactly, because the fragment would
# also catch unrelated lenders (e.g. "Legacy Bank & Trust Company").
# Extended list (robustness only): the main list plus four lenders with FinTech links that
# Griffin et al. do not class as FinTech (Customers Bank: classed as traditional) or do not
# list (Lendistry, Leader Bank, Bluevine).
# ---------------------------------------------------------------------------
FINTECH_LIST_VERSION = "griffin2023-v1"
FINTECH = [
    "cross river", "capital plus", "harvest small business", "benworth", "fountainhead", "itria",
    "prestamos", "readycap", "celtic bank", "webbank", "kabbage", "square capital", "newtek",
    "mbe capital", "capital one", "american lending center", "dreamspring", "funding circle",
    "intuit", "fundbox", "live oak bank",
]
FINTECH_EXACT = ["legacy bank"]
FINTECH_EXTRA = ["customers bank", "lendistry", "leader bank", "bluevine"]

COLS = [
    "LoanNumber", "DateApproved", "ProcessingMethod", "BorrowerState", "ProjectState", "LoanStatus",
    "LoanStatusDate", "Term", "InitialApprovalAmount", "CurrentApprovalAmount", "BusinessType",
    "OriginatingLender", "RuralUrbanIndicator", "LMIIndicator", "JobsReported", "NAICSCode", "Race",
    "Gender", "BusinessAgeDescription", "PAYROLL_PROCEED", "ForgivenessAmount", "ForgivenessDate",
]
NUMERIC = ["Term", "InitialApprovalAmount", "CurrentApprovalAmount", "JobsReported", "PAYROLL_PROCEED", "ForgivenessAmount"]
SIZE_BANDS = [-1, 50_000, 150_000, 350_000, 1_000_000, 2_000_000, np.inf]
SIZE_LABELS = ["<=$50k", "$50k-150k", "$150k-350k", "$350k-1m", "$1m-2m", ">$2m"]
GROUPS = ["size_band", "business_type", "state", "lender", "fintech", "fintech_ext", "year", "draw", "race",
          "cap_20833"]
SUMS = ["n", "resolved", "paid", "chargeoff", "active", "forgiven_any", "amount"]


def _fintech_name(x: str, extended: bool = False) -> int:
    x = x.lower().strip()
    frags = FINTECH + (FINTECH_EXTRA if extended else [])
    return int(any(k in x for k in frags) or x in FINTECH_EXACT)


def is_fintech(names: pd.Series, extended: bool = False) -> pd.Series:
    names = names.fillna("")
    uniq = pd.Series(names.unique())
    flag = dict(zip(uniq, uniq.apply(lambda x: _fintech_name(x, extended))))
    return names.map(flag).astype(int)


def derive(ch: pd.DataFrame) -> pd.DataFrame:
    """Per-loan derived fields used by both the tables and the models."""
    for c in NUMERIC:
        ch[c] = pd.to_numeric(ch[c], errors="coerce")
    status = ch["LoanStatus"].fillna("").str.strip()
    amt = ch["InitialApprovalAmount"]
    d = pd.DataFrame(index=ch.index)
    d["n"] = 1
    d["paid"] = (status == "Paid in Full").astype(int)
    d["chargeoff"] = (status == "Charged Off").astype(int)
    d["active"] = (status == "Exemption 4").astype(int)
    d["resolved"] = d["paid"] + d["chargeoff"]
    d["forgiven_any"] = (ch["ForgivenessAmount"].fillna(0) > 0).astype(int)
    d["amount"] = ch["CurrentApprovalAmount"].fillna(0)
    d["size_band"] = pd.cut(amt, SIZE_BANDS, labels=SIZE_LABELS).astype(str)
    d["business_type"] = ch["BusinessType"].fillna("Unknown")
    d["state"] = ch["BorrowerState"].fillna(ch["ProjectState"]).fillna("Unknown")
    d["lender"] = ch["OriginatingLender"].fillna("Unknown")
    d["fintech"] = is_fintech(ch["OriginatingLender"])
    d["fintech_ext"] = is_fintech(ch["OriginatingLender"], extended=True)
    d["year"] = ch["DateApproved"].fillna("").str[-4:]
    d["draw"] = np.where(ch["ProcessingMethod"].fillna("") == "PPS", "Second draw", "First draw")
    d["race"] = ch["Race"].fillna("Unanswered")
    d["cap_20833"] = amt.between(20_832, 20_834).astype(int)
    return d


def rate_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["chargeoff_rate"] = (df["chargeoff"] / df["resolved"]).round(4)
    df["paid_rate"] = (df["paid"] / df["resolved"]).round(4)
    df["forgiven_any_rate"] = (df["forgiven_any"] / df["n"]).round(4)
    df["active_share"] = (df["active"] / df["n"]).round(4)
    df["avg_amount"] = (df["amount"] / df["n"]).round(0)
    return df.sort_values("n", ascending=False)


SAMPLE_COLS = ["DateApproved", "ProcessingMethod", "BorrowerState", "ProjectState", "LoanStatus",
               "InitialApprovalAmount", "BusinessType", "OriginatingLender", "RuralUrbanIndicator",
               "LMIIndicator", "JobsReported", "NAICSCode", "BusinessAgeDescription", "PAYROLL_PROCEED"]


def read_one_file(f, sample_frac, seed):
    """Aggregate one CSV and draw its model sample. Returns (group sums, crosstab, sample, rows)."""
    rng = np.random.default_rng([seed, zlib.crc32(os.path.basename(f).encode())])
    parts = {g: [] for g in GROUPS}
    crosstab, samples, rows, amounts = [], [], 0, []
    for ch in pd.read_csv(f, usecols=COLS, dtype=str, chunksize=500_000, low_memory=False):
        d = derive(ch)
        amounts.append(d.loc[d["resolved"] == 1, "amount"].to_numpy(float))
        crosstab.append(
            pd.DataFrame({
                "status": ch["LoanStatus"].fillna("Missing").str.strip(),
                "has_forgiveness_amount": ch["ForgivenessAmount"].notna(),
                "n": 1,
            }).groupby(["status", "has_forgiveness_amount"])["n"].sum()
        )
        for g in GROUPS:
            parts[g].append(d.groupby(g)[SUMS].sum())
        keep = rng.random(len(ch)) < sample_frac
        if keep.any():
            samples.append(pd.concat([ch.loc[keep, SAMPLE_COLS],
                                      d.loc[keep, ["chargeoff", "active", "fintech", "fintech_ext", "cap_20833"]]],
                                     axis=1))
        rows += len(ch)
    sums = {g: pd.concat(v).groupby(level=0).sum() for g, v in parts.items()}
    xt = pd.concat(crosstab).groupby(level=[0, 1]).sum()
    sample = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
    return sums, xt, sample, rows, np.concatenate(amounts) if amounts else np.array([])


def stream(files, sample_frac, seed, cache_dir=None):
    """Read every file. With cache_dir, each finished file is saved, so an interrupted
    run (a laptop going to sleep, a time-limited session) resumes where it stopped."""
    all_sums = {g: [] for g in GROUPS}
    xts, samples, total, amounts = [], [], 0, []
    t0 = time.time()
    for f in files:
        cached = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cached = os.path.join(cache_dir,
                                  f"{os.path.basename(f)}.s{sample_frac}.r{seed}.{FINTECH_LIST_VERSION}.pkl")
        if cached and os.path.exists(cached):
            sums, xt, sample, rows, amt = pd.read_pickle(cached)
            note = "cached"
        else:
            sums, xt, sample, rows, amt = read_one_file(f, sample_frac, seed)
            if cached:
                pd.to_pickle((sums, xt, sample, rows, amt), cached + ".tmp")
                os.replace(cached + ".tmp", cached)
            note = "read"
        for g in GROUPS:
            all_sums[g].append(sums[g])
        xts.append(xt)
        samples.append(sample)
        amounts.append(amt)
        total += rows
        print(f"  {os.path.basename(f)} ({note}): {total:,} loans so far ({time.time() - t0:.0f}s)", flush=True)
    tables = {g: rate_table(pd.concat(v).groupby(level=0).sum()) for g, v in all_sums.items()}
    xt = pd.concat(xts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    amt = np.concatenate(amounts)
    amount_stats = {"n": int(len(amt)), "mean": round(float(amt.mean()), 2), "median": round(float(np.median(amt)), 2),
                    "measure": "CurrentApprovalAmount, resolved loans"}
    return tables, xt, pd.concat(samples, ignore_index=True), total, amount_stats


def build_features(s: pd.DataFrame):
    """Application-time features only. Returns X, y for resolved loans."""
    r = s[s["active"] == 0].copy()
    for c in ("InitialApprovalAmount", "JobsReported", "PAYROLL_PROCEED"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    amt = r["InitialApprovalAmount"].clip(lower=0)
    jobs = r["JobsReported"].clip(lower=0)
    X = pd.DataFrame(index=r.index)
    X["log_amount"] = np.log1p(amt)
    X["log_jobs"] = np.log1p(jobs.fillna(0))
    X["jobs_missing"] = jobs.isna().astype(int)
    per_job = np.log1p(amt / jobs.where(jobs > 0))
    X["log_amount_per_job"] = per_job.fillna(per_job.median())
    X["payroll_share"] = (r["PAYROLL_PROCEED"] / amt.where(amt > 0)).clip(0, 1.5).fillna(0)
    X["round_1000"] = ((amt % 1000) == 0).astype(int)
    X["cap_20833"] = r["cap_20833"].astype(int)
    X["second_draw"] = (r["ProcessingMethod"].fillna("") == "PPS").astype(int)
    X["year2021"] = (r["DateApproved"].fillna("").str[-4:] == "2021").astype(int)
    X["rural"] = (r["RuralUrbanIndicator"].fillna("") == "R").astype(int)
    X["lmi_area"] = (r["LMIIndicator"].fillna("") == "Y").astype(int)
    X["fintech"] = r["fintech"].astype(int)
    X["fintech_ext"] = r["fintech_ext"].astype(int)  # robustness only, never a model input
    X["business_type"] = r["BusinessType"].fillna("Unknown")
    X["state"] = r["BorrowerState"].fillna(r["ProjectState"]).fillna("Unknown")
    X["business_age"] = r["BusinessAgeDescription"].fillna("Unanswered")
    X["naics2"] = r["NAICSCode"].fillna("").str[:2].replace("", "NA")
    top = r["OriginatingLender"].value_counts().index[:40]
    X["lender_top40"] = r["OriginatingLender"].where(r["OriginatingLender"].isin(top), "Other").fillna("Other")
    y = r["chargeoff"].astype(int)
    return X, y


NUM_FEATURES = ["log_amount", "log_jobs", "jobs_missing", "log_amount_per_job", "payroll_share", "round_1000",
                "cap_20833", "second_draw", "year2021", "rural", "lmi_area", "fintech"]
CAT_LOGIT = ["business_type", "state", "business_age", "naics2"]
CAT_GBM = CAT_LOGIT + ["lender_top40"]


def scores(p, y):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    y = np.asarray(y)
    order = np.argsort(-p)
    out = {"n": int(len(y)), "base_rate": round(float(y.mean()), 4),
           "roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
           "brier": round(brier_score_loss(y, p), 4)}
    for k in (0.05, 0.10):
        top = order[: int(k * len(y))]
        out[f"recall_top{int(k * 100)}pct"] = round(float(y[top].sum() / y.sum()), 4)
        out[f"precision_top{int(k * 100)}pct"] = round(float(y[top].mean()), 4)
    return out


def run_models(X, y, out_dir, seed, replicate):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    res = {"majority_class_accuracy": round(1 - float(y.mean()), 4)}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

    logit = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), NUM_FEATURES),
                           ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_LOGIT)]),
        LogisticRegression(max_iter=500),
    )
    logit.fit(Xtr, ytr)
    p_logit = logit.predict_proba(Xte)[:, 1]
    res["logit_random_split"] = scores(p_logit, yte)
    print("  logit:", res["logit_random_split"], flush=True)

    dtypes = {c: pd.CategoricalDtype(sorted(X[c].unique())) for c in CAT_GBM}

    def as_gbm(D):
        D = D[NUM_FEATURES + CAT_GBM].copy()
        for c in CAT_GBM:
            D[c] = D[c].astype(dtypes[c])
        return D

    def gbm():
        return HistGradientBoostingClassifier(max_iter=300, categorical_features="from_dtype",
                                              early_stopping=True, random_state=seed)

    g = gbm().fit(as_gbm(Xtr), ytr)
    p_gbm = g.predict_proba(as_gbm(Xte))[:, 1]
    res["gbm_random_split"] = scores(p_gbm, yte)
    print("  gbm:", res["gbm_random_split"], flush=True)

    g_nolender = HistGradientBoostingClassifier(max_iter=300, categorical_features="from_dtype",
                                                early_stopping=True, random_state=seed)
    cols_nl = [c for c in NUM_FEATURES + CAT_GBM if c not in ("lender_top40", "fintech")]
    g_nolender.fit(as_gbm(Xtr)[cols_nl], ytr)
    res["gbm_without_lender_features"] = scores(g_nolender.predict_proba(as_gbm(Xte)[cols_nl])[:, 1], yte)

    m2020 = X["year2021"] == 0
    if m2020.any() and (~m2020).any():
        gt = gbm().fit(as_gbm(X[m2020]), y[m2020])
        res["gbm_train2020_test2021"] = scores(gt.predict_proba(as_gbm(X[~m2020]))[:, 1], y[~m2020])
        print("  temporal:", res["gbm_train2020_test2021"], flush=True)

    # permutation importance (AUC drop) on up to 120,000 test loans
    rng = np.random.default_rng(seed)
    Xe = as_gbm(Xte).reset_index(drop=True)
    ye = yte.reset_index(drop=True)
    idx = rng.choice(len(Xe), min(120_000, len(Xe)), replace=False)
    Xs, ys = Xe.iloc[idx].reset_index(drop=True), ye.iloc[idx].reset_index(drop=True)
    base = roc_auc_score(ys, g.predict_proba(Xs)[:, 1])
    imp = {}
    for c in Xs.columns:
        Xp = Xs.copy()
        Xp[c] = Xp[c].sample(frac=1, random_state=seed).values
        imp[c] = round(base - roc_auc_score(ys, g.predict_proba(Xp)[:, 1]), 4)
    res["gbm_permutation_auc_drop"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

    if replicate:
        res["dissertation_replication"] = replicate_dissertation(X, y, seed)
        print("  replication:", res["dissertation_replication"], flush=True)

    plot_curves(yte, {"Logistic regression": p_logit, "Gradient boosting": p_gbm}, out_dir)
    return res


def replicate_dissertation(X, y, seed, n=250_000):
    """The dissertation's pipeline (upsample BEFORE split) next to the correct order."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.utils import resample

    S = X.sample(min(n, len(X)), random_state=seed)
    yS = y.loc[S.index]
    D = pd.get_dummies(S[["log_amount", "business_type", "state"]], columns=["business_type", "state"], drop_first=True).astype(float)

    def upsample(A, b):
        maj, mino = A[(b == 0).values], A[(b == 1).values]
        up = resample(mino, replace=True, n_samples=len(maj), random_state=seed)
        return pd.concat([maj, up]), pd.Series([0] * len(maj) + [1] * len(up), index=pd.concat([maj, up]).index)

    rf = lambda: RandomForestClassifier(n_estimators=50, max_depth=10, random_state=seed, n_jobs=-1)
    Ab, bb = upsample(D, yS)
    a, t, ya, yt = train_test_split(Ab, bb, test_size=0.3, random_state=seed)
    p = rf().fit(a, ya).predict_proba(t)[:, 1]
    leaky = {"accuracy": round(accuracy_score(yt, p > 0.5), 4), "roc_auc": round(roc_auc_score(yt, p), 4),
             "test_rows_copied_from_train": round(float(t.index.isin(a.index).mean()), 4)}
    a, t, ya, yt = train_test_split(D, yS, test_size=0.3, stratify=yS, random_state=seed)
    a2, ya2 = upsample(a, ya)
    p = rf().fit(a2, ya2).predict_proba(t)[:, 1]
    correct = {"accuracy": round(accuracy_score(yt, p > 0.5), 4), "roc_auc": round(roc_auc_score(yt, p), 4),
               "majority_class_accuracy": round(1 - float(yt.mean()), 4)}
    return {"upsample_before_split": leaky, "split_then_upsample_train_only": correct}


def odds_ratios(X, y, out_dir, seed, n=300_000, flag="fintech", name="table_logit_odds_ratios.csv"):
    import statsmodels.api as sm

    L = X.sample(min(n, len(X)), random_state=seed).copy()
    yL = y.loc[L.index].astype(float)
    if flag != "fintech":
        L["fintech"] = L[flag]
    top = L["business_type"].value_counts().index[:9]
    L["bt"] = L["business_type"].where(L["business_type"].isin(top), "Other")
    # States and territories with very few charge-offs in this sample (e.g. GU, MP, AS) are
    # pooled, so their dummies do not cause quasi-separation and non-convergence.
    co_by_state = yL.groupby(L["state"]).sum()
    small = co_by_state[co_by_state < 20].index
    L["state"] = L["state"].where(~L["state"].isin(small), "Pooled small states")
    Z = pd.get_dummies(L[["bt", "state"]], drop_first=False).astype(float)
    Z = Z.drop(columns=[c for c in ("bt_Corporation", "state_CA") if c in Z.columns])
    Z = Z.loc[:, Z.sum() > 0]
    num = ["log_amount", "log_jobs", "payroll_share", "cap_20833", "round_1000", "second_draw",
           "year2021", "rural", "lmi_area", "fintech"]
    Xl = sm.add_constant(pd.concat([L[num].astype(float), Z], axis=1))
    fit = sm.Logit(yL, Xl).fit(disp=0, maxiter=200, cov_type="HC1")
    keep = num + [c for c in Z.columns if c.startswith("bt_")]
    ci = fit.conf_int().loc[keep]
    tab = pd.DataFrame({"odds_ratio": np.exp(fit.params[keep]), "ci_low": np.exp(ci[0]),
                        "ci_high": np.exp(ci[1]), "p_value": fit.pvalues[keep]}).round(4)
    tab.attrs["note"] = "Reference: corporations, California, non-FinTech lender. State fixed effects not shown."
    tab.to_csv(os.path.join(out_dir, name))
    return {"n": int(fit.nobs), "pseudo_r2": round(float(fit.prsquared), 4), "fintech_flag": flag,
            "converged": bool(fit.mle_retvals.get("converged", False)),
            "pooled_states": [str(s) for s in small],
            "fintech_odds_ratio": float(tab.loc["fintech", "odds_ratio"]),
            "fintech_ci": [float(tab.loc["fintech", "ci_low"]), float(tab.loc["fintech", "ci_high"])]}


def plot_curves(y, preds, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    styles = ["--", "-"]  # distinguishable in black-and-white print
    for (name, p), ls in zip(preds.items(), styles):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=name, ls=ls)
        ax[1].plot(rec, prec, label=name, ls=ls)
    ax[0].plot([0, 1], [0, 1], ls=":", c="grey")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    ax[1].axhline(float(np.mean(y)), ls=":", c="grey", label="Base rate")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    for a in ax:
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure_roc_pr.png"), dpi=200)
    plt.close(fig)


def plot_rates(tables, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sb = tables["size_band"].reindex(SIZE_LABELS).dropna()
    ax[0].bar(sb.index, sb["chargeoff_rate"] * 100, color="#4C72B0")
    ax[0].set(ylabel="Charge-off rate (% of resolved loans)", title="By loan size")
    bt = tables["business_type"].head(10).sort_values("chargeoff_rate")
    labels = [" ".join(str(s).split()).replace("Company(LLC)", "Company (LLC)") for s in bt.index]
    ax[1].barh(labels, bt["chargeoff_rate"] * 100, color="#4C72B0")
    ax[1].set(xlabel="Charge-off rate (% of resolved loans)", title="By business type (10 largest)")
    ax[0].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure_chargeoff_rates.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder holding public_150k_plus_*.csv and public_up_to_150k_*.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sample", type=float, default=0.10)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--cache", default=None, help="folder for per-file results, so a stopped run can resume")
    ap.add_argument("--read-only", action="store_true", help="read files and write tables, skip the models")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.data, "public_150k_plus_*.csv"))) + \
        sorted(glob.glob(os.path.join(a.data, "public_up_to_150k_*.csv")),
               key=lambda p: int(os.path.basename(p).split("_")[4]))
    if a.max_files:
        files = files[: a.max_files]
    if not files:
        raise SystemExit(f"No PPP CSV files found in {a.data}")
    os.makedirs(a.out, exist_ok=True)

    print(f"1/4 Reading {len(files)} files")
    tables, xt, sample, total, amount_stats = stream(files, a.sample, a.seed, a.cache)
    xt.to_csv(os.path.join(a.out, "table_status_by_forgiveness.csv"))
    lt = tables["lender"]
    lt.insert(0, "fintech_ext", is_fintech(pd.Series(lt.index, index=lt.index), extended=True))
    lt.insert(0, "fintech", is_fintech(pd.Series(lt.index, index=lt.index)))
    for g, t in tables.items():
        t.to_csv(os.path.join(a.out, f"table_rates_by_{g}.csv"))
    lt[lt["fintech_ext"] == 1].to_csv(os.path.join(a.out, "table_fintech_lenders.csv"))
    plot_rates(tables, a.out)
    import platform
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__}
    for mod in ("sklearn", "statsmodels", "matplotlib"):
        try:
            versions[mod] = __import__(mod).__version__
        except ImportError:
            pass
    summary = {
        "data_files": [os.path.basename(f) for f in files],
        "fintech_list_version": FINTECH_LIST_VERSION,
        "software": versions,
        "loans_total": int(total),
        "resolved_loan_amount": amount_stats,
        "status_by_forgiveness_amount": {f"{k[0]} | has_forgiveness_amount={k[1]}": int(v) for k, v in xt.stack().items()},
    }
    print(xt)
    if a.read_only:
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print("Tables written; models skipped (--read-only).")
        return

    print("2/4 Building application-time features")
    X, y = build_features(sample)
    summary["model_sample"] = {"resolved_loans": int(len(y)), "chargeoff_rate": round(float(y.mean()), 4),
                               "sample_fraction": a.sample, "seed": a.seed}

    print("3/4 Fitting models")
    summary["models"] = run_models(X, y, a.out, a.seed, a.replicate)

    print("4/4 Logit odds ratios")
    summary["logit"] = odds_ratios(X, y, a.out, a.seed)
    summary["logit_extended_fintech"] = odds_ratios(X, y, a.out, a.seed, flag="fintech_ext",
                                                    name="table_logit_odds_ratios_extended_fintech.csv")
    print("  logit:", summary["logit"], "\n  extended list:", summary["logit_extended_fintech"], flush=True)

    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"Done. Results in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
