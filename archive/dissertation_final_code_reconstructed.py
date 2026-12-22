"""
Reconstruction of the final code behind Chapter 4 of the MSc dissertation
"Analysing Key Determinants of Loan Forgiveness Under the Paycheck Protection Program"
(Delwar Mahmud, Coventry University, 2024).

The original notebook was run on a 128 GB cloud machine and was not saved. This file rebuilds
it from the seven draft scripts, the outputs kept in the "Research Drafts" Google Doc and the
numbers printed in the dissertation. It reproduces the dissertation AS IT WAS RUN, including
its two errors, so the published numbers can be traced:

  * Sample: loans with a LoanStatusDate. This silently drops all 298,666 "Exemption 4" loans
    (loans still running), leaving 11,169,633 loans.
  * Target: "Forgiven" = LoanStatus == "Paid in Full" (10,606,826 loans) versus "Charged Off"
    (562,807 loans). The dissertation calls this forgiven / not forgiven.
  * Upsampling of the minority class BEFORE the 70/30 split (the leak). With all loans this
    gives a test set of exactly 6,364,096 loans, the support printed in Sections 4.2 and 4.3.

Evidence that this is the right reconstruction is printed at the end of the run (test-set
size, class supports, and the state and business-type rates in Figures 4.4.3 and 4.4.4.1).

Do NOT use these results in the working paper. Use ppp_chargeoff_analysis.py instead.

Usage
    python dissertation_final_code_reconstructed.py --data "E:\\Coventry University\\Semester 3\\Data" --out reconstructed
Options
    --fraction 0.05   share of loans used for the models (1.0 = the full run; needs about 32 GB RAM
                      and an hour or more; 0.05 runs on an 8 GB laptop and gives rates within about
                      one percentage point)
    --cache slim.pkl  save the slimmed data after the first read, so later runs start in seconds
    --no-plots        skip the figures
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

COLS = ["LoanStatus", "LoanStatusDate", "DateApproved", "CurrentApprovalAmount", "ForgivenessAmount",
        "ForgivenessDate", "BusinessType", "BorrowerState"]

# Numbers printed in the dissertation, for the comparison at the end
REPORTED = {
    "test_support_total": 6_364_096,
    "test_support_not_forgiven": 3_180_183,
    "test_support_forgiven": 3_183_913,
    "logit_accuracy": 0.7041,
    "rf_accuracy": 0.7088,
    "rf_roc_auc": 0.7743,
}


def load(data_dir, cache):
    if cache and os.path.exists(cache):
        print(f"Loading cached data from {cache}")
        return pd.read_pickle(cache)
    files = sorted(glob.glob(os.path.join(data_dir, "public_150k_plus_*.csv"))) + \
        sorted(glob.glob(os.path.join(data_dir, "public_up_to_150k_*.csv")))
    if not files:
        raise SystemExit(f"No PPP files in {data_dir}")
    parts, t0 = [], time.time()
    for f in files:
        for ch in pd.read_csv(f, usecols=COLS, dtype=str, chunksize=500_000, low_memory=False):
            ch["CurrentApprovalAmount"] = pd.to_numeric(ch["CurrentApprovalAmount"], errors="coerce").astype("float32")
            ch["ForgivenessAmount"] = pd.to_numeric(ch["ForgivenessAmount"], errors="coerce").astype("float32")
            ch["has_status_date"] = ch["LoanStatusDate"].notna()
            for c in ("LoanStatus", "BusinessType", "BorrowerState"):
                ch[c] = ch[c].str.strip().astype("category")
            parts.append(ch.drop(columns=["LoanStatusDate", "DateApproved", "ForgivenessDate"]))
        print(f"  read {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    for c in ("LoanStatus", "BusinessType", "BorrowerState"):
        df[c] = df[c].astype("object").astype("category")
    df = df.rename(columns={"BorrowerState": "State"})  # the dissertation's figures label it "State"
    if cache:
        df.to_pickle(cache)
    return df


def descriptives(df, out):
    """Tables 4.1.1-4.1.3, 4.4.2, 4.4.3 and the rates in Figures 4.4.3 and 4.4.4.1."""
    print(f"\nAll loans in the files: {len(df):,}")
    print(df["LoanStatus"].value_counts(dropna=False).to_string())
    d = df[df["has_status_date"]].copy()                 # <- drops every Exemption 4 loan
    print(f"Loans with a LoanStatusDate (the dissertation's sample): {len(d):,}")
    d["Forgiven"] = (d["LoanStatus"] == "Paid in Full").astype("int8")   # <- the target as run
    t411 = d[["CurrentApprovalAmount", "ForgivenessAmount"]].describe().T
    t412 = d.groupby("BusinessType", observed=True).agg(count=("BusinessType", "size"),
                                                         avg_forgiveness=("ForgivenessAmount", "mean"))
    t413 = d.groupby("State", observed=True)["CurrentApprovalAmount"].mean().rename("avg_loan")
    rate_state = d.groupby("State", observed=True)["Forgiven"].mean().sort_values(ascending=False)
    rate_btype = d.groupby("BusinessType", observed=True)["Forgiven"].mean().sort_values(ascending=False)
    t411.to_csv(os.path.join(out, "table_4_1_1_amounts.csv"))
    t412.sort_values("count", ascending=False).to_csv(os.path.join(out, "table_4_1_2_and_4_4_2_business_type.csv"))
    t413.to_csv(os.path.join(out, "table_4_1_3_and_4_4_3_avg_loan_by_state.csv"))
    rate_state.to_csv(os.path.join(out, "figure_4_4_3_rate_by_state.csv"))
    rate_btype.to_csv(os.path.join(out, "figure_4_4_4_1_rate_by_business_type.csv"))
    print("\nTable 4.1.1"); print(t411[["count", "mean", "50%", "std"]].round(0).to_string())
    print("\nRate by state, top 5 and CA/NY:"); print(rate_state.head(5).round(3).to_string())
    print(rate_state.reindex(["CA", "NY"]).round(3).to_string())
    return d, rate_state


def models(d, out, fraction, seed, plots):
    from scipy import sparse
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.utils import resample
    from sklearn.model_selection import train_test_split

    m = d[["CurrentApprovalAmount", "BusinessType", "State", "Forgiven"]].dropna(subset=["CurrentApprovalAmount"])
    if fraction < 1:
        m = m.sample(frac=fraction, random_state=seed)
    print(f"\nModel rows before upsampling: {len(m):,}  (fraction {fraction})")

    # Upsample the minority class (Charged Off) to the size of the majority, BEFORE splitting
    maj = np.flatnonzero(m["Forgiven"].to_numpy() == 1)
    mino = np.flatnonzero(m["Forgiven"].to_numpy() == 0)
    mino_up = resample(mino, replace=True, n_samples=len(maj), random_state=42)
    idx = np.concatenate([maj, mino_up])
    y = m["Forgiven"].to_numpy()[idx]

    # Design matrix kept sparse so the full run fits in memory: scaled amount + one-hot dummies
    amt = StandardScaler().fit_transform(m[["CurrentApprovalAmount"]].to_numpy()[idx])
    enc = OneHotEncoder(drop="first", handle_unknown="ignore", dtype=np.float32)
    dummies = enc.fit_transform(m[["BusinessType", "State"]].astype(str).to_numpy()[idx])
    X = sparse.hstack([sparse.csr_matrix(amt.astype(np.float32)), dummies]).tocsr()
    names = ["CurrentApprovalAmount"] + list(enc.get_feature_names_out(["BusinessType", "State"]))

    Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, idx, test_size=0.3, random_state=42)
    copied = np.isin(ite, itr).mean()
    print(f"Test set: {len(yte):,} rows; not forgiven {int((yte == 0).sum()):,}, forgiven {int((yte == 1).sum()):,}")
    print(f"Share of test rows that are copies of training rows: {copied:.1%}  <- the leak")

    res = {}
    logit = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    p = logit.predict(Xte)
    print("\nLogistic regression (Section 4.2)")
    print(classification_report(yte, p, digits=4, target_names=["Not Forgiven", "Forgiven"]))
    print(confusion_matrix(yte, p))
    res["logit_accuracy"] = float((p == yte).mean())

    rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    prob = rf.predict_proba(Xte)[:, 1]
    p = (prob > 0.5).astype(int)
    print("\nRandom forest (Section 4.3)")
    print(classification_report(yte, p, digits=4, target_names=["Not Forgiven", "Forgiven"]))
    print(confusion_matrix(yte, p))
    res["rf_accuracy"] = float((p == yte).mean())
    res["rf_roc_auc"] = float(roc_auc_score(yte, prob))
    res["test_support_total"] = int(len(yte))
    res["copied_share"] = float(copied)
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    imp.to_csv(os.path.join(out, "figure_4_4_4_3_feature_importance.csv"))
    print("\nTop features:"); print(imp.head(8).round(4).to_string())

    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fpr, tpr, _ = roc_curve(yte, prob)
        plt.figure(figsize=(10, 6)); plt.plot(fpr, tpr, label=f"ROC curve (AUC = {res['rf_roc_auc']:.2f})")
        plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("Random Forest ROC Curve"); plt.legend(loc="lower right")
        plt.savefig(os.path.join(out, "figure_4_3_1_1_roc.png"), dpi=150); plt.close()
    return res


def pca_kmeans(d, out, seed, plots, n=500_000):
    """Figures 4.4.1 and 4.4.2: PCA and k-means on the two standardised amounts."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    c = d[["CurrentApprovalAmount", "ForgivenessAmount"]].dropna()
    c = c.sample(min(n, len(c)), random_state=seed)
    Z = StandardScaler().fit_transform(c)
    pcs = PCA(n_components=2).fit_transform(Z)
    lab = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Z)
    print(f"\nPCA: PC1 max {pcs[:, 0].max():.1f} (dissertation figure runs to about 55); "
          "clusters split along loan size")
    print(c.assign(cluster=lab).groupby("cluster")["CurrentApprovalAmount"].agg(["size", "min", "max"]).round(0).to_string())
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4)); plt.scatter(pcs[:, 0], pcs[:, 1], c=lab, s=4, cmap="Set1")
        plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2"); plt.title("PCA of PPP Loan Data")
        plt.savefig(os.path.join(out, "figure_4_4_1_pca.png"), dpi=150); plt.close()
        plt.figure(figsize=(6, 4)); plt.scatter(c["CurrentApprovalAmount"], c["ForgivenessAmount"], c=lab, s=4, cmap="Set1")
        plt.xlabel("Current Approval Amount"); plt.ylabel("Forgiveness Amount"); plt.title("K-Means Clustering of PPP Loans")
        plt.savefig(os.path.join(out, "figure_4_4_2_kmeans.png"), dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="reconstructed")
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load(a.data, a.cache)
    d, _ = descriptives(df, a.out)
    del df
    if a.skip_models:
        return
    res = models(d, a.out, a.fraction, a.seed, not a.no_plots)
    pca_kmeans(d, a.out, a.seed, not a.no_plots)

    print("\nComparison with the dissertation")
    scale = a.fraction
    for k in ("logit_accuracy", "rf_accuracy", "rf_roc_auc"):
        print(f"  {k:<22} reproduced {res[k]:.4f}   reported {REPORTED[k]:.4f}")
    print(f"  {'test set size':<22} reproduced {res['test_support_total']:,}   reported {REPORTED['test_support_total']:,}"
          + ("" if scale == 1 else f" (x{scale} at this fraction = {REPORTED['test_support_total'] * scale:,.0f})"))
    pd.Series(res).to_csv(os.path.join(a.out, "reproduced_vs_reported.csv"))


if __name__ == "__main__":
    main()
