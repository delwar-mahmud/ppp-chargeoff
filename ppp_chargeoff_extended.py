"""
PPP charge-off: extended analysis on every resolved loan.

Adds to ppp_chargeoff_analysis.py:
  1. dollar losses and the timing of charge-offs
  2. linear probability and logit models on all resolved loans, with standard errors
     clustered by lender (CRV1), a leave-one-lender-out jackknife (CRV3) and size bins
  3. lender, lender-by-month and county fixed effects
  4. a decomposition of the FinTech / non-FinTech gap
  5. the 4 March 2021 rule change for Schedule C filers (weekly event study and DiD)
  6. application-time red flags within lender and month
  7. prediction on all loans: random split, unseen lenders, and forward in time
  8. bounds for loans still running, subsamples, and the later SBA data release

Usage:  python ppp_chargeoff_extended.py --data DIR --out DIR --work DIR [--data2 DIR2] [--steps 1,2,...]
"""
import argparse, glob, json, os, time, gc
import numpy as np
import polars as pl

FINTECH = ["cross river", "capital plus", "harvest small business", "benworth", "fountainhead", "itria",
           "prestamos", "readycap", "celtic bank", "webbank", "kabbage", "square capital", "newtek",
           "mbe capital", "capital one", "american lending center", "dreamspring", "funding circle",
           "intuit", "fundbox", "live oak bank"]
FINTECH_EXACT = ["legacy bank"]
FINTECH_EXTRA = ["customers bank", "lendistry", "leader bank", "bluevine"]
SCHED_C = ["Sole Proprietorship", "Self-Employed Individuals", "Independent Contractors"]
CONTROL = ["Corporation", "Subchapter S Corporation", "Partnership", "Limited Liability Partnership"]
MAIN_BT = ["Sole Proprietorship", "Limited Liability Company", "Corporation", "Subchapter S Corporation",
           "Self-Employed Individuals", "Independent Contractors", "Non-Profit Organization", "Partnership",
           "Single Member LLC", "Limited Liability Partnership"]
SIZE_EDGES = [5e3, 1e4, 1.5e4, 2e4, 2.5e4, 5e4, 1e5, 1.5e5, 3.5e5, 1e6]
SIZE_NAMES = ["0-5k", "5-10k", "10-15k", "15-20k", "20-25k", "25-50k", "50-100k", "100-150k", "150-350k",
              "350k-1m", "over 1m"]
SIZE_REF = "25-50k"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def fintech_flag(name, extended=False):
    x = (name or "").lower().strip()
    return int(any(k in x for k in FINTECH + (FINTECH_EXTRA if extended else [])) or x in FINTECH_EXACT)


# ------------------------------------------------------------------ prepare
def prepare(data, path):
    if os.path.exists(path):
        log("using", path)
        return pl.read_parquet(path)
    files = sorted(glob.glob(os.path.join(data, "public_150k_plus_*.csv")) +
                   glob.glob(os.path.join(data, "public_up_to_150k_*.csv")))
    assert files, f"no PPP files in {data}"
    need = ["LoanNumber", "DateApproved", "ProcessingMethod", "BorrowerName", "BorrowerAddress", "BorrowerState",
            "BorrowerZip", "ProjectState", "ProjectCountyName", "LoanStatus", "LoanStatusDate",
            "InitialApprovalAmount", "CurrentApprovalAmount", "RuralUrbanIndicator", "LMIIndicator",
            "BusinessAgeDescription", "JobsReported", "NAICSCode", "Race", "BusinessType",
            "OriginatingLenderLocationID", "OriginatingLender", "ForgivenessAmount", "PAYROLL_PROCEED"]
    out = []
    for f in files:
        d = pl.read_csv(f, columns=need, infer_schema_length=0, encoding="utf8-lossy")
        num = lambda c: pl.col(c).cast(pl.Float64, strict=False)
        txt = lambda c: pl.col(c).fill_null("").str.strip_chars()
        d = d.with_columns(
            date=pl.col("DateApproved").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
            sdate=pl.col("LoanStatusDate").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
            amt=num("InitialApprovalAmount"), cur=num("CurrentApprovalAmount"),
            forg=num("ForgivenessAmount").fill_null(0.0), jobs=num("JobsReported"), payroll=num("PAYROLL_PROCEED"),
            status=txt("LoanStatus"), draw2=(txt("ProcessingMethod") == "PPS").cast(pl.Int8),
            bt=txt("BusinessType").str.replace_all(r"\s+", " "),
            state=pl.coalesce("BorrowerState", "ProjectState").fill_null("Unknown"),
            county=(pl.col("ProjectState").fill_null("") + "|" + pl.col("ProjectCountyName").fill_null("")),
            lender_id=(pl.col("OriginatingLenderLocationID").fill_null("NA")),
            lender=pl.col("OriginatingLender").fill_null("Unknown"),
            rural=(txt("RuralUrbanIndicator") == "R").cast(pl.Int8), lmi=(txt("LMIIndicator") == "Y").cast(pl.Int8),
            age=txt("BusinessAgeDescription"), naics=txt("NAICSCode"), race=txt("Race"),
            name=txt("BorrowerName").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", ""),
            addr=txt("BorrowerAddress").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", ""),
            zip5=txt("BorrowerZip").str.slice(0, 5),
        ).select("LoanNumber", "date", "sdate", "amt", "cur", "forg", "jobs", "payroll", "status", "draw2", "bt", "state",
                 "county", "lender_id", "lender", "rural", "lmi", "age", "naics", "race", "name", "addr", "zip5")
        out.append(d)
        log("read", os.path.basename(f), d.height)
    df = pl.concat(out)
    del out
    gc.collect()
    df = df.with_columns(
        bt=pl.col("bt").str.replace(r"Limited Liability Company\s*\(LLC\)|Limited Liability Company\(LLC\)", "Limited Liability Company"),
        paid=(pl.col("status") == "Paid in Full").cast(pl.Int8),
        co=(pl.col("status") == "Charged Off").cast(pl.Int8),
        active=(pl.col("status") == "Exemption 4").cast(pl.Int8),
        year=pl.col("date").dt.year(), ym=pl.col("date").dt.strftime("%Y-%m"),
    ).with_columns(
        bt9=pl.when(pl.col("bt").is_in(MAIN_BT)).then(pl.col("bt")).otherwise(pl.lit("Other")),
        schedc=pl.col("bt").is_in(SCHED_C).cast(pl.Int8),
        cap=pl.col("amt").is_between(20832, 20834).cast(pl.Int8),
        round1000=((pl.col("amt") % 1000) == 0).cast(pl.Int8),
        naics2=pl.when(pl.col("naics").str.len_chars() >= 2).then(pl.col("naics").str.slice(0, 2)).otherwise(pl.lit("NA")),
        naics3=pl.when(pl.col("naics").str.len_chars() >= 3).then(pl.col("naics").str.slice(0, 3)).otherwise(pl.lit("NA")),
        log_amt=(pl.col("amt").clip(0) + 1).log(),
        log_jobs=(pl.col("jobs").fill_null(0).clip(0) + 1).log(),
        payshare=(pl.col("payroll") / pl.col("amt")).clip(0, 1.5).fill_nan(0).fill_null(0),
        size=pl.col("amt").cut(SIZE_EDGES, labels=SIZE_NAMES, left_closed=False).cast(pl.String),
        age3=pl.when(pl.col("age").str.contains("Existing")).then(pl.lit("Existing"))
             .when(pl.col("age").str.contains("(?i)new business|startup|start")).then(pl.lit("New"))
             .otherwise(pl.lit("Unanswered")),
        co_dollars=pl.col("co") * (pl.col("cur") - pl.col("forg")).clip(0),
    )
    names = df["lender"].unique().to_list()
    df = df.with_columns(
        fintech=pl.col("lender").replace_strict({n: fintech_flag(n) for n in names}, return_dtype=pl.Int8),
        fintech_ext=pl.col("lender").replace_strict({n: fintech_flag(n, True) for n in names}, return_dtype=pl.Int8))
    # red flags ------------------------------------------------------------
    first = df.filter((pl.col("draw2") == 0) & (pl.col("addr").str.len_chars() >= 6) & (pl.col("addr") != "NA") &
                      (pl.col("zip5").str.len_chars() == 5))
    ad = first.group_by("addr", "zip5").agg(addr_names=pl.col("name").n_unique())
    du = first.group_by("name", "addr", "zip5").agg(dup=pl.len())
    df = df.join(ad, on=["addr", "zip5"], how="left").join(du, on=["name", "addr", "zip5"], how="left")
    df = df.with_columns(
        paypj=pl.when((pl.col("jobs") >= 2) & (pl.col("amt") > 0)).then(pl.col("amt") / pl.col("jobs") * 12 / 2.5))
    med = df.filter(pl.col("paypj").is_not_null()).group_by("naics3", "state").agg(med=pl.col("paypj").median(), k=pl.len())
    df = df.join(med, on=["naics3", "state"], how="left").with_columns(
        addr2=(pl.col("addr_names") == 2).fill_null(False).cast(pl.Int8),
        addr3=(pl.col("addr_names") >= 3).fill_null(False).cast(pl.Int8),
        dupfirst=((pl.col("dup") >= 2) & (pl.col("draw2") == 0)).fill_null(False).cast(pl.Int8),
        highpay=((pl.col("paypj") > 3 * pl.col("med")) & (pl.col("k") >= 50)).fill_null(False).cast(pl.Int8),
    ).drop("name", "addr", "zip5", "addr_names", "dup", "med", "k", "paypj", "payroll", "naics", "age")
    df.write_parquet(path)
    log("saved", path, df.shape)
    return df


# ------------------------------------------------------------------ design matrix helpers
CONT = ["fintech", "cap", "round1000", "draw2", "rural", "lmi", "payshare", "log_jobs"]
BLOCKS = {"bt9": "Corporation", "size": SIZE_REF, "ym": "2020-04", "age3": "Existing", "naics2": "72", "state": "CA"}


class Design:
    """Dense chunks of continuous + one-hot columns, built from integer codes."""

    def __init__(self, df, cont, blocks, drop_small=True):
        self.names, self.parts = ["const"], []
        self.n = df.height
        self.cont = [df[c].cast(pl.Float64).fill_null(0).to_numpy() for c in cont]
        self.names += list(cont)
        for c, ref in blocks.items():
            cats = df[c].fill_null("NA").value_counts(sort=True)
            lv = [str(v) for v in cats[c].to_list()]
            if ref not in lv:
                ref = lv[0]
            lv = [ref] + sorted(v for v in lv if v != ref)
            m = {v: i for i, v in enumerate(lv)}
            code = df[c].fill_null("NA").replace_strict(m, return_dtype=pl.Int32).to_numpy()
            self.parts.append((code, len(lv)))
            self.names += [f"{c}={v}" for v in lv[1:]]
        self.k = len(self.names)

    def chunk(self, idx):
        X = np.zeros((len(idx), self.k))
        X[:, 0] = 1.0
        j = 1
        for v in self.cont:
            X[:, j] = v[idx]
            j += 1
        r = np.arange(len(idx))
        for code, m in self.parts:
            c = code[idx]
            ok = c > 0
            X[r[ok], j + c[ok] - 1] = 1.0
            j += m - 1
        return X


def codes(s):
    return s.rank("dense").cast(pl.Int64).to_numpy() - 1


def ols_cluster(D, y, cl, jack=False, treated=None):
    """OLS with CRV1; optional exact leave-one-cluster-out jackknife (CRV3)."""
    G = cl.max() + 1
    order = np.argsort(cl, kind="stable")
    bounds = np.searchsorted(cl[order], np.arange(G + 1))
    k = D.k
    A, b = np.zeros((k, k)), np.zeros(k)
    Ag = np.zeros((G, k, k), dtype=np.float64) if jack else None
    bg = np.zeros((G, k))
    step = 400_000
    for g in range(G):
        for s in range(bounds[g], bounds[g + 1], step):
            idx = order[s:min(s + step, bounds[g + 1])]
            X = D.chunk(idx)
            a_ = X.T @ X
            b_ = X.T @ y[idx]
            A += a_
            bg[g] += b_
            if jack:
                Ag[g] += a_
    b = bg.sum(0)
    keep = np.diag(A) > 0
    Ai = np.zeros_like(A)
    Ai[np.ix_(keep, keep)] = np.linalg.pinv(A[np.ix_(keep, keep)], hermitian=True)
    beta = Ai @ b
    S = np.zeros((G, k))
    rss = 0.0
    for s in range(0, D.n, step):
        idx = order[s:s + step]
        X = D.chunk(idx)
        e = y[idx] - X @ beta
        rss += e @ e
        c = cl[idx]
        for j in range(k):
            S[:, j] += np.bincount(c, X[:, j] * e, minlength=G)
    adj = G / (G - 1) * (D.n - 1) / (D.n - k)
    V1 = adj * Ai @ (S.T @ S) @ Ai
    tss = ((y - y.mean()) ** 2).sum()
    out = {"beta": beta, "se1": np.sqrt(np.maximum(np.diag(V1), 0)), "r2": 1 - rss / tss, "n": D.n, "G": int(G),
           "names": D.names}
    if jack:
        B = np.zeros((G, k))
        for g in range(G):
            M = A - Ag[g]
            kp = np.diag(M) > 1e-9
            sol = np.zeros(k)
            sol[kp] = np.linalg.lstsq(M[np.ix_(kp, kp)], (b - bg[g])[kp], rcond=1e-10)[0]
            B[g] = sol
        dv = B - beta
        out["se3"] = np.sqrt((G - 1) / G * (dv ** 2).sum(0))
        out["loo"] = B
    return out


def logit_cluster(D, y, cl, iters=12):
    k, G = D.k, cl.max() + 1
    beta = np.zeros(k)
    p0 = y.mean()
    beta[0] = np.log(p0 / (1 - p0))
    step = 400_000
    allidx = np.arange(D.n)
    for it in range(iters):
        H, g, ll = np.zeros((k, k)), np.zeros(k), 0.0
        for s in range(0, D.n, step):
            idx = allidx[s:s + step]
            X = D.chunk(idx)
            eta = np.clip(X @ beta, -30, 30)
            p = 1 / (1 + np.exp(-eta))
            w = p * (1 - p)
            H += (X * w[:, None]).T @ X
            g += X.T @ (y[idx] - p)
            ll += (y[idx] * eta - np.logaddexp(0, eta)).sum()
        d = np.linalg.pinv(H, hermitian=True) @ g
        beta += d
        if np.abs(d).max() < 1e-8:
            break
    Hi = np.linalg.pinv(H, hermitian=True)
    S = np.zeros((G, k))
    for s in range(0, D.n, step):
        idx = allidx[s:s + step]
        X = D.chunk(idx)
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        e = y[idx] - p
        for j in range(k):
            S[:, j] += np.bincount(cl[idx], X[:, j] * e, minlength=G)
    V = G / (G - 1) * Hi @ (S.T @ S) @ Hi
    ll0 = D.n * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
    return {"beta": beta, "se": np.sqrt(np.diag(V)), "pr2": float(1 - ll / ll0), "iters": it + 1, "last_step": float(np.abs(d).max()), "last_step_term": D.names[int(np.abs(d).argmax())], "names": D.names,
            "n": D.n, "G": int(G)}


def table(res, path, se="se1", scale=100):
    d = {"term": res["names"], "coef": res["beta"] * scale, "se": res[se] * scale}
    if "se3" in res:
        d["se_jackknife"] = res["se3"] * scale
    t = pl.DataFrame(d)
    t = t.with_columns(lo=pl.col("coef") - 1.96 * pl.col("se"), hi=pl.col("coef") + 1.96 * pl.col("se"))
    t.write_csv(path)
    return t


# ------------------------------------------------------------------ steps
def step1(df, out, J):
    r = df.filter(pl.col("active") == 0)

    def rates(g):
        t = r.group_by(g).agg(n=pl.len(), co=pl.col("co").sum(), dollars=pl.col("cur").sum(),
                              co_dollars=pl.col("co_dollars").sum()).with_columns(
            rate=100 * pl.col("co") / pl.col("n"), dollar_rate=100 * pl.col("co_dollars") / pl.col("dollars")).sort("n", descending=True)
        t.write_csv(os.path.join(out, "desc_" + "_".join(g if isinstance(g, list) else [g]) + ".csv"))
        return t

    tot = r.select(n=pl.len(), co=pl.col("co").sum(), dollars=pl.col("cur").sum(), co_dollars=pl.col("co_dollars").sum()).to_dicts()[0]
    J["totals"] = tot | {"all_loans": df.height, "active": int(df["active"].sum()),
                         "lender_ids": r["lender_id"].n_unique(), "lender_names": r["lender"].n_unique(),
                         "fintech_ids": r.filter(pl.col("fintech") == 1)["lender_id"].n_unique()}
    for g in ["size", "bt9", "fintech", "fintech_ext", "year", "ym", "schedc", "cap", "round1000", "addr2", "addr3", "dupfirst",
              "highpay", "draw2", "naics2", "age3", ["fintech", "year"], ["fintech", "schedc"], ["fintech", "schedc", "year"],
              ["fintech", "size"], ["schedc", "ym"], ["race"]]:
        rates(g)
    q = r.filter(pl.col("co") == 1).group_by(m=pl.col("sdate").dt.strftime("%Y-%m"), fintech="fintech").agg(n=pl.len()).sort("m")
    q.write_csv(os.path.join(out, "desc_chargeoff_month.csv"))
    a = df.group_by("fintech", "year").agg(n=pl.len(), active=pl.col("active").sum())
    a.write_csv(os.path.join(out, "desc_active.csv"))
    log("step1", J["totals"])


def mainfit(df, y, out, tag, cont=CONT, blocks=BLOCKS, jack=False):
    D = Design(df, cont, blocks)
    cl = codes(df["lender_id"])
    res = ols_cluster(D, y, cl, jack=jack)
    t = table(res, os.path.join(out, f"lpm_{tag}.csv"))
    f = t.filter(pl.col("term") == cont[0]).to_dicts()[0]
    log("lpm", tag, "n", res["n"], "G", res["G"], "r2", round(res["r2"], 4), f)
    return res, t, cl, f | {"n": res["n"], "G": res["G"], "r2": res["r2"], "mean_y": float(y.mean() * 100)}


def step2(df, out, J):
    r = df.filter(pl.col("active") == 0)
    y = r["co"].cast(pl.Float64).to_numpy()
    J["lpm"] = {}
    # raw gap
    res, t, cl, f = mainfit(r, y, out, "raw", ["fintech"], {})
    J["lpm"]["raw"] = f
    # full, with jackknife
    res, t, cl, f = mainfit(r, y, out, "full", jack=True)
    ids = r.select("lender_id", "lender", "fintech").unique("lender_id")
    m = dict(zip(ids["lender_id"].to_list(), zip(ids["lender"].to_list(), ids["fintech"].to_list())))
    uniq = r["lender_id"].unique().sort().to_list()
    loo = [(m[u][0], float(res["loo"][g, 1] * 100)) for g, u in enumerate(uniq) if m[u][1] == 1]
    f["leave_one_fintech_out"] = sorted(loo, key=lambda z: z[1])
    non = [float(res["loo"][g, 1] * 100) for g, u in enumerate(uniq) if m[u][1] == 0]
    f["leave_one_other_out_range"] = [min(non), max(non)]
    J["lpm"]["full"] = f
    # decomposition with the pooled coefficients
    ft = r["fintech"].to_numpy() == 1
    D = Design(r, CONT, BLOCKS)
    m1, m0, n1, n0 = np.zeros(D.k), np.zeros(D.k), ft.sum(), (~ft).sum()
    for s in range(0, D.n, 400_000):
        idx = np.arange(s, min(s + 400_000, D.n))
        X = D.chunk(idx)
        w = ft[idx]
        m1 += X[w].sum(0)
        m0 += X[~w].sum(0)
    diff = m1 / n1 - m0 / n0
    contrib = diff * res["beta"] * 100
    grp = {"FinTech lender (unexplained)": lambda n: n == "fintech", "Legal form": lambda n: n.startswith("bt9="),
           "Loan size, $20,833 and round amounts": lambda n: n.startswith("size=") or n in ("cap", "round1000"),
           "Approval month and second draw": lambda n: n.startswith("ym=") or n == "draw2",
           "Industry, jobs, payroll share and business age": lambda n: n.startswith("naics2=") or n.startswith("age3=") or n in ("log_jobs", "payshare"),
           "State, rural and low-income area": lambda n: n.startswith("state=") or n in ("rural", "lmi")}
    J["decomposition"] = {k: float(sum(c for n, c in zip(D.names, contrib) if fn(n))) for k, fn in grp.items()}
    J["decomposition"]["total gap"] = float((y[ft].mean() - y[~ft].mean()) * 100)
    log("decomposition", J["decomposition"])
    # log amount instead of bins
    _, _, _, f = mainfit(r, y, out, "logamt", ["log_amt"] + CONT, {k: v for k, v in BLOCKS.items() if k != "size"})
    J["lpm"]["logamt"] = f
    _, _, _, f = mainfit(r, y, out, "extended_list", ["fintech_ext"] + CONT[1:])
    J["lpm"]["extended_list"] = f
    # logit
    D = Design(r, CONT, BLOCKS)
    lg = logit_cluster(D, y, cl)
    pl.DataFrame({"term": lg["names"], "or": np.exp(lg["beta"]), "lo": np.exp(lg["beta"] - 1.96 * lg["se"]),
                  "hi": np.exp(lg["beta"] + 1.96 * lg["se"])}).write_csv(os.path.join(out, "logit_full.csv"))
    J["logit"] = {"pr2": lg["pr2"], "iters": lg["iters"], "last_step": lg["last_step"], "last_step_term": lg["last_step_term"], "n": lg["n"], "fintech_or": float(np.exp(lg["beta"][1])),
                  "ci": [float(np.exp(lg["beta"][1] - 1.96 * lg["se"][1])), float(np.exp(lg["beta"][1] + 1.96 * lg["se"][1]))]}
    log("logit", J["logit"])


FE_VARS = ["cap", "round1000", "draw2", "rural", "lmi", "payshare", "log_jobs"]


def fe_frame(r, extra=()):
    d = r.select(["co", "lender_id", "ym", "state", "county", "naics3", "fintech"] + FE_VARS + list(extra) + ["bt9", "size", "age3"])
    cols, names = [], []
    for c, ref in [("bt9", "Corporation"), ("size", SIZE_REF), ("age3", "Existing")]:
        for v in sorted(d[c].unique().to_list()):
            if v != ref:
                nm = c + "_" + "".join(ch if ch.isalnum() else "_" for ch in v)
                cols.append((pl.col(c) == v).cast(pl.Float64).alias(nm))
                names.append(nm)
    d = d.with_columns(cols).with_columns([pl.col(c).cast(pl.Float64) for c in ["co"] + FE_VARS + list(extra)])
    for c in ["lender_id", "ym", "state", "county", "naics3"]:
        d = d.with_columns(pl.Series(c + "_c", codes(d[c])))
    d = d.with_columns(lm=(pl.col("lender_id_c") * 100 + pl.col("ym_c")))
    return d.select(["co", "lender_id_c", "ym_c", "state_c", "county_c", "naics3_c", "lm", "fintech"] + FE_VARS + list(extra) + names).to_pandas(), names


def feols(pf, fml, d, cl="lender_id_c"):
    f = pf.feols(fml, data=d, vcov={"CRV1": cl}, lean=True, copy_data=False)
    t = f.tidy().reset_index()
    return f, t


def step3(df, out, J):
    import pyfixest as pf
    r = df.filter(pl.col("active") == 0)
    d, names = fe_frame(r)
    rhs = " + ".join(FE_VARS + names)
    J["fe"] = {}
    for tag, fe in [("lender", "lender_id_c + ym_c + state_c + naics3_c"), ("lender_month_county", "lm + county_c + naics3_c")]:
        f, t = feols(pf, f"co ~ {rhs} | {fe}", d)
        for c in ("Estimate", "Std. Error", "2.5%", "97.5%"):
            t[c] *= 100
        t.to_csv(os.path.join(out, f"fe_{tag}.csv"), index=False)
        J["fe"][tag] = {"n": int(f._N), "r2": float(f._r2)}
        log("fe", tag, J["fe"][tag])
        print(t[["Coefficient", "Estimate", "Std. Error"]].round(3).to_string(), flush=True)
        del f
        gc.collect()
    # explained variation: borrower and loan traits alone, lender alone, both
    f, _ = feols(pf, f"co ~ {rhs} | ym_c + state_c + naics3_c", d)
    J["fe"]["r2_borrower_only"] = float(f._r2)
    f, _ = feols(pf, "co ~ cap | lender_id_c", d.assign(cap=np.random.default_rng(1).normal(size=len(d))))
    J["fe"]["r2_lender_only"] = float(f._r2)
    log("r2", J["fe"])


def step5(df, out, J):
    """4 March 2021: Schedule C filers may use gross income."""
    import pyfixest as pf
    import datetime as dt
    J["rule"] = {}
    w0, w1 = dt.date(2021, 1, 11), dt.date(2021, 5, 31)
    base = df.filter((pl.col("active") == 0) & pl.col("date").is_between(w0, w1))
    specs = {"first_draw": base.filter(pl.col("draw2") == 0), "second_draw": base.filter(pl.col("draw2") == 1)}
    for tag, b in specs.items():
        s = b.filter((pl.col("bt").is_in(SCHED_C) & (pl.col("jobs").fill_null(1) <= 1)) |
                     (pl.col("bt").is_in(CONTROL) & (pl.col("jobs").fill_null(1) <= 10)))
        s = s.with_columns(week=((pl.col("date") - pl.lit(w0)).dt.total_days() // 7).cast(pl.Int32),
                           treat=pl.col("schedc").cast(pl.Float64), post=(pl.col("date") > dt.date(2021, 3, 4)).cast(pl.Float64))
        wk = s.group_by("week", "schedc").agg(n=pl.len(), co=100 * pl.col("co").mean(), cap=100 * pl.col("cap").mean(),
                                              amt=pl.col("amt").mean(), med=pl.col("amt").median()).sort("week", "schedc")
        wk.write_csv(os.path.join(out, f"rule_weekly_{tag}.csv"))
        for c in ["lender_id", "state", "naics3", "bt9"]:
            s = s.with_columns(pl.Series(c + "_c", codes(s[c])))
        s = s.with_columns(lw=pl.col("lender_id_c") * 100 + pl.col("week"), lt=pl.col("lender_id_c") * 2 + pl.col("schedc").cast(pl.Int64),
                           tp=pl.col("treat") * pl.col("post"), co=pl.col("co") * 100.0, cap=pl.col("cap") * 100.0)
        base_w = 6  # week of 22-28 February
        evs = []
        for w in sorted(s["week"].unique().to_list()):
            if w != base_w:
                s = s.with_columns((pl.col("treat") * (pl.col("week") == w)).cast(pl.Float64).alias(f"ev{w}"))
                evs.append(f"ev{w}")
        d = s.select(["co", "cap", "log_amt", "treat", "post", "tp", "week", "lender_id_c", "state_c", "naics3_c", "bt9_c", "lw", "lt"] + evs).to_pandas()
        out_t = []
        for y in ["co", "cap", "log_amt"]:
            for nm, fe in [("week_state_industry", "bt9_c + week + state_c + naics3_c"), ("lender_week", "lw + bt9_c + state_c + naics3_c"),
                           ("lender_week_and_lender_type", "lw + lt + bt9_c + state_c + naics3_c")]:
                f, t = feols(pf, f"{y} ~ tp | {fe}", d)
                q = t.iloc[0]
                out_t.append({"sample": tag, "y": y, "spec": nm, "b": q["Estimate"], "se": q["Std. Error"], "n": int(f._N)})
                log("rule", out_t[-1])
        # who and why: FinTech and other lenders apart, holding loan size fixed, and a placebo date
        s = s.with_columns(pl.Series("size_c", codes(s["size"])), placebo=pl.col("treat") * (pl.col("date") > dt.date(2021, 2, 7)))
        full = "lw + lt + bt9_c + state_c + naics3_c"
        cc = ["co", "tp", "placebo", "cap", "lw", "lt", "bt9_c", "state_c", "naics3_c", "size_c", "lender_id_c"]
        for nm, q, v, fe in [("fintech_only", s.filter(pl.col("fintech") == 1), "tp", full),
                             ("other_lenders_only", s.filter(pl.col("fintech") == 0), "tp", full),
                             ("holding_size_fixed", s, "tp + cap", full + " + size_c"),
                             ("placebo_8feb_before_rule", s.filter(pl.col("date") <= dt.date(2021, 3, 4)), "placebo", full)]:
            f, t = feols(pf, f"co ~ {v} | {fe}", q.select(cc).to_pandas())
            q0 = t.iloc[0]
            out_t.append({"sample": tag, "y": "co", "spec": nm, "b": q0["Estimate"], "se": q0["Std. Error"], "n": int(f._N)})
            log("rule", out_t[-1])
        for y in ["co", "cap"]:
            f, t = feols(pf, f"{y} ~ {' + '.join(evs)} | lw + lt + bt9_c + state_c + naics3_c", d)
            t.to_csv(os.path.join(out, f"rule_event_{y}_{tag}.csv"), index=False)
            print(t[["Coefficient", "Estimate", "Std. Error"]].round(3).to_string(), flush=True)
        m = s.group_by("schedc", "post").agg(n=pl.len(), co=pl.col("co").mean(), cap=pl.col("cap").mean(), amt=pl.col("amt").mean())
        J["rule"][tag] = {"did": out_t, "means": m.to_dicts()}
        del d, s
        gc.collect()


def step6(df, out, J):
    import pyfixest as pf
    fl = ["addr2", "addr3", "dupfirst", "highpay"]
    r = df.filter(pl.col("active") == 0)
    J["flags"] = {}
    for tag, s in [("all", r), ("fintech", r.filter(pl.col("fintech") == 1)), ("other", r.filter(pl.col("fintech") == 0))]:
        d, names = fe_frame(s, fl)
        f, t = feols(pf, f"co ~ {' + '.join(fl + FE_VARS + names)} | lm + county_c + naics3_c", d)
        for c in ("Estimate", "Std. Error", "2.5%", "97.5%"):
            t[c] *= 100
        t.to_csv(os.path.join(out, f"flags_{tag}.csv"), index=False)
        J["flags"][tag] = {"n": int(f._N), "mean_y": float(s["co"].mean() * 100),
                           "share": {c: float(s[c].mean() * 100) for c in fl + ["cap", "round1000"]}}
        log("flags", tag, J["flags"][tag])
        print(t[["Coefficient", "Estimate", "Std. Error"]].head(8).round(3).to_string(), flush=True)
        del d, f
        gc.collect()


def auc(y, p, w=None):
    from scipy.stats import rankdata
    if w is None:
        r = rankdata(p)
        n1 = y.sum()
        return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def evaluate(y, p, dollars, seed=0, boot=200):
    from sklearn.metrics import average_precision_score
    o = np.argsort(-p, kind="stable")
    k = int(0.1 * len(y))
    top = o[:k]
    rng = np.random.default_rng(seed)
    n_b = min(len(y), 1_000_000)
    res = {"n": len(y), "base": float(y.mean()), "auc": float(auc(y, p)), "pr": float(average_precision_score(y, p)),
           "capture10": float(y[top].sum() / y.sum()), "precision10": float(y[top].mean()),
           "dollar_capture10": float(dollars[top].sum() / dollars.sum())}
    if boot:
        b = []
        for _ in range(boot):
            i = rng.integers(0, len(y), n_b)
            b.append(auc(y[i], p[i]))
        s = np.std(b) * np.sqrt(n_b / len(y))
        res["auc_se"] = float(s)
    return res


def step7(df, out, J, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    import pandas as pd
    r = df.filter(pl.col("active") == 0)
    y = r["co"].to_numpy().astype(int)
    dol = r["co_dollars"].to_numpy()
    num = ["log_amt", "log_jobs", "payshare", "round1000", "cap", "draw2", "rural", "lmi"]
    cat = ["bt9", "state", "age3", "naics2"]
    X = r.select([pl.col(c).cast(pl.Float32) for c in num] + cat).to_pandas()
    X["pay_per_job"] = np.log1p(np.expm1(X["log_amt"]) / np.maximum(np.expm1(X["log_jobs"]), 1)).astype("float32")
    X["month"] = codes(r["ym"]).astype("float32")
    X["fintech"] = r["fintech"].to_numpy().astype("float32")
    for c in cat:
        X[c] = X[c].astype("category")
    lend = r["lender_id"].to_numpy()
    yr = r["year"].to_numpy()
    month = np.array(r["ym"].to_list())
    borrower = num + cat + ["pay_per_job", "month"]

    def withlender(tr):
        vc = pd.Series(lend[tr]).value_counts().index[:250]
        s = pd.Series(np.where(np.isin(lend, vc), lend, "Other"))
        return X.assign(lender=pd.Categorical(s))

    def gb():
        return H(max_iter=300, learning_rate=0.1, categorical_features="from_dtype", early_stopping=True, random_state=seed)

    J["pred"] = {}
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
    # simple rule: training charge-off rate of legal form x $20,833 x year cell
    key = X["bt9"].astype(str) + "|" + X["cap"].astype(int).astype(str) + "|" + pd.Series(yr).astype(str)
    cell = pd.Series(y[tr]).groupby(key.iloc[tr].to_numpy()).mean()
    p = key.iloc[te].map(cell).fillna(y[tr].mean()).to_numpy() + np.random.default_rng(1).uniform(0, 1e-9, len(te))
    J["pred"]["simple_rule"] = evaluate(y[te], p, dol[te])
    log("simple", J["pred"]["simple_rule"])
    sub = np.random.default_rng(2).choice(tr, min(1_500_000, len(tr)), replace=False)
    lg = make_pipeline(ColumnTransformer([("n", StandardScaler(), num + ["pay_per_job", "month"]),
                                          ("c", OneHotEncoder(handle_unknown="ignore"), cat)]), LogisticRegression(max_iter=400))
    lg.fit(X.iloc[sub], y[sub])
    J["pred"]["logit"] = evaluate(y[te], lg.predict_proba(X.iloc[te])[:, 1], dol[te])
    log("logit", J["pred"]["logit"])
    m = gb().fit(X.iloc[tr][borrower], y[tr])
    J["pred"]["gbm_no_lender"] = evaluate(y[te], m.predict_proba(X.iloc[te][borrower])[:, 1], dol[te])
    log("gbm no lender", J["pred"]["gbm_no_lender"])
    XL = withlender(tr)
    m = gb().fit(XL.iloc[tr], y[tr])
    p = m.predict_proba(XL.iloc[te])[:, 1]
    J["pred"]["gbm"] = evaluate(y[te], p, dol[te])
    log("gbm", J["pred"]["gbm"])
    # who would be checked? top 10% by predicted risk
    cut = np.quantile(p, 0.9)
    race = np.array(r["race"].to_list())[te]
    J["screen_by_race"] = {}
    for q in ["Black or African American", "White", "Asian", "Hispanic", "Unanswered", "American Indian or Alaska Native"]:
        i = race == q
        if i.sum() > 1000:
            J["screen_by_race"][q] = {"n": int(i.sum()), "rate": float(y[te][i].mean()), "flagged": float((p[i] >= cut).mean()),
                                      "flagged_among_repaid": float((p[i & (y[te] == 0)] >= cut).mean())}
    log("race", J["screen_by_race"])
    from sklearn.metrics import roc_curve, precision_recall_curve
    f1, t1, _ = roc_curve(y[te], p)
    pr, rc, _ = precision_recall_curve(y[te], p)
    g = np.linspace(0, 1, 401)
    pl.DataFrame({"x": g, "tpr": np.interp(g, f1, t1), "precision": np.interp(g, rc[::-1], pr[::-1])}).write_csv(os.path.join(out, "pred_curves.csv"))
    # unseen lenders
    gkf = GroupKFold(n_splits=5)
    pp = np.zeros(len(y))
    for a, b in gkf.split(X, y, lend):
        mm = gb().fit(X.iloc[a][borrower + ["fintech"]], y[a])
        pp[b] = mm.predict_proba(X.iloc[b][borrower + ["fintech"]])[:, 1]
    J["pred"]["gbm_unseen_lenders"] = evaluate(y, pp, dol)
    log("unseen lenders", J["pred"]["gbm_unseen_lenders"])
    # forward in time
    a = np.where(yr == 2020)[0]
    b = np.where(yr == 2021)[0]
    XL = withlender(a)
    mm = gb().fit(XL.iloc[a], y[a])
    J["pred"]["gbm_2020_to_2021"] = evaluate(y[b], mm.predict_proba(XL.iloc[b])[:, 1], dol[b])
    log("2020->2021", J["pred"]["gbm_2020_to_2021"])
    a = np.where((yr == 2020) | np.isin(month, ["2021-01", "2021-02"]))[0]
    b = np.where(np.isin(month, ["2021-03", "2021-04", "2021-05", "2021-06"]))[0]
    XL = withlender(a)
    mm = gb().fit(XL.iloc[a], y[a])
    J["pred"]["gbm_to_feb2021_then_mar2021"] = evaluate(y[b], mm.predict_proba(XL.iloc[b])[:, 1], dol[b])
    log("to Feb 2021 -> Mar 2021+", J["pred"]["gbm_to_feb2021_then_mar2021"])


def step8(df, out, J, df2=None):
    J["robust"] = {}
    r = df.filter(pl.col("active") == 0)
    fits = []

    def run(tag, d, y=None, **k):
        y = d["co"].cast(pl.Float64).to_numpy() if y is None else y
        _, t, _, f = mainfit(d, y, out, "rob_" + tag, **k)
        J["robust"][tag] = f
        q = {x["term"]: (round(x["coef"], 2), round(x["se"], 2)) for x in t.to_dicts()}
        J["robust"][tag]["key"] = {k2: q.get(k2) for k2 in ["bt9=Self-Employed Individuals", "bt9=Sole Proprietorship",
                                                            "bt9=Independent Contractors", "cap", "round1000", "size=0-5k", "size=over 1m"]}

    a = df["active"].to_numpy()
    c = df["co"].to_numpy().astype(float)
    ft = df["fintech"].to_numpy()
    run("active_all_charged_off", df, np.where(a == 1, 1.0, c))
    run("active_all_repaid", df, np.where(a == 1, 0.0, c))
    run("active_worst_case_against_result", df, np.where(a == 1, np.where(ft == 1, 0.0, 1.0), c))
    run("approved_2020", r.filter(pl.col("year") == 2020))
    run("approved_2021", r.filter(pl.col("year") == 2021), blocks=BLOCKS | {"ym": "2021-01"})
    run("first_draw", r.filter(pl.col("draw2") == 0))
    run("up_to_150k", r.filter(pl.col("amt") <= 150_000))
    run("without_kabbage", r.filter(~pl.col("lender").str.to_lowercase().str.contains("kabbage")))
    run("without_capital_one", r.filter(~pl.col("lender").str.to_lowercase().str.contains("capital one")))
    if df2 is not None:
        r2 = df2.filter(pl.col("active") == 0)
        J["release2"] = {"n": r2.height, "co": int(r2["co"].sum()), "rate": float(100 * r2["co"].mean()), "active": int(df2["active"].sum()),
                         "by_fintech": r2.group_by("fintech").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts(),
                         "by_bt": r2.group_by("bt9").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts(),
                         "cap": r2.group_by("cap").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts(),
                         "by_year": r2.group_by("year").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts()}
        log("release 2", J["release2"])
        run("later_release", r2)
    log("robust", json.dumps(J["robust"], default=str)[:3000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--steps", default="1,2,3,5,6,7,8")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    df = prepare(a.data, os.path.join(a.work, "loans.parquet"))
    jp = os.path.join(a.out, "extended_results.json")
    J = json.load(open(jp)) if os.path.exists(jp) else {}
    import platform
    J["software"] = {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__}
    for m in ("pyfixest", "sklearn", "pandas", "scipy"):
        try:
            J["software"][m] = __import__(m).__version__
        except Exception:
            pass
    for s in a.steps.split(","):
        log("=== step", s)
        if s == "8":
            df2 = prepare(a.data2, os.path.join(a.work, "loans2.parquet")) if a.data2 else None
            step8(df, a.out, J, df2)
        else:
            {"1": step1, "2": step2, "3": step3, "5": step5, "6": step6, "7": step7}[s](df, a.out, J)
        json.dump(J, open(jp, "w"), indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
