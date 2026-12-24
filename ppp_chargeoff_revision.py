"""
PPP charge-off: the checks added in revision.
Run after ppp_chargeoff_extended.py --steps 1 (work/loans.parquet) and with the SBA files at hand.

  build   sample flow from all loans to borrowers with two lenders; lender risk on other borrowers, whole and in random halves;
          where second-draw loans are lost, and how movers compare with everyone else
  slopes  slope across and within borrowers, the ratio with an interval, for every sample, cut-off and exclusion
  assume  tests of the main assumption: both lenders entered apart, first-lender effects with stayers as controls,
          changes in recorded traits, timing, split-half lender risk, wrong matches
  direct  lender effects estimated from movers, and the share of the gap between groups of lenders that they explain
  money   dollar losses, approved amounts, the shape of the relationship, FinTech-list switches, the ten lenders
  rule    the March 2021 rule: raw figures, with and without lender effects, February baseline, jackknife errors
  pred    prediction with borrowers kept on one side of the split; who would be flagged, with and without the lender

Inference. Two borrowers are treated as related if they share a lender in either role (first or second). The variance adds the
products of scores over all related pairs. The jackknife version replaces each lender's score by the change in the estimate when
all borrowers of that lender are left out. Intervals for the ratio are Fieller intervals.

Usage: python ppp_chargeoff_revision.py --data DIR --out DIR --work DIR --steps build,slopes,assume,direct,money,rule,pred
"""
import argparse, datetime as dt, gc, glob, json, os
import numpy as np
import polars as pl
from ppp_chargeoff_extended import (CONTROL, FE_VARS, SCHED_C, codes, evaluate, fe_frame, feols, log)
from ppp_chargeoff_mechanisms import extras, ltype
import re

TEN = ["harvest small business finance", "cross river bank", "benworth capital", "capital plus financial", "prestamos cdfi", "bsd capital",
       "fountainhead sbf", "kabbage", "customers bank", "itria ventures"]
# Lenders that public sources tie to the same online platform: House Select Subcommittee on the Coronavirus Crisis (2022) for Womply,
# Blueacorn and Bluevine; Kabbage's PPP report (2020); Square, Inc. Form 10-K for 2020
PLATFORM = {"Womply": ["harvest small business finance", "benworth capital", "fountainhead sbf", "dreamspring", "bsd capital", "sunshine state economic development", "capital plus financial"],
            "Blueacorn": ["capital plus financial", "prestamos cdfi"], "Bluevine": ["celtic bank", "cross river bank", "bluevine capital"],
            "Kabbage": ["kabbage", "customers bank", "cross river bank"], "Square": ["celtic bank", "square capital"]}
FE = "ym_c + ym2_c + state_c + bt9_c"


def norm(n):
    x = re.sub(r"[^a-z0-9 ]", " ", (n or "").lower().split("dba")[0])
    drop = {"national", "association", "na", "n", "a", "inc", "llc", "corp", "corporation", "company", "co", "the", "fsb", "ssb", "of", "lp", "ltd", "incorporated"}
    return " ".join(w for w in x.split() if w not in drop)


# ------------------------------------------------------------------ estimation helpers
def resid(d, ys, ctl, fe):
    """Residuals of each column of ys after the controls and fixed effects."""
    import pyfixest as pf
    out = {}
    for y in ys:
        f = pf.feols(f"{y} ~ {ctl or '1'}" + (f" | {fe}" if fe else ""), data=d, vcov="iid", fixef_rm="none", copy_data=False)
        u = np.asarray(f._u_hat, float).ravel()
        assert len(u) == len(d), (y, len(u), len(d))
        out[y] = u
    return out


def dyadic(S, l1, l2):
    """Variance of the sum of scores S (n x k) when observations that share a lender in either role are related."""
    S = S.reshape(len(l1), -1)
    G = int(max(l1.max(), l2.max())) + 1
    k = S.shape[1]
    diff = l1 != l2
    A = np.column_stack([np.bincount(l1, S[:, j], G) + np.bincount(l2[diff], S[diff, j], G) for j in range(k)])
    p = np.minimum(l1, l2)[diff].astype(np.int64) * G + np.maximum(l1, l2)[diff]
    _, inv = np.unique(p, return_inverse=True)
    B = np.column_stack([np.bincount(inv, S[diff, j]) for j in range(k)]) if len(inv) else np.zeros((1, k))
    g = len(np.unique(np.concatenate([l1, l2])))
    V = A.T @ A - B.T @ B
    if (np.diag(V) <= 0).any():      # too few lenders for the subtraction: keep the larger, conservative version
        V = A.T @ A
    return V * g / max(g - 1, 1), A, B, g


def fieller(b, a, V, c=1.96):
    """Interval for b/a from the joint variance V of (b, a)."""
    A, B, C = a * a - c * c * V[1, 1], -(a * b - c * c * V[0, 1]), b * b - c * c * V[0, 0]
    D = B * B - A * C
    if A <= 0 or D < 0:
        return [None, None]
    return [float((-B - D ** .5) / A), float((-B + D ** .5) / A)]


CODE = {}


def lcode(m):
    if not CODE:
        for i, n in enumerate(sorted(set(m["lname"].to_list()) | set(m["lname2"].to_list()))):
            CODE[n] = i
    return m["lname"].replace_strict(CODE, return_dtype=pl.Int64).to_numpy(), m["lname2"].replace_strict(CODE, return_dtype=pl.Int64).to_numpy()


def frame(z, extra=()):
    """Pandas frame of one row for each borrower with coded fixed effects."""
    for c in ["ym", "ym2", "state", "bt9"]:
        z = z.with_columns(pl.Series(c + "_c", codes(z[c])))
    l1, l2 = lcode(z)
    z = z.with_columns(l1=pl.Series(l1), l2=pl.Series(l2))
    return z.select(["d_co", "d_r", "d_amt", "co1", "co22", "r1", "r2", "log_amt", "log_amt2", "l1", "l2", "ym_c", "ym2_c", "state_c", "bt9_c"] + list(extra)).to_pandas(), l1, l2


def stack(z, y1="co1", y2="co22"):
    s = pl.concat([z.select(y=y1, own="r1", la="log_amt", ym="ym", state="state", bt9="bt9"), z.select(y=y2, own="r2", la="log_amt2", ym="ym2", state="state", bt9="bt9")])
    for c in ["ym", "state", "bt9"]:
        s = s.with_columns(pl.Series(c, codes(s[c])))
    return s.to_pandas()


def slopes(z, x="d_r", dy="d_co", y1="co1", y2="co22", ctl="d_amt", fe=FE, extra=()):
    """Slope within borrowers and across the same borrowers' loans, with their ratio."""
    if z.height < 300:
        return {"n": z.height}
    d, l1, l2 = frame(z, tuple(c for c in {x, dy, y1, y2, *extra} if c not in ("d_co", "d_r", "co1", "co22")))
    u = resid(d, [dy, x], ctl, fe)
    xw, yw = u[x], u[dy]
    s = stack(z, y1, y2)
    v = resid(s, ["y", "own"], "la", "ym + state + bt9")
    n = len(d)
    xa, ya = v["own"].reshape(2, n), v["y"].reshape(2, n)
    sw, sa = (xw * xw).sum(), (xa * xa).sum()
    if sw < 1e-9 * n or sa < 1e-9 * n:
        return {"n": n}
    bw, ba = (xw * yw).sum() / sw, (xa * ya).sum() / sa
    S = np.column_stack([xw * (yw - bw * xw) / sw, (xa * (ya - ba * xa)).sum(0) / sa])
    V, A, B, g = dyadic(S, l1, l2)
    G = len(CODE)
    dif = l1 != l2
    L = lambda q: np.bincount(l1, q, G) + np.bincount(l2[dif], q[dif], G)
    jw = ((xw * yw).sum() - L(xw * yw)) / np.maximum(sw - L(xw * xw), 1e-12)
    ja = ((xa * ya).sum() - L((xa * ya).sum(0))) / np.maximum(sa - L((xa * xa).sum(0)), 1e-12)
    use = np.unique(np.concatenate([l1, l2]))
    J = np.column_stack([jw[use] - bw, ja[use] - ba])
    ok = np.abs(J).max(1) < 50
    VJ = J[ok].T @ J[ok] - B.T @ B
    if (np.diag(VJ) <= 0).any():
        VJ = J[ok].T @ J[ok]
    VJ = VJ * (g - 1) / g
    names = {i: a for a, i in CODE.items()}
    rj = jw[use] / ja[use]
    worst = np.argsort(-np.abs(rj - bw / ba))[:5]
    o = {"n": n, "lenders": g, "first_lenders": len(np.unique(l1)), "mean_first": float(d[y1].mean()), "mean_second": float(d[y2].mean()),
         "within": [bw, V[0, 0] ** .5, max(VJ[0, 0], 0) ** .5], "across": [ba, V[1, 1] ** .5, max(VJ[1, 1], 0) ** .5], "ratio": bw / ba,
         "ratio_ci": fieller(bw, ba, V), "ratio_ci_jack": fieller(bw, ba, VJ), "ratio_se": float((max(V[0, 0] - 2 * bw / ba * V[0, 1] + (bw / ba) ** 2 * V[1, 1], 0)) ** .5 / abs(ba)),
         "leave_out": [[names[int(use[i])], float(jw[use][i]), float(ja[use][i]), float(rj[i])] for i in worst]}
    return json.loads(json.dumps(o, default=float))


def multi(z, y, xs, ctl, fe, extra=()):
    """Several slopes at once, dyadic variance; returns estimates and the variance matrix."""
    d, l1, l2 = frame(z, tuple(extra))
    u = resid(d, [y] + xs, ctl, fe)
    X = np.column_stack([u[x] for x in xs])
    Q = np.linalg.inv(X.T @ X)
    b = Q @ X.T @ u[y]
    S = (X * (u[y] - X @ b)[:, None]) @ Q
    V, _, _, g = dyadic(S, l1, l2)
    return b, V, len(d), g


def loan_slope(d, y, x, ctl, fe, cl):
    """Slope on loans with one-way clustering by lender and a leave-one-lender-out jackknife."""
    if len(d) < 500 or d[x].nunique() < 2:
        return {"b": None, "n": len(d)}
    u = resid(d, [y, x], ctl, fe)
    xx, xy = u[x] ** 2, u[x] * u[y]
    b = xy.sum() / xx.sum()
    g = np.unique(cl, return_inverse=True)[1]
    s = np.bincount(g, u[x] * (u[y] - b * u[x])) / xx.sum()
    G = len(s)
    j = (xy.sum() - np.bincount(g, xy)) / np.maximum(xx.sum() - np.bincount(g, xx), 1e-12) - b
    return {"b": float(b), "se": float((G / (G - 1) * (s ** 2).sum()) ** .5), "se_jack": float(((G - 1) / G * (j ** 2).sum()) ** .5), "n": len(d), "lenders": G}


# ------------------------------------------------------------------ build
def risk_with_halves(r, minimum=100, seed=11):
    """Same lender effects as in ppp_chargeoff_mechanisms.py, plus each lender's mean in two random halves of its other customers."""
    import pyfixest as pf
    d, names = fe_frame(r)
    f = pf.feols(f"co ~ {' + '.join(FE_VARS + names)} | lender_id_c + ym_c + state_c + naics3_c", data=d, vcov="iid", fixef_rm="none")
    t = f.tidy().reset_index()
    beta = {k: float(v) for k, v in zip(t["Coefficient"], t["Estimate"])}
    u = d["co"].to_numpy(float) - sum(beta.get(c, 0.0) * d[c].to_numpy(float) for c in FE_VARS + names)
    ids = {c: d[c].to_numpy() for c in ("lender_id_c", "ym_c", "state_c", "naics3_c")}
    del d, f
    gc.collect()
    ef = {c: np.zeros(v.max() + 1) for c, v in ids.items()}
    fit = np.zeros(len(u))
    for it in range(300):
        big = 0.0
        for c, v in ids.items():
            n_ = np.maximum(np.bincount(v, minlength=len(ef[c])), 1)
            step = np.bincount(v, u - fit, minlength=len(ef[c])) / n_
            ef[c] += step
            fit += step[v]
            big = max(big, float((np.abs(step) * n_).sum() / len(u)))
        if big < 1e-7:
            break
    log("lender effects", it + 1, "rounds", big)
    li = ids["lender_id_c"]
    adj = u - fit + ef["lender_id_c"][li]
    h = np.random.default_rng(seed).random(len(u)) < 0.5
    G = len(ef["lender_id_c"])
    na, nb = np.bincount(li[h], minlength=G), np.bincount(li[~h], minlength=G)
    ra, rb = np.bincount(li[h], adj[h], G) / np.maximum(na, 1), np.bincount(li[~h], adj[~h], G) / np.maximum(nb, 1)
    m = pl.DataFrame({"lender_id": r["lender_id"], "c": li}).group_by("lender_id", "c").agg(n_eff=pl.len())
    c = m["c"].to_numpy()
    m = m.with_columns(risk=100 * pl.Series(ef["lender_id_c"][c]), risk_a=100 * pl.Series(ra[c]), risk_b=100 * pl.Series(rb[c]), na=pl.Series(na[c]), nb=pl.Series(nb[c]))
    w = (m["risk"] * m["n_eff"]).sum() / m["n_eff"].sum()
    m = m.with_columns(pl.col("risk", "risk_a", "risk_b") - w)
    return m.filter((pl.col("n_eff") >= minimum) & (pl.col("na") > 0) & (pl.col("nb") > 0)).drop("c"), beta


def step_build(a, J):
    ap_ = os.path.join(a.work, "addresses.parquet")
    if not os.path.exists(ap_):
        adr = []
        for f in sorted(glob.glob(os.path.join(a.data, "public_150k_plus_*.csv")) + glob.glob(os.path.join(a.data, "public_up_to_150k_*.csv"))):
            d = pl.read_csv(f, columns=["LoanNumber", "BorrowerAddress"], infer_schema_length=0, encoding="utf8-lossy")
            adr.append(d.select("LoanNumber", ad=pl.col("BorrowerAddress").fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "").hash(7)))
        pl.concat(adr).write_parquet(ap_)
    e = extras(a.data, os.path.join(a.work, "extras.parquet")).select("LoanNumber", "bkey").join(pl.read_parquet(ap_), on="LoanNumber")
    df = pl.read_parquet(os.path.join(a.work, "loans.parquet"))
    names = df["lender"].unique().to_list()
    df = df.with_columns(lname=pl.col("lender").replace_strict({n: norm(n) for n in names}, return_dtype=pl.String))
    df = df.join(e, on="LoanNumber", how="left")
    r = df.filter(pl.col("active") == 0)
    b = r.filter(pl.col("bkey").is_not_null())
    k = b.group_by("bkey").agg(f=(pl.col("draw2") == 0).sum(), s=(pl.col("draw2") == 1).sum())
    two = k.filter((pl.col("f") == 1) & (pl.col("s") == 1)).select("bkey")
    fa = df.filter(pl.col("bkey").is_not_null() & (pl.col("draw2") == 0)).group_by("bkey").agg(first_any=pl.len())
    # lender risk on borrowers outside the two-loan sample
    rest = r.join(two, on="bkey", how="anti")
    R, beta = risk_with_halves(rest)
    raw = rest.group_by("lender_id").agg(raw=100 * pl.col("co").mean())
    R = R.join(raw, on="lender_id")
    R.write_csv(os.path.join(a.out, "lender_risk_halves.csv"))
    J["risk"] = {"lenders": R.height, "correlation_of_halves_weighted": float(np.corrcoef(np.repeat(R["risk_a"].to_numpy(), 1), R["risk_b"].to_numpy())[0, 1]),
                 "correlation_weighted_by_loans": float(np.cov(R["risk_a"].to_numpy(), R["risk_b"].to_numpy(), aweights=R["n_eff"].to_numpy())[0, 1] /
                                                        (np.cov(R["risk_a"].to_numpy(), aweights=R["n_eff"].to_numpy()) * np.cov(R["risk_b"].to_numpy(), aweights=R["n_eff"].to_numpy())) ** .5)}
    log("risk", J["risk"])
    # recorded traits that can change between two loans, combined into one predicted rate (points) with the coefficients above
    q, nm = fe_frame(b.join(two, on="bkey", how="semi"))
    idx = 100 * sum(beta.get(c, 0.0) * q[c].to_numpy(float) for c in FE_VARS + nm if c != "draw2")
    keep = ["bkey", "lender_id", "lender", "lname", "fintech", "fintech_ext", "co", "ym", "state", "log_amt", "log_jobs", "payshare", "cap", "round1000", "bt9", "schedc", "naics2", "lmi", "amt", "cur",
            "co_dollars", "date", "ad", "idx"]
    b = b.join(two, on="bkey", how="semi").with_columns(idx=pl.Series(idx))
    m = b.filter(pl.col("draw2") == 0).select(keep).join(b.filter(pl.col("draw2") == 1).select(keep), on="bkey", suffix="2")
    order_bad = m.filter(pl.col("date2") <= pl.col("date")).select("bkey")
    m = m.filter(pl.col("date2") > pl.col("date"))
    matched = m.height
    K = R.select("lender_id", r1="risk", a1="risk_a", b1="risk_b", w1="raw")
    m = m.join(K, on="lender_id", how="left").join(K.rename({"lender_id": "lender_id2", "r1": "r2", "a1": "a2", "b1": "b2", "w1": "w2"}), on="lender_id2", how="left")
    norisk = m.filter(pl.col("r1").is_null() | pl.col("r2").is_null()).select("bkey")
    m = m.filter(pl.col("r1").is_not_null() & pl.col("r2").is_not_null())
    # why each resolved second-draw loan is in or out
    s = r.filter(pl.col("draw2") == 1).join(k, on="bkey", how="left").join(fa, on="bkey", how="left")
    s = s.join(order_bad.with_columns(ob=pl.lit(True)), on="bkey", how="left").join(norisk.with_columns(nr=pl.lit(True)), on="bkey", how="left")
    s = s.with_columns(why=pl.when(pl.col("bkey").is_null()).then(pl.lit("1 no usable name or ZIP code"))
                       .when(pl.col("first_any").is_null()).then(pl.lit("2 no first-draw loan under that name and ZIP code"))
                       .when(pl.col("f") == 0).then(pl.lit("3 first-draw loan still running"))
                       .when((pl.col("f") > 1) | (pl.col("s") > 1)).then(pl.lit("4 more than one loan of a kind under that name and ZIP code"))
                       .when(pl.col("ob").fill_null(False)).then(pl.lit("5 second loan not dated after the first"))
                       .when(pl.col("nr").fill_null(False)).then(pl.lit("6 a lender with under 100 other customers"))
                       .otherwise(pl.lit("7 in the sample")))
    s = s.join(m.select("bkey", mover=pl.col("lname") != pl.col("lname2")), on="bkey", how="left")
    s = s.with_columns(why=pl.when(pl.col("why") == "7 in the sample").then(pl.when(pl.col("mover")).then(pl.lit("8 in the sample, two lenders")).otherwise(pl.lit("7 in the sample, one lender"))).otherwise(pl.col("why")))
    g = lambda x, by: x.group_by(by).agg(n=pl.len(), rate=100 * pl.col("co").mean(), fintech=100 * pl.col("fintech").mean(), fintech_wide=100 * pl.col("fintech_ext").mean(), schedc=100 * pl.col("schedc").mean(),
                                         median=pl.col("amt").median(), dollars=pl.col("cur").sum(), co_dollars=pl.col("co_dollars").sum(), rate_fintech=100 * pl.col("co").filter(pl.col("fintech") == 1).mean(),
                                         rate_other=100 * pl.col("co").filter(pl.col("fintech") == 0).mean()).sort(by)
    t = g(s, "why")
    t.write_csv(os.path.join(a.out, "sample_flow.csv"))
    print(t.write_csv(), flush=True)
    J["flow"] = {"all": df.height, "resolved": r.height, "resolved_first": int((r["draw2"] == 0).sum()), "resolved_second": s.height, "borrowers_with_two_loans_in_order": matched, "with_risk": m.height}
    log(J["flow"])
    # comparison of groups of loans
    ins = m.select("bkey", grp=pl.when(pl.col("lname") != pl.col("lname2")).then(pl.lit("movers")).otherwise(pl.lit("kept their lender")))
    c = r.join(ins, on="bkey", how="left").with_columns(grp=pl.col("grp").fill_null("all other borrowers"), one=(pl.col("jobs").fill_null(1) <= 1), y21=pl.col("year") == 2021)
    t = c.group_by("grp", "draw2").agg(n=pl.len(), rate=100 * pl.col("co").mean(), fintech=100 * pl.col("fintech").mean(), fintech_wide=100 * pl.col("fintech_ext").mean(), schedc=100 * pl.col("schedc").mean(),
                                       one_person=100 * pl.col("one").mean(), lmi=100 * pl.col("lmi").mean(), y21=100 * pl.col("y21").mean(), median=pl.col("amt").median(), mean=pl.col("amt").mean(),
                                       cap=100 * pl.col("cap").mean(), dollars=pl.col("cur").sum(), co_dollars=pl.col("co_dollars").sum()).sort("grp", "draw2")
    t.write_csv(os.path.join(a.out, "groups_compared.csv"))
    print(t.write_csv(), flush=True)
    # lender risk slope for one-loan borrowers and the rest
    z = c.filter(pl.col("grp") == "all other borrowers").join(R.select("lender_id", "risk"), on="lender_id")
    J["slope_others"] = {}
    for tag, q in [("all", z), ("first_draw", z.filter(pl.col("draw2") == 0)), ("second_draw", z.filter(pl.col("draw2") == 1)), ("schedule_c", z.filter(pl.col("schedc") == 1)), ("other_forms", z.filter(pl.col("schedc") == 0))]:
        J["slope_others"][tag] = loan_slope(one_frame(q), "y", "risk", "la", "ym + state + bt9", q["lname"].rank("dense").to_numpy())
        log("slope, other borrowers", tag, J["slope_others"][tag])
    v = df.group_by("lname").agg(first_2020=((pl.col("draw2") == 0) & (pl.col("year") == 2020)).sum(), second=(pl.col("draw2") == 1).sum())
    m = m.join(v, on="lname")
    m.write_parquet(os.path.join(a.work, "two_loans.parquet"))
    log("two loans", m.shape)


def one_frame(q):
    q = q.select(y=100.0 * pl.col("co"), risk="risk", la="log_amt", ym="ym", state="state", bt9="bt9")
    for c in ["ym", "state", "bt9"]:
        q = q.with_columns(pl.Series(c, codes(q[c])))
    return q.to_pandas()


def load(a):
    m = pl.read_parquet(os.path.join(a.work, "two_loans.parquet"))
    pairs = {(x, y) for g in PLATFORM.values() for x in g for y in g if x != y}
    P = pl.DataFrame({"lname": [x for x, _ in sorted(pairs)], "lname2": [y for _, y in sorted(pairs)]}).with_columns(plat=pl.lit(True))
    m = m.join(P, on=["lname", "lname2"], how="left").with_columns(pl.col("plat").fill_null(False))
    mv = m.filter(pl.col("lname") != pl.col("lname2")).group_by("lname", "lname2").agg(k=pl.len()).with_columns(tot=pl.col("k").sum().over("lname"))
    mv = mv.with_columns(share=pl.col("k") / pl.col("tot")).filter(pl.col("tot") >= 50)
    m = m.join(mv.select("lname", "lname2", "share"), on=["lname", "lname2"], how="left").with_columns(pl.col("share").fill_null(0.0))
    m = m.with_columns(move=pl.col("lname") != pl.col("lname2"), d_co=100.0 * (pl.col("co2").cast(pl.Float64) - pl.col("co")), d_r=pl.col("r2") - pl.col("r1"), d_amt=pl.col("log_amt2") - pl.col("log_amt"),
                       co1=100.0 * pl.col("co"), co22=100.0 * pl.col("co2"), forced=(pl.col("first_2020") >= 500) & (pl.col("second") <= 0.01 * pl.col("first_2020")),
                       same_ad=pl.col("ad") == pl.col("ad2"), gap=(pl.col("date2") - pl.col("date")).dt.total_days(), first21=pl.col("date").dt.year() == 2021, dom=pl.col("share") > 0.5)
    lcode(m)
    return m


# ------------------------------------------------------------------ slopes
def step_slopes(a, J):
    m = load(a).filter("move")
    S = {}

    def do(tag, z):
        S[tag] = slopes(z)
        log(tag, json.dumps({k: v for k, v in S[tag].items() if k != "leave_out"}), S[tag].get("leave_out", [None])[0])

    do("all movers", m)
    do("to a riskier lender", m.filter(pl.col("d_r") > 0))
    do("to a safer lender", m.filter(pl.col("d_r") < 0))
    do("schedule c", m.filter(pl.col("schedc") == 1))
    do("other forms", m.filter(pl.col("schedc") == 0))
    do("same address", m.filter("same_ad"))
    do("same address, form and industry", m.filter(pl.col("same_ad") & (pl.col("bt9") == pl.col("bt92")) & (pl.col("naics2") == pl.col("naics22"))))
    for c in (1 / 3, .5, 2 / 3, .9):
        do(f"handed over, cut {c:.2f}", m.filter(pl.col("share") > c))
        do(f"without handed over, cut {c:.2f}", m.filter(pl.col("share") <= c))
    do("same platform", m.filter("plat"))
    do("without same platform", m.filter(~pl.col("plat")))
    do("without same platform or handed over", m.filter(~pl.col("plat") & ~pl.col("dom")))
    f = m.filter("forced")
    do("first lender stopped", f)
    do("first lender stopped, not handed over", f.filter(~pl.col("dom")))
    do("first lender stopped, handed over", f.filter("dom"))
    top = f.group_by("lname").agg(k=pl.len(), r1=pl.col("r1").mean()).sort("k", descending=True)
    J["stopped"] = {"lenders": top.height, "largest": top.head(12).rows()}
    for n in top["lname"].to_list()[:8]:
        do("first lender stopped, without " + n, f.filter(pl.col("lname") != n))
    for c in (.001, .05, .10):
        do(f"first lender stopped, cut {c}", m.filter((pl.col("first_2020") >= 500) & (pl.col("second") <= c * pl.col("first_2020"))))
    do("first lender stopped, same address", f.filter("same_ad"))
    do("first lender stopped, schedule c", f.filter(pl.col("schedc") == 1))
    do("first lender stopped, other forms", f.filter(pl.col("schedc") == 0))
    do("first loan approved in 2020", m.filter(~pl.col("first21")))
    do("first loan approved in 2021", m.filter("first21"))
    q = m.filter(~pl.col("first21"))["gap"].quantile(.5)
    J["median_gap_days"] = float(q)
    do("2020 first loan, shorter gap", m.filter(~pl.col("first21") & (pl.col("gap") <= q)))
    do("2020 first loan, longer gap", m.filter(~pl.col("first21") & (pl.col("gap") > q)))
    do("moves of up to 7 points", m.filter(pl.col("d_r").abs() <= 7))
    do("moves of over 7 points", m.filter(pl.col("d_r").abs() > 7))
    big = pl.concat([m["lname"], m["lname2"]]).value_counts(sort=True)["lname"].to_list()[:15]
    for n in big:
        do("without " + n, m.filter((pl.col("lname") != n) & (pl.col("lname2") != n)))
    J["slopes"] = S
    J["movers"] = {"n": m.height, "forced": f.height, "forced_and_handed_over": f.filter("dom").height, "handed_over": int(m["dom"].sum()), "same_platform": int(m["plat"].sum()),
                   "same_platform_and_handed_over": m.filter(pl.col("plat") & pl.col("dom")).height, "first_loan_2021": int(m["first21"].sum()), "abs_d_r_mean": float(m["d_r"].abs().mean()),
                   "platform_pairs": m.filter("plat").group_by("lname", "lname2").agg(k=pl.len()).sort("k", descending=True).head(15).rows(),
                   "handed_over_pairs": m.filter("dom").group_by("lname", "lname2").agg(k=pl.len(), share=pl.col("share").first()).sort("k", descending=True).head(20).rows()}
    log(J["movers"])


# ------------------------------------------------------------------ assumptions
def step_assume(a, J):
    w = load(a)
    m = w.filter("move")
    A = {}
    cov = lambda b, V, xs: {x: [float(b[i]), float(V[i, i] ** .5)] for i, x in enumerate(xs)}
    # both lenders entered apart: equal and opposite?
    for tag, z in [("all movers", m), ("without handed over", m.filter(~pl.col("dom"))), ("first lender stopped", m.filter("forced")), ("same address", m.filter("same_ad"))]:
        b, V, n, g = multi(z, "d_co", ["r1", "r2"], "d_amt", FE)
        o = cov(b, V, ["first_lender", "second_lender"])
        o["sum"] = [float(b.sum()), float(V.sum() ** .5)]
        b1, V1, _, _ = multi(z, "co1", ["r1", "r2"], "log_amt", FE)
        b2, V2, _, _ = multi(z, "co22", ["r1", "r2"], "log_amt2", FE)
        o["first_loan"] = cov(b1, V1, ["first_lender", "second_lender"])
        o["second_loan"] = cov(b2, V2, ["first_lender", "second_lender"])
        o |= {"n": n, "lenders": g}
        A["apart, " + tag] = o
        log("apart", tag, o)
    # stayers of the same first lender as controls
    w = w.with_columns(moved=pl.col("move").cast(pl.Float64))
    for tag, z, xs, ctl, fe in [("movers, first-lender effects", m, ["d_r"], "d_amt", "l1 + " + FE), ("movers and stayers, first-lender effects", w, ["d_r", "moved"], "d_amt", "l1 + " + FE),
                                ("movers, second-lender effects", m, ["d_r"], "d_amt", "l2 + " + FE), ("movers and stayers, second-lender effects", w, ["d_r", "moved"], "d_amt", "l2 + " + FE),
                                ("movers and stayers, no lender effects", w, ["d_r", "moved"], "d_amt", FE)]:
        b, V, n, g = multi(z, "d_co", xs, ctl, fe, ["moved"] if "moved" in xs else [])
        A[tag] = cov(b, V, xs) | {"n": n, "lenders": g}
        log(tag, A[tag])
    # do recorded traits change with the move?
    m = m.with_columns(d_idx=pl.col("idx2") - pl.col("idx"), d_jobs=pl.col("log_jobs2") - pl.col("log_jobs"), d_pay=100.0 * (pl.col("payshare2") - pl.col("payshare")), d_cap=100.0 * (pl.col("cap2").cast(pl.Float64) - pl.col("cap")),
                       d_round=100.0 * (pl.col("round10002").cast(pl.Float64) - pl.col("round1000")), form=100.0 * (pl.col("bt9") != pl.col("bt92")), ind=100.0 * (pl.col("naics2") != pl.col("naics22")), absr=pl.col("d_r").abs())
    T = {}
    for y in ["d_idx", "d_amt", "d_jobs", "d_pay", "d_cap", "d_round"]:
        b, V, n, g = multi(m, y, ["d_r"], "", FE, [] if y == "d_amt" else [y])
        T[y] = [float(b[0]), float(V[0, 0] ** .5), float(m[y].mean()), float(m[y].std())]
    for y in ["form", "ind"]:
        b, V, n, g = multi(m, y, ["absr"], "", FE, [y, "absr"])
        T[y] = [float(b[0]), float(V[0, 0] ** .5), float(m[y].mean()), float(m[y].std())]
    A["traits"] = T
    log("traits", T)
    ex = ["d_idx", "d_jobs", "d_pay", "d_cap", "d_round"]
    b, V, n, g = multi(m, "d_co", ["d_r"], "d_amt + " + " + ".join(ex), FE, ex)
    A["slope with trait changes held fixed"] = [float(b[0]), float(V[0, 0] ** .5)]
    same = m.filter((pl.col("bt9") == pl.col("bt92")) & (pl.col("naics2") == pl.col("naics22")))
    A["slope, same form and industry"] = slopes(same)
    log(A["slope with trait changes held fixed"], A["slope, same form and industry"])
    # sorting test
    for tag, z in [("all movers", m), ("without handed over", m.filter(~pl.col("dom"))), ("first lender stopped", m.filter("forced"))]:
        b, V, n, g = multi(z, "co1", ["r2"], "", "l1 + " + FE)
        A["next lender on first loan, " + tag] = [float(b[0]), float(V[0, 0] ** .5), n]
        b, V, n, g = multi(z, "co1", ["r2"], "", FE)
        A["next lender on first loan, first lender not held fixed, " + tag] = [float(b[0]), float(V[0, 0] ** .5), n]
        log("next lender", tag, A["next lender on first loan, " + tag])
    # slopes across borrowers who stayed, and across movers' first and second loans
    st = w.filter(~pl.col("move"))
    A["across"] = {}
    for tag, z in [("stayers", st), ("movers", m), ("stayers, schedule c", st.filter(pl.col("schedc") == 1)), ("stayers, other forms", st.filter(pl.col("schedc") == 0))]:
        for lo, y, rr, la, ym in [("first loan", "co", "r1", "log_amt", "ym"), ("second loan", "co2", "r2", "log_amt2", "ym2")]:
            q = z.select(co=y, risk=rr, log_amt=la, ym=ym, state="state", bt9="bt9", ln="lname" if lo == "first loan" else "lname2")
            A["across"][f"{tag}, {lo}"] = loan_slope(one_frame(q), "y", "risk", "la", "ym + state + bt9", q["ln"].rank("dense").to_numpy())
    log("across", A["across"])
    # split-half: one half of a lender's other customers as an instrument for the other half
    m = m.with_columns(d_a=pl.col("a2") - pl.col("a1"), d_b=pl.col("b2") - pl.col("b1"))
    d, l1, l2 = frame(m, ("d_a", "d_b"))
    u = resid(d, ["d_co", "d_a", "d_b"], "d_amt", FE)
    H = {}
    for x, zz in (("d_a", "d_b"), ("d_b", "d_a")):
        den = (u[zz] * u[x]).sum()
        bi = (u[zz] * u["d_co"]).sum() / den
        V, *_ = dyadic((u[zz] * (u["d_co"] - bi * u[x]) / den), l1, l2)
        H["iv " + x] = [float(bi), float(V[0, 0] ** .5), float((u[x] * u["d_co"]).sum() / (u[x] ** 2).sum())]
    s = pl.concat([m.select(y="co1", xa="a1", xb="b1", la="log_amt", ym="ym", state="state", bt9="bt9"), m.select(y="co22", xa="a2", xb="b2", la="log_amt2", ym="ym2", state="state", bt9="bt9")])
    for c in ["ym", "state", "bt9"]:
        s = s.with_columns(pl.Series(c, codes(s[c])))
    v = resid(s.to_pandas(), ["y", "xa", "xb"], "la", "ym + state + bt9")
    H["across iv"] = [float((v["xb"] * v["y"]).sum() / (v["xb"] * v["xa"]).sum()), float((v["xa"] * v["y"]).sum() / (v["xb"] * v["xa"]).sum())]
    H["reliability_of_change"] = float((u["d_a"] * u["d_b"]).sum() / ((u["d_a"] ** 2).sum() * (u["d_b"] ** 2).sum()) ** .5)
    A["split_half"] = H
    log("split half", H)
    # wrong matches: agreement of movers against agreement of stayers and of random pairs with the same name length is not observable,
    # so chance agreement is taken from pairing movers' second loans with other borrowers' first loans in the same state
    rng = np.random.default_rng(5)
    sh = m.select("state", "bt92", "naics22", "ad2").with_columns(k=pl.Series(rng.random(m.height))).sort("state", "k")
    mm = m.sort("state")
    ch = {"bt9": float((mm["bt9"].to_numpy() == sh["bt92"].to_numpy()).mean()), "naics2": float((mm["naics2"].to_numpy() == sh["naics22"].to_numpy()).mean()), "ad": float((mm["ad"].to_numpy() == sh["ad2"].to_numpy()).mean())}
    W = {}
    nd = m.filter(~pl.col("dom"))
    for c, c2 in (("ad", "ad2"), ("bt9", "bt92"), ("naics2", "naics22")):
        ps, pm, pn = [float((q[c] == q[c2]).mean()) for q in (st, m, nd)]
        W[c] = {"stayers": ps, "movers": pm, "movers_not_handed_over": pn, "chance": ch[c], "wrong_share_movers": (ps - pm) / (ps - ch[c]), "wrong_share_not_handed_over": (ps - pn) / (ps - ch[c])}
    # stayers standardised to the movers' legal form and state
    q = st.group_by("state", "bt9").agg(p=(pl.col("ad") == pl.col("ad2")).mean(), pi=(pl.col("naics2") == pl.col("naics22")).mean(), pf=(pl.col("bt9") == pl.col("bt92")).mean())
    z = m.select("state", "bt9").join(q, on=["state", "bt9"], how="left")
    W["stayers_reweighted_to_movers"] = {"ad": float(z["p"].mean()), "naics2": float(z["pi"].mean()), "bt9": float(z["pf"].mean())}
    W["movers_agree_on_none"] = float(((m["ad"] != m["ad2"]) & (m["bt9"] != m["bt92"]) & (m["naics2"] != m["naics22"])).mean())
    A["wrong_matches"] = W
    log("wrong matches", W)
    J["assume"] = A


# ------------------------------------------------------------------ direct lender effects
def step_direct(a, J):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.linalg import cho_factor, cho_solve
    w = load(a)
    l1, l2 = lcode(w)
    w = w.with_columns(l1=pl.Series(l1), l2=pl.Series(l2))
    G = len(CODE)
    J["direct"] = {}
    for tag, sub in [("all movers", w), ("without handed over", w.filter(~pl.col("dom")))]:
        m = sub.filter("move")
        a1, a2 = m["l1"].to_numpy(), m["l2"].to_numpy()
        nc, lab = connected_components(sp.coo_matrix((np.ones(len(a1)), (a1, a2)), shape=(G, G)), directed=False)
        big = np.bincount(lab[np.concatenate([a1, a2])]).argmax()
        m = m.filter(pl.Series(lab[a1] == big))
        a1, a2 = m["l1"].to_numpy(), m["l2"].to_numpy()
        n = len(a1)
        act = np.unique(np.concatenate([a1, a2]))
        pos = -np.ones(G, int)
        pos[act] = np.arange(len(act))
        rows = np.arange(n)
        blocks = [sp.csr_matrix((np.concatenate([np.ones(n), -np.ones(n)]), (np.concatenate([rows, rows]), np.concatenate([pos[a2], pos[a1]]))), shape=(n, len(act)))[:, 1:]]
        for c in ["ym", "ym2", "state", "bt9"]:
            k = codes(m[c])
            blocks.append(sp.csr_matrix((np.ones(n), (rows, k)), shape=(n, k.max() + 1))[:, 1:])
        blocks += [sp.csr_matrix(np.ones((n, 1))), sp.csr_matrix(m["d_amt"].to_numpy()[:, None])]
        X = sp.hstack(blocks).tocsr()
        N = (X.T @ X).toarray()
        N[np.diag_indices_from(N)] += 1e-7 * max(1.0, float(np.median(np.diag(N))))
        ch = cho_factor(N)
        y = m["d_co"].to_numpy()
        beta = cho_solve(ch, X.T @ y)
        eps = y - X @ beta
        psi = np.zeros(G)
        psi[act[1:]] = beta[:len(act) - 1]
        inn = np.zeros(G, bool)
        inn[act] = True
        # all two-loan loans at these lenders: raw and adjusted rates
        s = pl.concat([sub.select(y="co1", l="l1", r="r1", ln="lname", la="log_amt", ym="ym", state="state", bt9="bt9"), sub.select(y="co22", l="l2", r="r2", ln="lname2", la="log_amt2", ym="ym2", state="state", bt9="bt9")])
        s = s.filter(pl.Series(inn[s["l"].to_numpy()]))
        d = s.select("y", "la", "l", *[pl.Series(c, codes(s[c])) for c in ("ym", "state", "bt9")]).to_pandas()
        u = resid(d, ["y"], "la", "l + ym + state + bt9")["y"]
        # adjusted lender mean = lender effect; get it as mean(y - controls) by the same solve on loans
        import pyfixest as pf
        f = pf.feols("y ~ la | l + ym + state + bt9", data=d, vcov="iid", fixef_rm="none")
        fx = np.asarray(d["y"], float) - u - float(f.coef().iloc[0]) * d["la"].to_numpy()
        ids = {c: np.unique(d[c].to_numpy(), return_inverse=True)[1] for c in ("l", "ym", "state", "bt9")}
        ef = {c: np.zeros(v.max() + 1) for c, v in ids.items()}
        fit = np.zeros(len(fx))
        for it in range(500):
            mx = 0.0
            for c, v in ids.items():
                st = np.bincount(v, fx - fit) / np.bincount(v)
                ef[c] += st
                fit += st[v]
                mx = max(mx, float(np.abs(st).max()))
            if mx < 1e-8:
                break
        li = np.unique(d["l"].to_numpy())
        adj = np.zeros(G)
        adj[li] = ef["l"]
        L = s.group_by("l").agg(n=pl.len(), raw=pl.col("y").mean(), r=pl.col("r").mean(), ln=pl.col("ln").first()).sort("l")
        lx, cnt, raw, rk = L["l"].to_numpy(), L["n"].to_numpy().astype(float), L["raw"].to_numpy(), L["r"].to_numpy()
        ten = np.isin(np.array(L["ln"].to_list()), TEN)
        cs = np.argsort(rk)
        cum = np.cumsum(cnt[cs]) / cnt.sum()
        top, bot = np.zeros(len(lx), bool), np.zeros(len(lx), bool)
        top[cs[cum > .75]] = True
        bot[cs[cum <= .25]] = True
        con = {"ten lenders against all others": (ten, ~ten), "risk of 3 points or more against the rest": (rk >= 3, rk < 3), "riskiest quarter of loans against the safest": (top, bot)}
        out = {"movers": n, "lenders": len(act), "loans": int(cnt.sum())}
        for nm, (hi, lo) in con.items():
            c = np.where(hi, cnt / cnt[hi].sum(), 0) - np.where(lo, cnt / cnt[lo].sum(), 0)
            v = np.zeros(X.shape[1])
            full = np.zeros(G)
            full[lx] = c
            v[:len(act) - 1] = full[act[1:]]
            inf = np.asarray(X @ cho_solve(ch, v)).ravel() * eps
            V, _, _, g = dyadic(inf, a1, a2)
            part = float(c @ psi[lx])
            out[nm] = {"gap_raw": float(c @ raw), "gap_adjusted": float(c @ adj[lx]), "gap_in_risk": float(c @ rk), "lender_part": part, "se": float(max(V[0, 0], 0) ** .5),
                       "share_of_raw": part / float(c @ raw), "share_of_adjusted": part / float(c @ adj[lx]), "loans_high": int(cnt[hi].sum()), "loans_low": int(cnt[lo].sum())}
        W = cnt * (rk - np.average(rk, weights=cnt))
        c = W / (W @ rk)
        v = np.zeros(X.shape[1])
        full = np.zeros(G)
        full[lx] = c
        v[:len(act) - 1] = full[act[1:]]
        V, *_ = dyadic(np.asarray(X @ cho_solve(ch, v)).ravel() * eps, a1, a2)
        out["slope on lender risk"] = {"lender_part": float(c @ psi[lx]), "se": float(max(V[0, 0], 0) ** .5), "gap_raw": float(c @ raw), "gap_adjusted": float(c @ adj[lx]),
                                       "share_of_raw": float(c @ psi[lx]) / float(c @ raw), "share_of_adjusted": float(c @ psi[lx]) / float(c @ adj[lx])}
        J["direct"][tag] = out
        for k_, v_ in out.items():
            log(tag, k_, v_)
        if tag == "all movers":
            L.with_columns(effect=pl.Series(psi[lx]), adjusted=pl.Series(adj[lx])).filter(pl.col("n") >= 1000).sort("n", descending=True).write_csv(os.path.join(a.out, "lender_effects_direct.csv"))
    # the same groups in all resolved loans
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet"), columns=["active", "lender", "co"]).filter(pl.col("active") == 0)
    nm = r["lender"].unique().to_list()
    r = r.with_columns(ten=pl.col("lender").replace_strict({n: norm(n) in TEN for n in nm}, return_dtype=pl.Boolean))
    J["direct"]["ten_in_all_loans"] = r.group_by("ten").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts()
    log(J["direct"]["ten_in_all_loans"])


# ------------------------------------------------------------------ money, shape, FinTech lists, ten lenders
def step_money(a, J):
    w = load(a)
    m = w.filter("move")
    M = {}
    # dollars
    m = m.with_columns(loss1=pl.col("co_dollars").cast(pl.Float64), loss2=pl.col("co_dollars2").cast(pl.Float64), h1=100 * pl.col("co_dollars") / pl.col("cur").clip(1), h2=100 * pl.col("co_dollars2") / pl.col("cur2").clip(1))
    m = m.with_columns(d_loss=pl.col("loss2") - pl.col("loss1"), d_h=pl.col("h2") - pl.col("h1"))
    for tag, z in [("all movers", m), ("without handed over", m.filter(~pl.col("dom")))]:
        M["loss in dollars, " + tag] = slopes(z, dy="d_loss", y1="loss1", y2="loss2")
        M["loss for each $100 lent, " + tag] = slopes(z, dy="d_h", y1="h1", y2="h2")
        log(tag, M["loss in dollars, " + tag], M["loss for each $100 lent, " + tag])
    # weighted by dollars lent on the first loan: the loss rate that matters for the budget
    d, l1, l2 = frame(m.filter((pl.col("cur") > 0) & (pl.col("cur2") > 0)), ("d_h", "cur"))
    wt = d["cur"].to_numpy()
    D = np.column_stack([np.ones(len(d)), d["d_r"], d["d_amt"]])
    b = np.linalg.solve((D * wt[:, None]).T @ D, (D * wt[:, None]).T @ d["d_h"].to_numpy())
    e = d["d_h"].to_numpy() - D @ b
    V, *_ = dyadic((D * (wt * e)[:, None]) @ np.linalg.inv((D * wt[:, None]).T @ D), l1, l2)
    M["loss for each $100, weighted by dollars"] = [float(b[1]), float(V[1, 1] ** .5)]
    # shape: bins of the change in risk, and the lenders at each end
    edges = [-20, -15, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 15, 20]
    labs = [f"b{i:02d}" for i in range(len(edges) + 1)]
    z = m.with_columns(bin=pl.col("d_r").cut(edges, labels=labs).cast(pl.String))
    ref = labs[7]
    used = [l for l in labs if l != ref and (z["bin"] == l).sum() >= 100]
    z = z.filter(pl.col("bin").is_in(used + [ref])).with_columns([(pl.col("bin") == l).cast(pl.Float64).alias(l) for l in used])
    b, V, n, g = multi(z, "d_co", used, "d_amt", FE, used)
    t = z.group_by("bin").agg(n=pl.len(), d_r=pl.col("d_r").mean(), first=pl.col("co1").mean(), second=pl.col("co22").mean()).sort("bin")
    est = {ref: (0.0, 0.0)} | {l: (float(b[i]), float(V[i, i] ** .5)) for i, l in enumerate(used)}
    t = t.with_columns(within=pl.Series([est[x][0] for x in t["bin"]]), se=pl.Series([est[x][1] for x in t["bin"]]))
    t.write_csv(os.path.join(a.out, "shape_within.csv"))
    print(t.write_csv(), flush=True)
    s = stack(m)
    s["bin"] = np.digitize(s["own"], [-2, 0, 2, 4, 6, 8, 10, 12, 15, 18, 21])
    u = resid(s, ["y"], "la", "ym + state + bt9")["y"]
    sh = pl.DataFrame({"bin": s["bin"], "own": s["own"], "y": s["y"], "u": u}).group_by("bin").agg(n=pl.len(), own=pl.col("own").mean(), raw=pl.col("y").mean(), net=pl.col("u").mean()).sort("bin")
    sh.write_csv(os.path.join(a.out, "shape_across.csv"))
    M["ends"] = {"down": m.filter(pl.col("d_r") < -10).group_by("lname", "lname2").agg(k=pl.len(), d_r=pl.col("d_r").mean(), first=pl.col("co1").mean(), second=pl.col("co22").mean()).sort("k", descending=True).head(10).rows(),
                 "up": m.filter(pl.col("d_r") > 10).group_by("lname", "lname2").agg(k=pl.len(), d_r=pl.col("d_r").mean(), first=pl.col("co1").mean(), second=pl.col("co22").mean()).sort("k", descending=True).head(10).rows(),
                 "n_down": m.filter(pl.col("d_r") < -10).height, "n_up": m.filter(pl.col("d_r") > 10).height}
    log("ends", M["ends"])
    m = m.with_columns(pos7=(pl.col("d_r") - 7).clip(0), neg7=(pl.col("d_r") + 7).clip(None, 0), mid=pl.col("d_r").clip(-7, 7))
    b, V, n, g = multi(m, "d_co", ["neg7", "mid", "pos7"], "d_amt", FE, ["neg7", "mid", "pos7"])
    M["piecewise"] = {k: [float(b[i]), float(V[i, i] ** .5)] for i, k in enumerate(["below -7", "-7 to 7", "above 7"])}
    log("piecewise", M["piecewise"])
    # switching to a lender on either FinTech list
    m = m.with_columns(d_ft=(pl.col("fintech2").cast(pl.Float64) - pl.col("fintech")), d_fx=(pl.col("fintech_ext2").cast(pl.Float64) - pl.col("fintech_ext")))
    F = {}
    for tag, z in [("all movers", m), ("without handed over", m.filter(~pl.col("dom"))), ("first lender stopped", m.filter("forced")), ("schedule c", m.filter(pl.col("schedc") == 1)), ("other forms", m.filter(pl.col("schedc") == 0))]:
        for ls, x in (("griffin", "d_ft"), ("wider", "d_fx")):
            b, V, n, g = multi(z, "d_co", [x], "d_amt", FE, [x])
            c, Vc, *_ = multi(z, "d_co", [x], "d_amt + d_r", FE, [x])
            q, Vq, *_ = multi(z, "d_r", [x], "d_amt", FE, [x])
            F[f"{tag}, {ls}"] = {"switch": [float(b[0]), float(V[0, 0] ** .5)], "risk_held": [float(c[0]), float(Vc[0, 0] ** .5)], "change_in_risk": float(q[0]), "to": int((z[x] == 1).sum()), "from": int((z[x] == -1).sum()),
                                 "risk_change_to": float(z.filter(pl.col(x) == 1)["d_r"].mean() or 0), "risk_change_from": float(z.filter(pl.col(x) == -1)["d_r"].mean() or 0), "n": n, "lenders": g}
            log("switch", tag, ls, F[f"{tag}, {ls}"])
    M["fintech_switch"] = F
    M["fintech_cells"] = m.group_by("fintech", "fintech2").agg(n=pl.len(), first=pl.col("co1").mean(), second=pl.col("co22").mean(), d_r=pl.col("d_r").mean()).sort("fintech", "fintech2").to_dicts()
    M["fintech_top"] = {"to": m.filter(pl.col("d_ft") == 1).group_by("lname", "lname2").agg(k=pl.len(), d_r=pl.col("d_r").mean()).sort("k", descending=True).head(8).rows(),
                        "from": m.filter(pl.col("d_ft") == -1).group_by("lname", "lname2").agg(k=pl.len(), d_r=pl.col("d_r").mean()).sort("k", descending=True).head(8).rows()}
    log("fintech", M["fintech_cells"], M["fintech_top"])
    # all loans: approved amounts, banks without two, the ten lenders
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet"), columns=["active", "lender", "co", "co_dollars", "cur", "forg", "amt", "draw2", "schedc", "cap", "jobs", "lmi", "rural", "year", "race", "fintech", "date"]).filter(pl.col("active") == 0)
    nm = r["lender"].unique().to_list()
    r = r.with_columns(ln=pl.col("lender").replace_strict({n: norm(n) for n in nm}, return_dtype=pl.String), ty=pl.col("lender").replace_strict({n: ltype(n) for n in nm}, return_dtype=pl.String))
    c = r.filter(pl.col("co") == 1)
    M["chargedoff"] = {"n": c.height, "approved": float(c["cur"].sum()), "initially_approved": float(c["amt"].sum()), "forgiven_part": float(c["forg"].sum()), "with_some_forgiveness": int((c["forg"] > 0).sum()), "loss": float(c["co_dollars"].sum()),
                       "loss_over_150k": float(c.filter(pl.col("cur") > 150000)["co_dollars"].sum()), "n_over_150k": c.filter(pl.col("cur") > 150000).height, "loss_schedc": float(c.filter(pl.col("schedc") == 1)["co_dollars"].sum()),
                       "median_loss": float(c["co_dollars"].median()), "all_forgiven": float(r["forg"].sum()), "all_dollars": float(r["cur"].sum())}
    agg = [pl.len().alias("n"), pl.col("co").sum().alias("co"), (100 * pl.col("co").mean()).alias("rate"), pl.col("cur").sum().alias("dollars"), pl.col("co_dollars").sum().alias("co_dollars"), (100 * pl.col("schedc").mean()).alias("schedc"),
           pl.col("amt").median().alias("median"), pl.col("amt").mean().alias("mean"), (100 * (pl.col("jobs").fill_null(1) <= 1).mean()).alias("one_person"), (100 * pl.col("cap").mean()).alias("cap"), (100 * pl.col("lmi").mean()).alias("lmi"),
           (100 * pl.col("rural").mean()).alias("rural"), (100 * (pl.col("year") == 2021).mean()).alias("y21"), (100 * (pl.col("draw2") == 0).mean()).alias("first_draw"), (100 * (pl.col("amt") <= 25000).mean()).alias("to25k"),
           pl.col("ln").n_unique().alias("lenders"), (100 * (pl.col("race") == "Black or African American").sum() / pl.col("race").is_in(["Unanswered", ""]).not_().sum()).alias("black_of_known"), (100 * pl.col("race").is_in(["Unanswered", ""]).mean()).alias("race_missing")]
    M["types"] = r.group_by("ty").agg(agg).to_dicts()
    M["banks_without_two"] = r.filter((pl.col("ty") == "bank") & ~pl.col("ln").is_in(["cross river bank", "customers bank"])).select(agg).to_dicts()[0]
    M["two_banks"] = r.filter(pl.col("ln").is_in(["cross river bank", "customers bank"])).group_by("ln").agg(agg).to_dicts()
    r = r.with_columns(ten=pl.col("ln").is_in(TEN))
    M["ten"] = r.group_by("ten").agg(agg).to_dicts()
    M["ten_2021"] = r.filter(pl.col("year") == 2021).group_by("ten").agg(agg).to_dicts()
    log("ten", M["ten"])
    # borrowers who used one of the ten for one loan and another lender for the other: which kind of lender?
    m = m.with_columns(t1=pl.col("lname").is_in(TEN), t2=pl.col("lname2").is_in(TEN))
    ty = {n: ltype(n) for n in set(m["lender"].to_list()) | set(m["lender2"].to_list())}
    m = m.with_columns(y1=pl.col("lender").replace_strict(ty, return_dtype=pl.String), y2=pl.col("lender2").replace_strict(ty, return_dtype=pl.String))
    all2 = w.with_columns(t1=pl.col("lname").is_in(TEN), t2=pl.col("lname2").is_in(TEN))
    M["ten_paths"] = {"two-loan borrowers with first loan at one of the ten": all2.filter("t1").height, "of whom stayed with it": all2.filter(pl.col("t1") & ~pl.col("move")).height,
                      "of whom moved to another of the ten": m.filter(pl.col("t1") & pl.col("t2")).height, "of whom moved outside the ten, by type": m.filter(pl.col("t1") & ~pl.col("t2")).group_by("y2").agg(k=pl.len()).rows(),
                      "with second loan at one of the ten": all2.filter("t2").height, "came from outside the ten, by type of first lender": m.filter(~pl.col("t1") & pl.col("t2")).group_by("y1").agg(k=pl.len()).rows(),
                      "rates, first outside to second inside": m.filter(~pl.col("t1") & pl.col("t2")).select(pl.col("co1").mean(), pl.col("co22").mean()).rows(),
                      "rates, first inside to second outside": m.filter(pl.col("t1") & ~pl.col("t2")).select(pl.col("co1").mean(), pl.col("co22").mean()).rows()}
    log("paths", M["ten_paths"])
    J["money"] = M


# ------------------------------------------------------------------ the March 2021 rule
def step_rule(a, J):
    import pyfixest as pf
    cols = ["active", "date", "bt", "bt9", "jobs", "draw2", "co", "co_dollars", "cur", "amt", "log_amt", "cap", "schedc", "fintech", "lender_id", "state", "naics3", "size"]
    df = pl.read_parquet(os.path.join(a.work, "loans.parquet"), columns=cols)
    w0, w1 = dt.date(2021, 1, 11), dt.date(2021, 5, 31)
    b = df.filter((pl.col("active") == 0) & pl.col("date").is_between(w0, w1))
    del df
    Q = {}
    for tag, dr in (("first", 0), ("second", 1)):
        s = b.filter(pl.col("draw2") == dr).filter((pl.col("bt").is_in(SCHED_C) & (pl.col("jobs").fill_null(1) <= 1)) | (pl.col("bt").is_in(CONTROL) & (pl.col("jobs").fill_null(1) <= 10)))
        s = s.with_columns(week=((pl.col("date") - pl.lit(w0)).dt.total_days() // 7).cast(pl.Int32), treat=pl.col("schedc").cast(pl.Float64), post=(pl.col("date") > dt.date(2021, 3, 4)).cast(pl.Float64),
                           loss=pl.col("co_dollars").cast(pl.Float64), placebo=pl.col("schedc").cast(pl.Float64) * (pl.col("date") > dt.date(2021, 2, 7)))
        for c in ["lender_id", "state", "naics3", "bt9", "size"]:
            s = s.with_columns(pl.Series(c + "_c", codes(s[c])))
        s = s.with_columns(lw=pl.col("lender_id_c") * 100 + pl.col("week"), lt=pl.col("lender_id_c") * 2 + pl.col("schedc").cast(pl.Int64), tp=pl.col("treat") * pl.col("post"), tw=pl.col("treat") * pl.col("week"),
                           co=pl.col("co") * 100.0, cap=pl.col("cap") * 100.0)
        raw = s.group_by("schedc", "post").agg(n=pl.len(), rate=pl.col("co").mean(), dollars=pl.col("cur").sum(), loss=pl.col("co_dollars").sum(), mean=pl.col("amt").mean(), median=pl.col("amt").median(), cap=pl.col("cap").mean(),
                                                fintech=100 * pl.col("fintech").mean(), days=pl.col("date").n_unique()).sort("schedc", "post").to_dicts()
        feb = s.filter(pl.col("week") >= 3).group_by("schedc", "post").agg(n=pl.len(), rate=pl.col("co").mean(), fintech=100 * pl.col("fintech").mean()).sort("schedc", "post").to_dicts()
        Q[tag] = {"raw": raw, "raw_from_february": feb}
        log(tag, raw)
        full, no = "lw + lt + bt9_c + state_c + naics3_c", "bt9_c + week + state_c + naics3_c"
        P = lambda q: q.select("co", "cap", "log_amt", "loss", "tp", "tw", "placebo", "lw", "lt", "week", "bt9_c", "state_c", "naics3_c", "size_c", "lender_id_c", "fintech").to_pandas()
        pre = s.filter(pl.col("date") <= dt.date(2021, 3, 4))
        specs = [("rate", s, "co", "tp", "", full), ("cap", s, "cap", "tp", "", full), ("log amount", s, "log_amt", "tp", "", full), ("dollars lost", s, "loss", "tp", "", full),
                 ("rate, no lender effects", s, "co", "tp", "", no), ("rate, week effects only", s, "co", "tp", "treat", "week"), ("rate, lender effects, no lender-week", s, "co", "tp", "", "lt + week + bt9_c + state_c + naics3_c"),
                 ("rate, fintech", s.filter(pl.col("fintech") == 1), "co", "tp", "", full), ("rate, other lenders", s.filter(pl.col("fintech") == 0), "co", "tp", "", full),
                 ("rate, size held", s, "co", "tp", "cap", full + " + size_c"), ("rate, without 24 Feb-9 Mar", s.filter(~pl.col("date").is_between(dt.date(2021, 2, 24), dt.date(2021, 3, 9))), "co", "tp", "", full),
                 ("rate, 5 Feb-1 Apr", s.filter(pl.col("date").is_between(dt.date(2021, 2, 5), dt.date(2021, 4, 1))), "co", "tp", "", full), ("rate, from 1 Feb", s.filter(pl.col("week") >= 3), "co", "tp", "", full),
                 ("rate, separate trends", s, "co", "tp", "tw", full), ("placebo 8 Feb", pre, "co", "placebo", "", full), ("placebo 8 Feb, no lender effects", pre, "co", "placebo", "", no)]
        for nm, q, y, x, ctl, fe in specs:
            d = P(q) if ctl != "treat" else P(q).assign(treat=q["treat"].to_numpy())
            Q[tag][nm] = loan_slope(d, y, x, ctl, fe, d["lender_id_c"].to_numpy()) | {"mean": float(d[y].mean())}
            log(tag, nm, Q[tag][nm])
            del d
            gc.collect()
        # week by week against the week of 1 February
        base = 3
        evs = []
        for w in sorted(s["week"].unique().to_list()):
            if w != base:
                s = s.with_columns((pl.col("treat") * (pl.col("week") == w)).cast(pl.Float64).alias(f"ev{w}"))
                evs.append(f"ev{w}")
        d = s.select(["co", "lw", "lt", "bt9_c", "state_c", "naics3_c", "week", "lender_id_c"] + evs).to_pandas()
        for nm, fe in (("lender", full), ("no_lender", no)):
            f = pf.feols(f"co ~ {' + '.join(evs)} | {fe}", data=d, vcov={"CRV1": "lender_id_c"}, copy_data=False)
            t = f.tidy().reset_index()
            t.to_csv(os.path.join(a.out, f"rule_event_feb_{nm}_{tag}.csv"), index=False)
            print(tag, nm, t[["Coefficient", "Estimate", "Std. Error"]].round(3).to_string(), flush=True)
            pr = [i for i, c in enumerate(t["Coefficient"]) if int(c[2:]) < 7]
            V = np.asarray(f._vcov)[np.ix_(pr, pr)]
            bb = t["Estimate"].to_numpy()[pr]
            Q[tag]["pre_trend_wald_" + nm] = [float(bb @ np.linalg.solve(V, bb)), len(pr)]
        del d, s
        gc.collect()
    J["rule"] = Q


# ------------------------------------------------------------------ prediction, borrowers kept on one side
def step_pred(a, J, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    import pandas as pd
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet")).filter(pl.col("active") == 0)
    r = r.join(pl.read_parquet(os.path.join(a.work, "extras.parquet")).select("LoanNumber", "bkey"), on="LoanNumber", how="left")
    y = r["co"].to_numpy().astype(int)
    num = ["log_amt", "log_jobs", "payshare", "round1000", "cap", "draw2", "rural", "lmi"]
    cat = ["bt9", "state", "age3", "naics2"]
    X = r.select([pl.col(c).cast(pl.Float32) for c in num] + cat).to_pandas()
    X["pay_per_job"] = np.log1p(np.expm1(X["log_amt"]) / np.maximum(np.expm1(X["log_jobs"]), 1)).astype("float32")
    X["month"] = codes(r["ym"]).astype("float32")
    X["fintech"] = r["fintech"].to_numpy().astype("float32")
    for c in cat:
        X[c] = X[c].astype("category")
    borrower = num + cat + ["pay_per_job", "month"]
    g = r.select(k=pl.when(pl.col("bkey").is_not_null()).then(pl.col("bkey").cast(pl.String)).otherwise(pl.lit("L") + pl.col("LoanNumber")))["k"].rank("dense").to_numpy().astype(np.int64)
    pick = np.random.default_rng(seed).random(g.max() + 1) < 0.3
    te, tr = np.where(pick[g])[0], np.where(~pick[g])[0]
    lend, dol, yr, race = r["lender_id"].to_numpy(), r["co_dollars"].to_numpy(), r["year"].to_numpy(), np.array(r["race"].to_list())
    del r
    gc.collect()
    gb = lambda: H(max_iter=300, learning_rate=0.1, categorical_features="from_dtype", early_stopping=True, random_state=seed)
    J["pred"] = {"train": len(tr), "test": len(te), "settings": str(gb())}
    key = X["bt9"].astype(str) + "|" + X["cap"].astype(int).astype(str) + "|" + pd.Series(yr).astype(str)
    cell = pd.Series(y[tr]).groupby(key.iloc[tr].to_numpy()).mean()
    p = key.iloc[te].map(cell).fillna(y[tr].mean()).to_numpy() + np.random.default_rng(1).uniform(0, 1e-9, len(te))
    J["pred"]["simple_rule"] = evaluate(y[te], p, dol[te])

    def flags(p):
        cut, o = np.quantile(p, .9), {}
        for q in ["Black or African American", "White", "Asian", "Unanswered"]:
            i = race[te] == q
            rep = i & (y[te] == 0)
            o[q] = {"loans": int(i.sum()), "repaid": int(rep.sum()), "flagged": int((p[i] >= cut).sum()), "flagged_repaid": int((p[rep] >= cut).sum())}
        return o

    m = gb().fit(X.iloc[tr][borrower], y[tr])
    p = m.predict_proba(X.iloc[te][borrower])[:, 1]
    J["pred"]["gbm_no_lender"] = evaluate(y[te], p, dol[te]) | {"flags": flags(p), "rounds": int(m.n_iter_)}
    log(J["pred"]["gbm_no_lender"])
    vc = pd.Series(lend[tr]).value_counts().index[:250]
    XL = X.assign(lender=pd.Categorical(np.where(np.isin(lend, vc), lend, "Other")))
    m = gb().fit(XL.iloc[tr], y[tr])
    p = m.predict_proba(XL.iloc[te])[:, 1]
    J["pred"]["gbm"] = evaluate(y[te], p, dol[te]) | {"flags": flags(p), "rounds": int(m.n_iter_)}
    log(J["pred"]["gbm"], J["pred"]["simple_rule"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--steps", default="build,slopes,assume,direct,money,rule,pred")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "revision_results.json")
    J = json.load(open(jp)) if os.path.exists(jp) else {}
    for s in a.steps.split(","):
        log("=== step", s)
        {"build": step_build, "slopes": step_slopes, "assume": step_assume, "direct": step_direct, "money": step_money, "rule": step_rule, "pred": step_pred}[s](a, J)
        json.dump(J, open(jp, "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
