"""
PPP charge-off: why lenders differ.
Run after ppp_chargeoff_extended.py (uses its work/loans.parquet and the SBA files again for lender state and borrower name).

  12. borrowers with two loans: the same borrower at two lenders (first version, which counts two location numbers of
      one bank as two lenders; the paper uses ppp_chargeoff_same_borrower.py, which compares lender names)
  13. checks on the 4 March 2021 comparison (donut, narrow window, separate trend, dollars lost)
  14. lender traits (type, local lending, size, growth) and, within lenders, local borrowers and busy weeks
  15. do lenders that did badly in 2020 do badly on their 2021 loans?

Usage: python ppp_chargeoff_mechanisms.py --data DIR --out DIR --work DIR [--steps 12,13,14,15]
"""
import argparse, datetime as dt, gc, glob, json, os
import numpy as np
import polars as pl
from ppp_chargeoff_extended import (BLOCKS, CONT, CONTROL, SCHED_C, FE_VARS, codes, fe_frame, feols, log, mainfit)


def extras(data, path):
    if os.path.exists(path):
        return pl.read_parquet(path)
    out = []
    for f in sorted(glob.glob(os.path.join(data, "public_150k_plus_*.csv")) + glob.glob(os.path.join(data, "public_up_to_150k_*.csv"))):
        d = pl.read_csv(f, columns=["LoanNumber", "BorrowerName", "BorrowerZip", "BorrowerState", "OriginatingLenderState", "ServicingLenderLocationID"],
                        infer_schema_length=0, encoding="utf8-lossy")
        nm = pl.col("BorrowerName").fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")
        z5 = pl.col("BorrowerZip").fill_null("").str.strip_chars().str.slice(0, 5)
        out.append(d.select("LoanNumber", bkey=pl.when((nm.str.len_chars() >= 4) & (z5.str.len_chars() == 5)).then((nm + "|" + z5).hash(7)),
                            bstate="BorrowerState", lstate="OriginatingLenderState", serv="ServicingLenderLocationID"))
    e = pl.concat(out)
    e.write_parquet(path)
    log("extras", e.shape)
    return e


def lender_effects(r, minimum):
    """Lender effects in a linear model with borrower and loan traits, month, state and industry effects."""
    import pyfixest as pf
    d, names = fe_frame(r)
    f = pf.feols(f"co ~ {' + '.join(FE_VARS + names)} | lender_id_c + ym_c + state_c + naics3_c", data=d, vcov="iid", fixef_rm="none")
    t = f.tidy().reset_index()
    beta = dict(zip(t["Coefficient"], t["Estimate"]))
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
    m = pl.DataFrame({"lender_id": r["lender_id"], "c": ids["lender_id_c"]}).group_by("lender_id", "c").agg(n_eff=pl.len())
    m = m.with_columns(risk=100 * pl.Series(ef["lender_id_c"][m["c"].to_numpy()]))
    m = m.with_columns(risk=pl.col("risk") - (m["risk"] * m["n_eff"]).sum() / m["n_eff"].sum())
    log("lender effects", it + 1, "rounds", big, "lenders", m.height)
    return m.filter(pl.col("n_eff") >= minimum).select("lender_id", "risk", "n_eff")


def one(pf, fml, d, cl):
    f = pf.feols(fml, data=d, vcov={"CRV1": cl}, lean=True, copy_data=False)
    first = fml.split("~")[1].split("|")[0].split("+")[0].strip()
    t = f.tidy().reset_index()
    t = t[t["Coefficient"] == first].iloc[0]
    return {"b": float(t["Estimate"]), "se": float(t["Std. Error"]), "n": int(f._N)}


# ------------------------------------------------------------------ 12
def step12(df, e, out, J):
    import pyfixest as pf
    r = df.filter(pl.col("active") == 0).join(e.select("LoanNumber", "bkey"), on="LoanNumber", how="left")
    a = r.filter(pl.col("bkey").is_not_null())
    k = a.group_by("bkey").agg(f=(pl.col("draw2") == 0).sum(), s=(pl.col("draw2") == 1).sum()).filter((pl.col("f") == 1) & (pl.col("s") == 1))["bkey"]
    keep = ["bkey", "lender_id", "fintech", "co", "ym", "state", "log_amt", "bt9", "schedc", "amt", "date"]
    a = a.join(pl.DataFrame({"bkey": k}), on="bkey", how="semi")
    m = a.filter(pl.col("draw2") == 0).select(keep).join(a.filter(pl.col("draw2") == 1).select(keep), on="bkey", suffix="2")
    m = m.filter(pl.col("date2") > pl.col("date"))
    J["two_loans"] = {"borrowers": m.height, "movers": int((m["lender_id"] != m["lender_id2"]).sum())}
    # lender risk is measured on OTHER borrowers only
    rest = r.join(pl.DataFrame({"bkey": k}), on="bkey", how="anti")
    L = lender_effects(rest, 100)
    L.write_csv(os.path.join(out, "lender_risk_other_borrowers.csv"))
    m = m.join(L.select("lender_id", r1="risk"), on="lender_id").join(L.select(lender_id2="lender_id", r2="risk"), on="lender_id2")
    m = m.with_columns(move=(pl.col("lender_id") != pl.col("lender_id2")), d_co=100.0 * (pl.col("co2") - pl.col("co")), d_r=pl.col("r2") - pl.col("r1"),
                       d_amt=pl.col("log_amt2") - pl.col("log_amt"), co1=100.0 * pl.col("co"), co22=100.0 * pl.col("co2"))
    J["two_loans"] |= {"used": m.height, "movers_used": int(m["move"].sum())}
    grp = lambda g: m.group_by(g).agg(n=pl.len(), first=100 * pl.col("co").mean(), second=100 * pl.col("co2").mean(),
                                      both=100 * (pl.col("co") * pl.col("co2")).cast(pl.Float64).mean(), schedc=100 * pl.col("schedc").mean(),
                                      median_first=pl.col("amt").median()).sort(g)
    t = grp(["move", "fintech", "fintech2"])
    t.write_csv(os.path.join(out, "two_loans_fintech.csv"))
    print(t, flush=True)
    cut = 3.0   # high-risk lender: adjusted rate at least 3 points above the average lender-weighted loan
    m = m.with_columns(h1=(pl.col("r1") >= cut), h2=(pl.col("r2") >= cut))
    t = grp(["move", "h1", "h2"])
    t.write_csv(os.path.join(out, "two_loans_risk.csv"))
    print(t, flush=True)
    for c in ["lender_id", "lender_id2", "ym", "ym2", "state", "bt9"]:
        m = m.with_columns(pl.Series(c + "_c", codes(m[c])))
    d = m.select("d_co", "d_r", "d_amt", "r1", "r2", "co1", "co22", "fintech", "fintech2", "move", "schedc", *[c + "_c" for c in ["lender_id", "lender_id2", "ym", "ym2", "state", "bt9"]]).to_pandas()
    d["d_ft"] = (d["fintech2"].astype(int) - d["fintech"].astype(int)).astype(float)
    mv = d[d["move"]].copy()
    ctl = "| ym_c + ym2_c + state_c + bt9_c"
    cl = "lender_id_c + lender_id2_c"
    q = {"same_borrower_movers": one(pf, f"d_co ~ d_r + d_amt {ctl}", mv, cl),
         "same_borrower_all": one(pf, f"d_co ~ d_r + d_amt {ctl}", d, cl),
         "same_borrower_movers_no_controls": one(pf, "d_co ~ d_r", mv, cl),
         "same_borrower_to_riskier": one(pf, f"d_co ~ d_r + d_amt {ctl}", mv[mv["d_r"] > 0].copy(), cl),
         "same_borrower_to_safer": one(pf, f"d_co ~ d_r + d_amt {ctl}", mv[mv["d_r"] < 0].copy(), cl),
         "same_borrower_fintech_switch": one(pf, f"d_co ~ d_ft + d_amt {ctl}", mv, cl),
         "same_borrower_schedc": one(pf, f"d_co ~ d_r + d_amt {ctl}", mv[mv["schedc"] == 1].copy(), cl),
         "same_borrower_not_schedc": one(pf, f"d_co ~ d_r + d_amt {ctl}", mv[mv["schedc"] == 0].copy(), cl),
         # sorting: does the lender a borrower will use NEXT predict failure of the FIRST loan, given the first lender?
         "sorting_next_lender_on_first_loan": one(pf, "co1 ~ r2 | lender_id_c + ym_c + ym2_c + state_c + bt9_c", mv, cl),
         "second_lender_on_second_loan": one(pf, "co22 ~ r2 | lender_id_c + ym_c + ym2_c + state_c + bt9_c", mv, cl),
         "first_lender_on_second_loan": one(pf, "co22 ~ r1 | lender_id2_c + ym_c + ym2_c + state_c + bt9_c", mv, cl),
         "first_lender_on_first_loan": one(pf, "co1 ~ r1 | lender_id2_c + ym_c + ym2_c + state_c + bt9_c", mv, cl)}
    J["two_loans"]["regressions"] = q
    for a_, b_ in q.items():
        log(a_, b_)
    # all borrowers, cross-section of the same two loans: the slope without holding the borrower fixed
    s = pl.concat([m.filter("move").select(y=pl.col("co1"), risk="r1", l="lender_id_c", ym="ym", state="state", bt9="bt9", la="log_amt"),
                   m.filter("move").select(y=pl.col("co22"), risk="r2", l="lender_id2_c", ym="ym2", state="state", bt9="bt9", la="log_amt2")])
    for c in ["ym", "state", "bt9"]:
        s = s.with_columns(pl.Series(c, codes(s[c])))
    q["pooled_not_holding_borrower"] = one(pf, "y ~ risk + la | ym + state + bt9", s.to_pandas(), "l")
    log("pooled", q["pooled_not_holding_borrower"])


# ------------------------------------------------------------------ 13
def step13(df, e, out, J):
    import pyfixest as pf
    w0, w1 = dt.date(2021, 1, 11), dt.date(2021, 5, 31)
    b = df.filter((pl.col("active") == 0) & pl.col("date").is_between(w0, w1) & (pl.col("draw2") == 0))
    s = b.filter((pl.col("bt").is_in(SCHED_C) & (pl.col("jobs").fill_null(1) <= 1)) | (pl.col("bt").is_in(CONTROL) & (pl.col("jobs").fill_null(1) <= 10)))
    s = s.with_columns(week=((pl.col("date") - pl.lit(w0)).dt.total_days() // 7).cast(pl.Int32), treat=pl.col("schedc").cast(pl.Float64),
                       post=(pl.col("date") > dt.date(2021, 3, 4)).cast(pl.Float64), loss=pl.col("co_dollars") / 1000.0, amtk=pl.col("cur") / 1000.0)
    for c in ["lender_id", "state", "naics3", "bt9"]:
        s = s.with_columns(pl.Series(c + "_c", codes(s[c])))
    s = s.with_columns(lw=pl.col("lender_id_c") * 100 + pl.col("week"), lt=pl.col("lender_id_c") * 2 + pl.col("schedc").cast(pl.Int64), tp=pl.col("treat") * pl.col("post"),
                       tw=pl.col("treat") * pl.col("week"), tpw=pl.col("treat") * pl.col("post") * (pl.col("week") - 8), co=pl.col("co") * 100.0)
    fe = "lw + lt + bt9_c + state_c + naics3_c"
    cols = ["co", "loss", "amtk", "tp", "tw", "tpw", "lw", "lt", "bt9_c", "state_c", "naics3_c", "lender_id_c"]
    P = lambda q: q.select(cols).to_pandas()
    q = {"base": one(pf, f"co ~ tp | {fe}", P(s), "lender_id_c"),
         "donut_24feb_9mar_out": one(pf, f"co ~ tp | {fe}", P(s.filter(~pl.col("date").is_between(dt.date(2021, 2, 24), dt.date(2021, 3, 9)))), "lender_id_c"),
         "four_weeks_each_side": one(pf, f"co ~ tp | {fe}", P(s.filter(pl.col("date").is_between(dt.date(2021, 2, 5), dt.date(2021, 4, 1)))), "lender_id_c"),
         "separate_linear_trend": one(pf, f"co ~ tp + tw | {fe}", P(s), "lender_id_c"),
         "trend_break_level": one(pf, f"co ~ tp + tw + tpw | {fe}", P(s), "lender_id_c"),
         "dollars_lost_per_loan_thousand": one(pf, f"loss ~ tp | {fe}", P(s), "lender_id_c"),
         "dollars_lent_per_loan_thousand": one(pf, f"amtk ~ tp | {fe}", P(s), "lender_id_c")}
    J["rule_checks"] = q
    for a_, b_ in q.items():
        log(a_, b_)
    # volume of one-person Schedule C loans by day, all loans
    v = df.filter((pl.col("draw2") == 0) & pl.col("date").is_between(w0, w1)).with_columns(one=(pl.col("schedc") == 1) & (pl.col("jobs").fill_null(1) <= 1),
          week=((pl.col("date") - pl.lit(w0)).dt.total_days() // 7)).group_by("week").agg(n=pl.len(), one=pl.col("one").sum(), fintech_share_one=(pl.col("one") * pl.col("fintech")).sum() / pl.col("one").sum(),
          fintech_share_rest=((~pl.col("one")) * pl.col("fintech")).sum() / (~pl.col("one")).sum()).sort("week")
    v.write_csv(os.path.join(out, "rule_volume_week.csv"))


# ------------------------------------------------------------------ 14
def ltype(n):
    x = (n or "").lower()
    if any(k in x for k in ["credit union", " fcu", "cu ", "c.u."]) or x.endswith(" cu") or x.endswith(" fcu"):
        return "credit union"
    if any(k in x for k in ["bank", "national association", "trust", "savings", "bancorp", ", n.a", "bankers", "banc", "federal", " fsb", " ssb", "s&l", "building and loan", "building & loan"]):
        return "bank"
    return "non-bank"


def step14(df, e, out, J):
    import pyfixest as pf
    a = df.join(e.select("LoanNumber", "bstate", "lstate", "serv"), on="LoanNumber", how="left")
    a = a.with_columns(local=(pl.col("bstate") == pl.col("lstate")).fill_null(False).cast(pl.Float64), moved_servicer=(pl.col("serv") != pl.col("lender_id")).fill_null(False).cast(pl.Float64),
                       wk=(pl.col("date") - pl.lit(dt.date(2020, 4, 3))).dt.total_days() // 7)
    L = a.group_by("lender_id").agg(lender=pl.col("lender").first(), total=pl.len(), local_share=pl.col("local").mean(), states=pl.col("bstate").n_unique(),
                                    share21=(pl.col("year") == 2021).cast(pl.Float64).mean(), schedc_share=pl.col("schedc").cast(pl.Float64).mean())
    ty = {i: ltype(n) for i, n in zip(L["lender_id"].to_list(), L["lender"].to_list())}
    L = L.with_columns(ltype=pl.col("lender_id").replace_strict(ty, return_dtype=pl.String), log_total=pl.col("total").log())
    L.sort("total", descending=True).write_csv(os.path.join(out, "lender_traits.csv"))
    W = a.group_by("lender_id", "wk").agg(wkn=pl.len()).with_columns(log_wk=pl.col("wkn").log())
    a = a.join(L.select("lender_id", "local_share", "share21", "log_total", "ltype"), on="lender_id").join(W, on=["lender_id", "wk"])
    r = a.filter(pl.col("active") == 0).with_columns(credit_union=(pl.col("ltype") == "credit union").cast(pl.Float64), nonbank=(pl.col("ltype") == "non-bank").cast(pl.Float64),
                                                     distant=1 - pl.col("local"), distant_share=1 - pl.col("local_share"))
    J["traits"] = {"by_type": r.group_by("ltype").agg(n=pl.len(), rate=100 * pl.col("co").mean(), lenders=pl.col("lender_id").n_unique(), local=100 * pl.col("local").mean(),
                                                       dollars=pl.col("cur").sum(), co_dollars=pl.col("co_dollars").sum()).to_dicts(),
                   "by_local": r.group_by("fintech", "local").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts(),
                   "by_type_fintech": r.group_by("ltype", "fintech").agg(n=pl.len(), rate=100 * pl.col("co").mean()).to_dicts()}
    log(json.dumps(J["traits"], default=str))
    print(L.filter(pl.col("ltype") == "non-bank").sort("total", descending=True).head(40).select("lender", "total").rows(), flush=True)
    y = r["co"].cast(pl.Float64).to_numpy()
    base = CONT[1:]
    for tag, extra in [("type", ["nonbank", "credit_union"]), ("fintech_type_local", ["fintech", "nonbank", "credit_union", "distant_share", "log_total", "share21"])]:
        _, t, _, f = mainfit(r, y, out, "traits_" + tag, extra + base)
        J["traits"]["across_" + tag] = {x["term"]: (x["coef"], x["se"]) for x in t.to_dicts() if x["term"] in extra} | {"r2": f["r2"], "n": f["n"]}
        log(J["traits"]["across_" + tag])
    # within lenders
    for tag, s in [("all", r), ("fintech", r.filter(pl.col("fintech") == 1)), ("other", r.filter(pl.col("fintech") == 0))]:
        d, names = fe_frame(s, ["distant", "log_wk", "moved_servicer"])
        rhs = " + ".join(FE_VARS + names)
        d["wk"] = codes(s["wk"])
        d["co"] *= 100
        _, t = feols(pf, f"co ~ distant + log_wk + {rhs} | lender_id_c + wk + state_c + naics3_c", d)
        J["traits"]["within_" + tag] = {q["Coefficient"]: (float(q["Estimate"]), float(q["Std. Error"])) for _, q in t.head(2).iterrows()}
        _, t = feols(pf, f"co ~ moved_servicer + {rhs} | lm + state_c + naics3_c", d)
        J["traits"]["within_" + tag]["moved_servicer"] = (float(t["Estimate"].iloc[0]), float(t["Std. Error"].iloc[0]), float(100 * s["moved_servicer"].mean()))
        log("within", tag, J["traits"]["within_" + tag])
        del d
        gc.collect()


# ------------------------------------------------------------------ 15
def step15(df, e, out, J):
    r = df.filter(pl.col("active") == 0)
    L = lender_effects(r.filter(pl.col("year") == 2020), 200).rename({"risk": "risk20"})
    s = r.filter(pl.col("year") == 2021).join(L.select("lender_id", "risk20"), on="lender_id")
    J["persistence"] = {"share_of_2021_loans_covered": s.height / r.filter(pl.col("year") == 2021).height, "lenders": s["lender_id"].n_unique()}
    for tag, q in [("all", s), ("other_lenders", s.filter(pl.col("fintech") == 0)), ("without_griffin_and_four", s.filter(pl.col("fintech_ext") == 0))]:
        _, _, _, f = mainfit(q, q["co"].cast(pl.Float64).to_numpy(), out, "persist_" + tag, ["risk20"] + CONT[1:], BLOCKS | {"ym": "2021-01"})
        J["persistence"][tag] = {"b_per_point": f["coef"] / 1.0, "se": f["se"], "n": f["n"], "G": f["G"]}
    log(J["persistence"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--steps", default="12,13,14,15")
    a = ap.parse_args()
    e = extras(a.data, os.path.join(a.work, "extras.parquet"))
    df = pl.read_parquet(os.path.join(a.work, "loans.parquet"))
    jp = os.path.join(a.out, "mechanism_results.json")
    J = json.load(open(jp)) if os.path.exists(jp) else {}
    for s in a.steps.split(","):
        log("=== step", s)
        {"12": step12, "13": step13, "14": step14, "15": step15}[s](df, e, a.out, J)
        json.dump(J, open(jp, "w"), indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
