"""
PPP charge-off: lender decompositions and the later data release.
Run after ppp_chargeoff_extended.py (uses its work/loans.parquet and work/loans2.parquet).

  9.  concentration of charge-offs across lenders; raw and adjusted lender rates; within- and between-lender
      parts of (a) the rise from 2020 to 2021 and (b) the rise after the 4 March 2021 rule change
  10. what happened by 30 September 2024 to loans that were charged off or still running in September 2023
  11. logit on all resolved loans with rare states pooled
"""
import argparse, datetime as dt, json, os
import numpy as np
import polars as pl
from ppp_chargeoff_extended import (BLOCKS, CONT, CONTROL, SCHED_C, Design, codes, fe_frame, FE_VARS, log, logit_cluster)


def kitagawa(d, g, keys):
    """Change in the mean of co between g=0 and g=1, split over cells of `keys` (midpoint weights)."""
    c = d.group_by(keys + [g]).agg(n=pl.len(), r=pl.col("co").mean())
    a = c.filter(pl.col(g) == 0).drop(g).rename({"n": "n0", "r": "r0"})
    b = c.filter(pl.col(g) == 1).drop(g).rename({"n": "n1", "r": "r1"})
    j = a.join(b, on=keys, how="full", coalesce=True).with_columns(pl.col("n0").fill_null(0), pl.col("n1").fill_null(0))
    s0, s1 = j["n0"].sum(), j["n1"].sum()
    j = j.with_columns(s0=pl.col("n0") / s0, s1=pl.col("n1") / s1)
    both = j.filter((pl.col("n0") > 0) & (pl.col("n1") > 0))
    only = j.filter((pl.col("n0") == 0) | (pl.col("n1") == 0))
    m0, m1 = (j["s0"] * j["r0"].fill_null(0)).sum(), (j["s1"] * j["r1"].fill_null(0)).sum()
    within = ((both["s0"] + both["s1"]) / 2 * (both["r1"] - both["r0"])).sum()
    return {"rate0": 100 * m0, "rate1": 100 * m1, "change": 100 * (m1 - m0), "within": 100 * within,
            "between": 100 * (m1 - m0 - within), "share_loans_in_cells_seen_once": float(only["s1"].sum()), "cells": j.height}


def step9(df, out, J):
    r = df.filter(pl.col("active") == 0)
    L = r.group_by("lender_id").agg(lender=pl.col("lender").first(), fintech=pl.col("fintech").first(), fintech_ext=pl.col("fintech_ext").first(),
                                    n=pl.len(), co=pl.col("co").sum(), co_dollars=pl.col("co_dollars").sum(), dollars=pl.col("cur").sum(),
                                    schedc=pl.col("schedc").mean(), y21=(pl.col("year") == 2021).mean()).with_columns(rate=100 * pl.col("co") / pl.col("n"))
    # adjusted rates: residual mean by lender after within-lender coefficients
    import pyfixest as pf
    d, names = fe_frame(r)
    f = pf.feols(f"co ~ {' + '.join(FE_VARS + names)} | lender_id_c + ym_c + state_c + naics3_c", data=d, vcov="iid", fixef_rm="none")
    t = f.tidy().reset_index()
    beta = dict(zip(t["Coefficient"], t["Estimate"]))
    u = d["co"].to_numpy(float) - sum(beta.get(c, 0.0) * d[c].to_numpy(float) for c in FE_VARS + names)
    # recover the lender effects by Gauss-Seidel over the four sets of fixed effects
    ids = {c: d[c].to_numpy() for c in ("lender_id_c", "ym_c", "state_c", "naics3_c")}
    ef = {c: np.zeros(v.max() + 1) for c, v in ids.items()}
    fit = np.zeros(len(u))
    for it in range(200):
        big_step = 0.0
        for c, v in ids.items():
            n_ = np.maximum(np.bincount(v, minlength=len(ef[c])), 1)
            step = np.bincount(v, u - fit, minlength=len(ef[c])) / n_
            ef[c] += step
            fit += step[v]
            big_step = max(big_step, float((np.abs(step) * n_).sum() / len(u)))
        if big_step < 1e-7:
            break
    log("lender effects", it + 1, "rounds, last step", big_step)
    m = pl.DataFrame({"lender_id": r["lender_id"], "c": ids["lender_id_c"]}).unique()
    m = m.with_columns(eff=pl.Series(ef["lender_id_c"][m["c"].to_numpy()]))
    L = L.join(m.select("lender_id", "eff"), on="lender_id")
    w = (L["eff"] * L["n"]).sum() / L["n"].sum()
    L = L.with_columns(adj=100 * (pl.col("eff") - w) + 100 * r["co"].mean()).drop("eff")
    L.sort("n", descending=True).write_csv(os.path.join(out, "lender_rates.csv"))
    big = L.filter(pl.col("n") >= 1000)
    q = lambda s, p: float(s.quantile(p)) if len(s) else None
    J["lenders"] = {"n_ge_1000": big.height}
    for t, b in [("all", big), ("fintech", big.filter(pl.col("fintech") == 1)), ("other", big.filter(pl.col("fintech") == 0))]:
        J["lenders"][t] = {"k": b.height, "raw_p10_p50_p90": [q(b["rate"], p) for p in (.1, .5, .9)], "adj_p10_p50_p90": [q(b["adj"], p) for p in (.1, .5, .9)],
                           "raw_min_max": [b["rate"].min(), b["rate"].max()]}
    top = L.sort("co", descending=True)
    for k_ in (5, 10, 20):
        h = top.head(k_)
        J["lenders"][f"top{k_}_by_chargeoffs"] = {"loans": float(h["n"].sum() / L["n"].sum()), "chargeoffs": float(h["co"].sum() / L["co"].sum()),
                                                  "co_dollars": float(h["co_dollars"].sum() / L["co_dollars"].sum()), "names": h["lender"].to_list() if k_ == 10 else None}
    log("lenders", J["lenders"])
    a = r.with_columns(g=(pl.col("year") == 2021).cast(pl.Int8))
    b = r.filter((pl.col("draw2") == 0) & pl.col("bt").is_in(SCHED_C) & (pl.col("jobs").fill_null(1) <= 1) &
                 pl.col("date").is_between(dt.date(2021, 1, 11), dt.date(2021, 5, 31))).with_columns(g=(pl.col("date") > dt.date(2021, 3, 4)).cast(pl.Int8))
    J["kitagawa"] = {"2020_to_2021_lender": kitagawa(a, "g", ["lender_id"]), "2020_to_2021_legal_form": kitagawa(a, "g", ["bt9"]),
                     "2020_to_2021_lender_and_legal_form": kitagawa(a, "g", ["lender_id", "bt9"]),
                     "rule_schedc_lender": kitagawa(b, "g", ["lender_id"])}
    log("kitagawa", J["kitagawa"])
    # Schedule C against corporations: how much of the raw gap is which lender they used
    s = r.filter(pl.col("bt").is_in(SCHED_C + ["Corporation", "Subchapter S Corporation"])).with_columns(g=pl.col("schedc"))
    J["kitagawa"]["schedc_vs_corporations_lender"] = kitagawa(s, "g", ["lender_id"])
    J["kitagawa"]["schedc_vs_corporations_lender_month"] = kitagawa(s, "g", ["lender_id", "ym"])
    log("schedc vs corp", J["kitagawa"]["schedc_vs_corporations_lender"], J["kitagawa"]["schedc_vs_corporations_lender_month"])


def step10(df, df2, out, J):
    a = df.select("LoanNumber", "status", "fintech", "schedc", "cap", "year", "co_dollars")
    b = df2.select("LoanNumber", s24="status")
    j = a.join(b, on="LoanNumber", how="left").with_columns(pl.col("s24").fill_null("Not in 2024 file"))
    t = j.group_by("status", "s24").agg(n=pl.len(), dollars=pl.col("co_dollars").sum()).sort("status", "s24")
    t.write_csv(os.path.join(out, "transitions_2023_2024.csv"))
    J["transitions"] = {"table": t.to_dicts(), "unmatched_2024": df2.height - j.filter(pl.col("s24") != "Not in 2024 file").height}
    c = j.filter(pl.col("status") == "Charged Off")
    for g in ("fintech", "schedc", "cap", "year"):
        J["transitions"]["chargeoff_reversed_by_" + g] = c.group_by(g).agg(n=pl.len(), reversed=100 * (pl.col("s24") == "Paid in Full").mean()).to_dicts()
    log("transitions", json.dumps(J["transitions"], default=str))


def step11(df, out, J):
    r = df.filter(pl.col("active") == 0)
    small = r.group_by("state").agg(c=pl.col("co").sum(), n=pl.len()).filter((pl.col("c") < 20) | (pl.col("n") < 1000))["state"].to_list()
    sn = r.group_by("naics2").agg(c=pl.col("co").sum()).filter(pl.col("c") < 20)["naics2"].to_list()
    sm = r.group_by("ym").agg(c=pl.col("co").sum()).filter(pl.col("c") < 20)["ym"].to_list()
    r = r.with_columns(state=pl.when(pl.col("state").is_in(small)).then(pl.lit("Pooled")).otherwise(pl.col("state")),
                       naics2=pl.when(pl.col("naics2").is_in(sn)).then(pl.lit("NA")).otherwise(pl.col("naics2")))
    if sm:
        r = r.filter(~pl.col("ym").is_in(sm))
    y = r["co"].cast(pl.Float64).to_numpy()
    cl = codes(r["lender_id"])
    for tag, cont in [("griffin", CONT), ("extended", ["fintech_ext"] + CONT[1:])]:
        lg = logit_cluster(Design(r, cont, BLOCKS), y, cl, iters=25)
        b, s = lg["beta"], lg["se"]
        pl.DataFrame({"term": lg["names"], "or": np.exp(b), "lo": np.exp(b - 1.96 * s), "hi": np.exp(b + 1.96 * s)}).write_csv(os.path.join(out, f"logit_full_{tag}.csv"))
        J["logit_" + tag] = {"n": lg["n"], "pr2": lg["pr2"], "iters": lg["iters"], "last_step": lg["last_step"], "or": float(np.exp(b[1])),
                             "ci": [float(np.exp(b[1] - 1.96 * s[1])), float(np.exp(b[1] + 1.96 * s[1]))], "pooled_states": small, "dropped_months": sm}
        log("logit", tag, J["logit_" + tag])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--steps", default="9,10,11")
    a = ap.parse_args()
    df = pl.read_parquet(os.path.join(a.work, "loans.parquet"))
    jp = os.path.join(a.out, "lender_results.json")
    J = json.load(open(jp)) if os.path.exists(jp) else {}
    for s in a.steps.split(","):
        log("=== step", s)
        if s == "9":
            step9(df, a.out, J)
        elif s == "10":
            step10(df, pl.read_parquet(os.path.join(a.work, "loans2.parquet")), a.out, J)
        else:
            step11(df, a.out, J)
        json.dump(J, open(jp, "w"), indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
