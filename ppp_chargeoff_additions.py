"""
PPP charge-off: the last checks. Run after ppp_chargeoff_revision.py (uses work/loans.parquet and work/two_loans.parquet).
Results go to additions_results.json.

  later    the FinTech gap when the list follows the December 2021 version of Griffin et al., which adds Lendistry and Leader Bank
           (all resolved loans, and the switch by the same borrower)
  errors   standard errors of the two slopes with and without the subtraction for pairs of lenders
  design   the tests of the same-borrower design for each group of movers
  flow     all resolved second-draw loans in one row
  persist  2021 failure on a lender's 2020 rate, among FinTech lenders
"""
import argparse, gc, json, os
import numpy as np
import polars as pl
import ppp_chargeoff_extended as E
import ppp_chargeoff_revision as R
from ppp_chargeoff_extended import BLOCKS, CONT, log

LATER = ["lendistry", "leader bank"]


def later(names):
    return {n: int(bool(E.fintech_flag(n)) or any(k in (n or "").lower() for k in LATER)) for n in names}


def groups(m):
    return [("all movers", m), ("without handed over", m.filter(~pl.col("dom"))), ("same address", m.filter("same_ad")), ("first lender stopped", m.filter("forced"))]


def step_later(a, J):
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet")).filter(pl.col("active") == 0)
    r = r.with_columns(fintech_later=pl.col("lender").replace_strict(later(r["lender"].unique().to_list()), return_dtype=pl.Int8))
    y = r["co"].cast(pl.Float64).to_numpy()
    o = {"lenders": sorted(r.filter(pl.col("fintech_later") == 1)["lender"].unique().to_list()), "by_group": r.group_by("fintech_later").agg(n=pl.len(), co=pl.col("co").sum(), rate=100 * pl.col("co").mean()).sort("fintech_later").to_dicts()}
    log(o["by_group"])
    for tag, x in (("august_list", "fintech"), ("december_list", "fintech_later"), ("wider_list", "fintech_ext")):
        _, _, _, f = E.mainfit(r, y, a.out, "added_" + tag, [x] + CONT[1:], jack=True)
        o[tag] = f
        gc.collect()
    del r
    gc.collect()
    m = R.load(a).filter("move")
    f = later(set(m["lender"].to_list()) | set(m["lender2"].to_list()))
    m = m.with_columns(d_fl=(pl.col("lender2").replace_strict(f, return_dtype=pl.Float64) - pl.col("lender").replace_strict(f, return_dtype=pl.Float64)),
                       d_ft=pl.col("fintech2").cast(pl.Float64) - pl.col("fintech"), d_fx=pl.col("fintech_ext2").cast(pl.Float64) - pl.col("fintech_ext"))
    o["switch"] = {}
    for tag, z in groups(m) + [("schedule c", m.filter(pl.col("schedc") == 1)), ("other forms", m.filter(pl.col("schedc") == 0))]:
        for ls, x in (("august", "d_ft"), ("december", "d_fl"), ("wider", "d_fx")):
            b, V, n, g = R.multi(z, "d_co", [x], "d_amt", R.FE, [x])
            c, Vc, *_ = R.multi(z, "d_co", [x], "d_amt + d_r", R.FE, [x])
            q, *_ = R.multi(z, "d_r", [x], "d_amt", R.FE, [x])
            o["switch"][f"{tag}, {ls}"] = {"switch": [float(b[0]), float(V[0, 0] ** .5)], "risk_held": [float(c[0]), float(Vc[0, 0] ** .5)], "change_in_risk": float(q[0]),
                                           "to": int((z[x] == 1).sum()), "from": int((z[x] == -1).sum()), "n": n, "lenders": g}
            log("switch", tag, ls, o["switch"][f"{tag}, {ls}"])
    J["later"] = o


def step_errors(a, J):
    m = R.load(a).filter("move")
    keep, full = {}, R.dyadic

    def watch(S, l1, l2):
        V, A, B, g = full(S, l1, l2)
        c = g / max(g - 1, 1)
        x = (A.T @ A - B.T @ B) * c
        keep["exact"], keep["larger"] = np.diag(x).tolist(), np.diag(A.T @ A * c).tolist()
        return V, A, B, g

    R.dyadic = watch
    root = lambda v: float(v ** .5) if v > 0 else None
    o = {}
    for tag, z in groups(m) + [("schedule c", m.filter(pl.col("schedc") == 1)), ("other forms", m.filter(pl.col("schedc") == 0)), ("first loan approved in 2020", m.filter(~pl.col("first21"))),
                               ("first loan approved in 2021", m.filter("first21")), ("handed over", m.filter("dom")), ("same platform", m.filter("plat")),
                               ("without same platform or handed over", m.filter(~pl.col("plat") & ~pl.col("dom")))]:
        s = R.slopes(z)
        if "within" not in s:
            continue
        o[tag] = {"within": s["within"][:2], "across": s["across"][:2], "within_se_with_subtraction": root(keep["exact"][0]), "within_se_without": root(keep["larger"][0]),
                  "across_se_with_subtraction": root(keep["exact"][1]), "across_se_without": root(keep["larger"][1]), "larger_version_used": bool(min(keep["exact"]) <= 0)}
        log("errors", tag, o[tag])
    R.dyadic = full
    J["errors"] = o


def step_design(a, J):
    w = R.load(a).with_columns(moved=pl.col("move").cast(pl.Float64))
    w = w.with_columns(d_idx=pl.col("idx2") - pl.col("idx"), d_jobs=pl.col("log_jobs2") - pl.col("log_jobs"), d_pay=100.0 * (pl.col("payshare2") - pl.col("payshare")), d_cap=100.0 * (pl.col("cap2").cast(pl.Float64) - pl.col("cap")),
                       d_round=100.0 * (pl.col("round10002").cast(pl.Float64) - pl.col("round1000")), d_a=pl.col("a2") - pl.col("a1"), d_b=pl.col("b2") - pl.col("b1"))
    m, st = w.filter("move"), w.filter(~pl.col("move"))
    ex = ["d_idx", "d_jobs", "d_pay", "d_cap", "d_round"]
    pair = lambda b, V, i=0: [float(b[i]), float(V[i, i] ** .5)]
    o = {}
    for tag, z in groups(m):
        q = {}
        kept = st.filter("same_ad") if tag == "same address" else st
        both = pl.concat([z, kept])
        for nm, fe in (("first", "l1"), ("second", "l2")):
            b, V, n, g = R.multi(both, "d_co", ["d_r", "moved"], "d_amt", f"{fe} + {R.FE}", ["moved"])
            q[f"slope across {nm} lenders, with borrowers who kept their lender"] = pair(b, V) + [n]
        b, V, n, g = R.multi(z, "co1", ["r2"], "", "l1 + " + R.FE)
        q["next lender on the first loan"] = pair(b, V) + [n]
        for y in ["d_idx", "d_amt", "d_jobs", "d_cap", "d_round"]:
            b, V, n, g = R.multi(z, y, ["d_r"], "", R.FE, [] if y == "d_amt" else [y])
            q[y] = pair(b, V)
        b, V, n, g = R.multi(z, "d_co", ["d_r"], "d_amt + " + " + ".join(ex), R.FE, ex)
        q["slope with trait changes held fixed"] = pair(b, V)
        d, l1, l2 = R.frame(z, ("d_a", "d_b"))
        u = R.resid(d, ["d_co", "d_a", "d_b"], "d_amt", R.FE)
        for x, zz in (("d_a", "d_b"), ("d_b", "d_a")):
            den = (u[zz] * u[x]).sum()
            bi = (u[zz] * u["d_co"]).sum() / den
            V, *_ = R.dyadic(u[zz] * (u["d_co"] - bi * u[x]) / den, l1, l2)
            q["random halves, " + x] = [float(bi), float(V[0, 0] ** .5)]
        # how often do both loans agree, against borrowers who kept their lender?
        f = lambda t, c, c2: float((t[c] == t[c2]).mean())
        s = st.group_by("state", "bt9").agg(p=(pl.col("ad") == pl.col("ad2")).mean(), pi=(pl.col("naics2") == pl.col("naics22")).mean())
        k = z.select("state", "bt9").join(s, on=["state", "bt9"], how="left")
        ad, ind, ad0, ind0 = f(z, "ad", "ad2"), f(z, "naics2", "naics22"), f(st, "ad", "ad2"), f(st, "naics2", "naics22")
        q["agreement"] = {"address": ad, "industry": ind, "address, kept": ad0, "industry, kept": ind0, "address, kept, reweighted": float(k["p"].mean()), "industry, kept, reweighted": float(k["pi"].mean()),
                          "wrong, address": 1 - ad / ad0, "wrong, address, reweighted": 1 - ad / float(k["p"].mean()), "wrong, industry": 1 - ind / ind0}
        o[tag] = q
        log("design", tag, q)
    J["design"] = o


def step_flow(a, J):
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet"), columns=["active", "draw2", "co", "fintech", "schedc"]).filter((pl.col("active") == 0) & (pl.col("draw2") == 1))
    J["flow_all_second"] = r.select(n=pl.len(), rate=100 * pl.col("co").mean(), fintech=100 * pl.col("fintech").mean(), schedc=100 * pl.col("schedc").mean()).to_dicts()[0]
    log(J["flow_all_second"])


def step_persist(a, J):
    import ppp_chargeoff_mechanisms as M
    r = pl.read_parquet(os.path.join(a.work, "loans.parquet")).filter(pl.col("active") == 0)
    L = M.lender_effects(r.filter(pl.col("year") == 2020), 200).rename({"risk": "risk20"})
    s = r.filter(pl.col("year") == 2021).join(L.select("lender_id", "risk20"), on="lender_id")
    J["persist"] = {}
    for tag, q in (("all", s), ("fintech, first list", s.filter(pl.col("fintech") == 1)), ("fintech, wider list", s.filter(pl.col("fintech_ext") == 1)), ("neither list", s.filter(pl.col("fintech_ext") == 0))):
        _, _, _, f = E.mainfit(q, q["co"].cast(pl.Float64).to_numpy(), a.out, "added_persist_" + tag.replace(" ", "_").replace(",", ""), ["risk20"] + CONT[1:], BLOCKS | {"ym": "2021-01"})
        J["persist"][tag] = {"b": f["coef"], "se": f["se"], "n": f["n"], "lenders": f["G"]}
        log("persist", tag, J["persist"][tag])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--steps", default="flow,errors,design,later,persist")
    a = ap.parse_args()
    jp = os.path.join(a.out, "additions_results.json")
    J = json.load(open(jp)) if os.path.exists(jp) else {}
    for s in a.steps.split(","):
        log("=== step", s)
        {"later": step_later, "errors": step_errors, "design": step_design, "flow": step_flow, "persist": step_persist}[s](a, J)
        json.dump(J, open(jp, "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
