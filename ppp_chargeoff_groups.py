"""
PPP charge-off: how much of the gap between groups of lenders follows the lender?
Run after ppp_chargeoff_revision.py --steps build (uses work/two_loans.parquet). Results go to groups_results.json.

  cells    failure on both loans for borrowers who stayed in, entered or left a group of high-failure lenders
  effects  a separate effect for each lender, estimated from borrowers with two lenders, summed up over groups of lenders by their loans:
             common   one time path for every borrower (month of both loans, state, legal form)
             paths    a separate path for each pair of months within Schedule C and other borrowers
             first    a separate path for each first lender, with borrowers who kept that lender as the comparison
             second   a separate path for each second lender, with the same comparison
  slopes   the main slope with the same finer paths, and among borrowers who used neither FinTech list
"""
import argparse, json, os
import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components
import ppp_chargeoff_revision as R
from ppp_chargeoff_extended import codes, log


def dummies(k, drop=True):
    k = np.unique(k, return_inverse=True)[1]
    m = sp.csr_matrix((np.ones(len(k)), (np.arange(len(k)), k)), shape=(len(k), k.max() + 1))
    return m[:, 1:] if drop else m


def lender_matrix(l, G, sign=1.0):
    return sp.csr_matrix((np.full(len(l), sign), (np.arange(len(l)), l)), shape=(len(l), G))


def solve(X, y):
    N = (X.T @ X).toarray()
    N[np.diag_indices_from(N)] += 1e-6
    ch = cho_factor(N)
    b = cho_solve(ch, X.T @ y)
    return b, y - X @ b, ch


def main():
    ap = argparse.ArgumentParser()
    for x in ("--data", "--out", "--work"):
        ap.add_argument(x)
    a = ap.parse_args()
    w = R.load(a)
    l1, l2 = R.lcode(w)
    w = w.with_columns(l1=pl.Series(l1), l2=pl.Series(l2), cell=pl.col("schedc").cast(pl.String) + pl.col("ym") + pl.col("ym2"))
    G = len(R.CODE)
    J = {}
    # loan-weighted means of lender risk by name
    s = pl.concat([w.select(l="l1", ln="lname", r="r1", y="co1"), w.select(l="l2", ln="lname2", r="r2", y="co22")])
    L = s.group_by("l").agg(n=pl.len(), raw=pl.col("y").mean(), r=pl.col("r").mean(), ln=pl.col("ln").first()).sort("l")
    lx, cnt, raw, rk = L["l"].to_numpy(), L["n"].to_numpy().astype(float), L["raw"].to_numpy(), L["r"].to_numpy()
    ten = np.isin(np.array(L["ln"].to_list()), R.TEN)
    high = rk >= 3
    flag = lambda v: np.bincount(lx, v.astype(float), G)
    T, H = flag(ten), flag(high)
    w = w.with_columns(t1=pl.Series(T[l1]), t2=pl.Series(T[l2]), h1=pl.Series(H[l1]), h2=pl.Series(H[l2]))
    J["cells"] = {}
    for g, a1, a2 in (("ten", "t1", "t2"), ("risk of 3 or more", "h1", "h2")):
        for tag, z in (("all", w), ("without same platform or handed over", w.filter(~pl.col("plat") & ~pl.col("dom")))):
            c = z.group_by("move", a1, a2).agg(n=pl.len(), first=pl.col("co1").mean(), second=pl.col("co22").mean()).sort("move", a1, a2).rows()
            J["cells"][f"{g}, {tag}"] = c
            log(g, tag, c)
    # group switch as a regression
    J["switch"] = {}
    w = w.with_columns(d_t=pl.col("t2") - pl.col("t1"), d_h=pl.col("h2") - pl.col("h1"), moved=pl.col("move").cast(pl.Float64), into=((pl.col("t2") - pl.col("t1")) > 0).cast(pl.Float64), out=((pl.col("t2") - pl.col("t1")) < 0).cast(pl.Float64),
                       hin=((pl.col("h2") - pl.col("h1")) > 0).cast(pl.Float64), hout=((pl.col("h2") - pl.col("h1")) < 0).cast(pl.Float64), cell_c=pl.Series(codes(w["cell"])))
    m = w.filter("move")
    P = "cell_c + state_c + bt9_c"
    for x, i, o in (("d_t", "into", "out"), ("d_h", "hin", "hout")):
        for tag, z, xs, fe in (("movers", m, [x], R.FE), ("movers, finer paths", m, [x], P), ("with stayers, first-lender effects", w, [x, "moved"], "l1 + " + P), ("with stayers, second-lender effects", w, [x, "moved"], "l2 + " + P),
                               ("in and out apart", m, [i, o], P), ("in and out apart, with stayers", w, [i, o, "moved"], P),
                               ("movers, finer paths, without same platform or handed over", m.filter(~pl.col("plat") & ~pl.col("dom")), [x], P)):
            b, V, n, g = R.multi(z, "d_co", xs, "d_amt", fe, [c for c in xs if c != "d_r"] + ["cell_c"])
            J["switch"][f"{x}, {tag}"] = {c: [float(b[k]), float(V[k, k] ** .5)] for k, c in enumerate(xs)} | {"n": n}
            log(x, tag, J["switch"][f"{x}, {tag}"])
    # the ten lenders: leave each out, subgroups, and moves from a lender that stopped
    J["ten"] = {}
    keep = [("all movers", m)] + [("without " + n, m.filter((pl.col("lname") != n) & (pl.col("lname2") != n))) for n in R.TEN]
    keep += [("without kabbage and customers bank", m.filter(~pl.col("lname").is_in(["kabbage", "customers bank"]) & ~pl.col("lname2").is_in(["kabbage", "customers bank"]))),
             ("only kabbage and customers bank of the ten", m.filter(~pl.col("lname").is_in([n for n in R.TEN if n not in ("kabbage", "customers bank")]) & ~pl.col("lname2").is_in([n for n in R.TEN if n not in ("kabbage", "customers bank")]))),
             ("schedule c", m.filter(pl.col("schedc") == 1)), ("other forms", m.filter(pl.col("schedc") == 0)), ("same address", m.filter("same_ad")), ("first lender stopped", m.filter("forced")),
             ("first loan approved in 2020", m.filter(~pl.col("first21"))), ("first loan approved in 2021", m.filter("first21"))]
    for tag, z in keep:
        b, V, n, g = R.multi(z, "d_co", ["d_t"], "d_amt", P, ["d_t", "cell_c"])
        q = pl.concat([z.select(y="co1", t="t1"), z.select(y="co22", t="t2")]).group_by("t").agg(pl.col("y").mean(), n=pl.len()).sort("t")["y"].to_list()
        J["ten"][tag] = {"switch": [float(b[0]), float(V[0, 0] ** .5)], "n": n, "into": int((z["d_t"] > 0).sum()), "out": int((z["d_t"] < 0).sum()), "gap_among_these_loans": q[1] - q[0]}
        log("ten", tag, J["ten"][tag])
    # slopes with finer paths
    J["slopes"] = {}
    lists = (pl.col("fintech_ext") == 0) & (pl.col("fintech_ext2") == 0)
    for tag, z in (("all movers", m), ("without same platform or handed over", m.filter(~pl.col("plat") & ~pl.col("dom"))), ("neither lender on a FinTech list", m.filter(lists)), ("a FinTech list on at least one side", m.filter(~lists)),
                   ("neither lender among the ten", m.filter((pl.col("t1") == 0) & (pl.col("t2") == 0)))):
        r = R.slopes(z)
        b, V, n, g = R.multi(z, "d_co", ["d_r"], "d_amt", P, ["cell_c"])
        J["slopes"][tag] = r | {"within_finer_paths": [float(b[0]), float(V[0, 0] ** .5)]}
        log(tag, r["within"], r["across"], r["ratio"], r["ratio_ci"], J["slopes"][tag]["within_finer_paths"], r["n"])
    # lender effects summed over groups
    cs = np.argsort(rk)
    cum = np.cumsum(cnt[cs]) / cnt.sum()
    top, bot = np.zeros(len(lx), bool), np.zeros(len(lx), bool)
    top[cs[cum > .75]] = True
    bot[cs[cum <= .25]] = True
    W = cnt * (rk - np.average(rk, weights=cnt))
    con = {"ten lenders against all others": np.where(ten, cnt / cnt[ten].sum(), -cnt / cnt[~ten].sum()), "risk of 3 points or more against the rest": np.where(high, cnt / cnt[high].sum(), -cnt / cnt[~high].sum()),
           "riskiest quarter against the safest": np.where(top, cnt / cnt[top].sum(), 0) - np.where(bot, cnt / cnt[bot].sum(), 0), "slope on lender risk": W / (W @ rk)}
    J["effects"] = {}
    out = {}
    for tag, z, mode in (("common", m, "both"), ("paths", m, "both"), ("first", w, "l2"), ("second", w, "l1"), ("paths, without same platform or handed over", m.filter(~pl.col("plat") & ~pl.col("dom")), "both")):
        a1, a2 = z["l1"].to_numpy(), z["l2"].to_numpy()
        nc, lab = connected_components(sp.coo_matrix((np.ones(len(a1)), (a1, a2)), shape=(G, G)), directed=False)
        big = np.bincount(lab[np.concatenate([a1, a2])]).argmax()
        z = z.filter(pl.Series(lab[a1] == big))
        a1, a2 = z["l1"].to_numpy(), z["l2"].to_numpy()
        ctl = [dummies(codes(z[c])) for c in (["ym", "ym2", "state", "bt9"] if tag == "common" else ["cell", "state", "bt9"])]
        ctl += [sp.csr_matrix(z["d_amt"].to_numpy()[:, None]), sp.csr_matrix(np.ones((z.height, 1)))]
        if mode == "both":
            E, sg, extra = (lender_matrix(a2, G) - lender_matrix(a1, G)).tocsr(), 1.0, []
        elif mode == "l2":
            E, sg, extra = lender_matrix(a2, G), 1.0, [lender_matrix(a1, G)]
        else:
            E, sg, extra = lender_matrix(a1, G), -1.0, [lender_matrix(a2, G)]
        X = sp.hstack([E] + extra + ctl).tocsr()
        y = z["d_co"].to_numpy()
        b, eps, ch = solve(X, y)
        psi = sg * b[:G]
        seen = np.zeros(G, bool)
        seen[np.unique(np.concatenate([a1, a2]))] = True
        res = {"n": z.height, "lenders": int(seen.sum()), "share_of_loans_covered": float(cnt[seen[lx]].sum() / cnt.sum())}
        for nm, c in con.items():
            c = np.where(seen[lx], c, 0.0)
            if nm != "slope on lender risk":           # weights still sum to one on each side
                c = np.where(c > 0, c / c[c > 0].sum(), np.where(c < 0, -c / c[c < 0].sum(), 0))
            else:
                c = c - cnt * seen[lx] * c.sum() / cnt[seen[lx]].sum()
                c = c / (c @ rk)
            v = np.zeros(X.shape[1])
            v[lx] = sg * c
            V, *_ = R.dyadic(np.asarray(X @ cho_solve(ch, v)).ravel() * eps, a1, a2)
            p = float(c @ psi[lx])
            res[nm] = {"lender_part": p, "se": float(V[0, 0] ** .5), "gap": float(c @ raw), "share": p / float(c @ raw), "gap_in_risk": float(c @ rk)}
            log(tag, nm, res[nm])
        J["effects"][tag] = res
        out[tag] = psi[lx] - np.average(psi[lx], weights=cnt * seen[lx])
    big = L.select("ln", "n", "raw", "r").with_columns(**{k.replace(" ", "_").replace(",", ""): pl.Series(v) for k, v in out.items()}).sort("n", descending=True).head(40)
    n1, n2 = np.bincount(m["l1"].to_numpy(), minlength=G), np.bincount(m["l2"].to_numpy(), minlength=G)
    k = [R.CODE[x] for x in big["ln"].to_list()]
    big = big.with_columns(left=pl.Series(n1[k]), came=pl.Series(n2[k]))
    big.write_csv(os.path.join(a.out, "lender_effects_groups.csv"))
    print(big.write_csv(float_precision=2), flush=True)
    json.dump(J, open(os.path.join(a.out, "groups_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
