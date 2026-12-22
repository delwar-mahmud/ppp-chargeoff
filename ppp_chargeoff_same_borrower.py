"""
PPP charge-off: borrowers with two loans at two lenders.
Run after ppp_chargeoff_mechanisms.py --steps 12 (uses its lender_risk_other_borrowers.csv and extras.parquet).

A borrower is a name + five-digit ZIP code with exactly one first-draw and one second-draw loan, both resolved.
A mover used two lenders with different names (one bank with two location numbers is one lender). Some lenders sent more than
half of their movers to one other lender, through a merger, a successor or an online platform that changed lenders. Those
"dominant destination" moves are in the main sample and are also left out, and studied alone, as checks.

Lender risk is each lender's adjusted charge-off rate measured on OTHER borrowers only.
Usage: python ppp_chargeoff_same_borrower.py --data DIR --out DIR --work DIR [--unpaid]
--unpaid counts loans that are still running as failures too, so that a lender that is slow to claim the guarantee
does not look better for it. Lender risk stays as before; results go to movers_unpaid_results.json.
"""
import argparse, glob, json, os, re
import numpy as np
import polars as pl
from ppp_chargeoff_extended import codes, log


def one(pf, fml, d, cl, names=None):
    if len(d) < 300:
        return {"b": None, "se": None, "n": len(d)}
    try:
        f = pf.feols(fml, data=d, vcov={"CRV1": cl}, lean=True, copy_data=False)
    except ValueError:  # nothing left to estimate, such as one destination for each first lender
        return {"b": None, "se": None, "n": len(d)}
    t = f.tidy()
    first = fml.split("~")[1].split("|")[0].split("+")[0].strip()
    r = {"b": float(t.loc[first, "Estimate"]), "se": float(t.loc[first, "Std. Error"]), "n": int(f._N)}
    for n in names or []:
        r[n] = [float(t.loc[n, "Estimate"]), float(t.loc[n, "Std. Error"])]
    return r


def norm(n):
    x = re.sub(r"[^a-z0-9 ]", " ", (n or "").lower().split("dba")[0])
    drop = {"national", "association", "na", "n", "a", "inc", "llc", "corp", "corporation", "company", "co", "the", "fsb", "ssb", "of", "lp", "ltd", "incorporated"}
    return " ".join(w for w in x.split() if w not in drop)


ap = argparse.ArgumentParser()
for x in ("--data", "--out", "--work"):
    ap.add_argument(x, required=True)
ap.add_argument("--unpaid", action="store_true")
a = ap.parse_args()
import pyfixest as pf

ap_ = os.path.join(a.work, "addresses.parquet")
if not os.path.exists(ap_):
    adr = []
    for f in sorted(glob.glob(os.path.join(a.data, "public_150k_plus_*.csv")) + glob.glob(os.path.join(a.data, "public_up_to_150k_*.csv"))):
        d = pl.read_csv(f, columns=["LoanNumber", "BorrowerAddress"], infer_schema_length=0, encoding="utf8-lossy")
        adr.append(d.select("LoanNumber", ad=pl.col("BorrowerAddress").fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "").hash(7)))
    pl.concat(adr).write_parquet(ap_)
e = pl.read_parquet(os.path.join(a.work, "extras.parquet")).select("LoanNumber", "bkey").join(pl.read_parquet(ap_), on="LoanNumber")
df = pl.read_parquet(os.path.join(a.work, "loans.parquet"), columns=["LoanNumber", "active", "paid", "draw2", "lender_id", "lender", "fintech", "fintech_ext", "co", "ym", "state", "log_amt",
                                                                    "bt9", "schedc", "amt", "date"])
ln = df.select("lender").unique()
df = df.with_columns(lname=pl.col("lender").replace_strict({n: norm(n) for n in ln["lender"].to_list()}, return_dtype=pl.String))
if a.unpaid:
    df = df.with_columns(co=(1 - pl.col("paid")).cast(pl.Int8), active=pl.lit(0, dtype=pl.Int8))
r = df.filter(pl.col("active") == 0).join(e, on="LoanNumber", how="left")
b = r.filter(pl.col("bkey").is_not_null())
k = b.group_by("bkey").agg(f=(pl.col("draw2") == 0).sum(), s=(pl.col("draw2") == 1).sum()).filter((pl.col("f") == 1) & (pl.col("s") == 1)).select("bkey")
raw = r.join(k, on="bkey", how="anti").group_by("lender_id").agg(raw=100 * pl.col("co").mean(), n=pl.len()).filter(pl.col("n") >= 100)
keep = ["bkey", "lender_id", "lender", "lname", "fintech", "fintech_ext", "co", "ym", "state", "log_amt", "bt9", "schedc", "amt", "date", "ad"]
b = b.join(k, on="bkey", how="semi")
m = b.filter(pl.col("draw2") == 0).select(keep).join(b.filter(pl.col("draw2") == 1).select(keep), on="bkey", suffix="2").filter(pl.col("date2") > pl.col("date"))
J = {"borrowers_with_two_loans": m.height, "different_location_number": int((m["lender_id"] != m["lender_id2"]).sum())}
R = pl.read_csv(os.path.join(a.out, "lender_risk_other_borrowers.csv"), schema_overrides={"lender_id": pl.String}).select("lender_id", "risk").join(raw.select("lender_id", "raw"), on="lender_id")
m = m.join(R.rename({"risk": "r1", "raw": "w1"}), on="lender_id").join(R.rename({"lender_id": "lender_id2", "risk": "r2", "raw": "w2"}), on="lender_id2")
J["with_a_lender_risk_measure"] = m.height
J["same_name_new_number"] = int(((m["lender_id"] != m["lender_id2"]) & (m["lname"] == m["lname2"])).sum())
stay = m.filter(pl.col("lname") == pl.col("lname2"))
m = m.filter(pl.col("lname") != pl.col("lname2"))
dest = m.group_by("lname", "lname2").agg(n=pl.len()).with_columns(tot=pl.col("n").sum().over("lname"))
succ = dest.filter((pl.col("tot") >= 50) & (pl.col("n") > 0.5 * pl.col("tot"))).sort("n", descending=True)
J["dominant_destinations"] = {"pairs": succ.height, "borrowers": int(succ["n"].sum()), "largest": succ.head(25).rows()}
m = m.join(succ.select("lname", "lname2", dom=pl.lit(True)), on=["lname", "lname2"], how="left").with_columns(pl.col("dom").fill_null(False))
v = df.group_by("lname").agg(first_2020=((pl.col("draw2") == 0) & (pl.col("date").dt.year() == 2020)).sum(), second=(pl.col("draw2") == 1).sum())
m = m.join(v, on="lname").with_columns(
    d_co=100.0 * (pl.col("co2") - pl.col("co")), d_r=pl.col("r2") - pl.col("r1"), d_w=pl.col("w2") - pl.col("w1"), d_amt=pl.col("log_amt2") - pl.col("log_amt"),
    d_ft=(pl.col("fintech2") - pl.col("fintech")).cast(pl.Float64), d_fx=(pl.col("fintech_ext2") - pl.col("fintech_ext")).cast(pl.Float64),
    co1=100.0 * pl.col("co"), co22=100.0 * pl.col("co2"),
    forced=(pl.col("first_2020") >= 500) & (pl.col("second") <= 0.01 * pl.col("first_2020")), same_ad=pl.col("ad") == pl.col("ad2"))
J |= {"movers": m.height, "stayers": stay.height, "forced": int(m["forced"].sum()), "same_address": int(m["same_ad"].sum()), "schedule_c": int(m["schedc"].sum()),
      "risk_sd_movers": float(pl.concat([m["r1"], m["r2"]]).std()), "abs_move_mean": float(m["d_r"].abs().mean())}
fl = m.filter("forced").group_by("lname").agg(n=pl.len(), first_2020=pl.col("first_2020").first(), second=pl.col("second").first()).sort("n", descending=True)
J["lenders_that_stopped"] = {"n": fl.height, "largest": fl.head(20).rows()}
# stable codes for lender names and the rest
allc = {n: i for i, n in enumerate(pl.concat([m["lname"], m["lname2"]]).unique().sort().to_list())}
m = m.with_columns(l1=pl.col("lname").replace_strict(allc, return_dtype=pl.Int64), l2=pl.col("lname2").replace_strict(allc, return_dtype=pl.Int64), row=pl.int_range(pl.len()))
for c in ["ym", "ym2", "state", "bt9"]:
    m = m.with_columns(pl.Series(c + "_c", codes(m[c])))
FE = "ym_c + ym2_c + state_c + bt9_c"
cols = ["d_co", "d_r", "d_w", "d_amt", "d_ft", "d_fx", "co1", "co22", "r1", "r2", "l1", "l2", "ym_c", "ym2_c", "state_c", "bt9_c"]
P = lambda q: q.select(cols).to_pandas()


def stack(z):
    s = pl.concat([z.select(y="co1", own="r1", other="r2", la="log_amt", ym="ym", state="state", bt9="bt9", l="l1", lo="l2"),
                   z.select(y="co22", own="r2", other="r1", la="log_amt2", ym="ym2", state="state", bt9="bt9", l="l2", lo="l1")])
    for c in ["ym", "state", "bt9"]:
        s = s.with_columns(pl.Series(c, codes(s[c])))
    return s.to_pandas()


def pack(tag, z):
    d, s = P(z), stack(z)
    return {tag: {"same_borrower": one(pf, f"d_co ~ d_r + d_amt | {FE}", d, "l1 + l2"),
                  "across_borrowers": one(pf, "y ~ own + la | ym + state + bt9", s, "l"),
                  "own_and_other": one(pf, "y ~ own + other + la | ym + state + bt9", s, "l + lo", ["other"]),
                  "next_lender_on_first_loan": one(pf, f"co1 ~ r2 | l1 + {FE}", d, "l1 + l2"),
                  "first_lender_on_second_loan": one(pf, f"co22 ~ r1 | l2 + {FE}", d, "l1 + l2")}}


Q = {}
for tag, z in [("all_movers", m), ("schedule_c", m.filter(pl.col("schedc") == 1)), ("other_forms", m.filter(pl.col("schedc") == 0)), ("to_riskier", m.filter(pl.col("d_r") > 0)),
               ("to_safer", m.filter(pl.col("d_r") < 0)), ("same_address", m.filter("same_ad")), ("without_dominant_destinations", m.filter(~pl.col("dom"))), ("dominant_destinations_only", m.filter("dom")),
               ("first_lender_stopped", m.filter("forced"))]:
    Q |= pack(tag, z)
    log(tag, json.dumps(Q[tag]))
d = P(m)
Q["second_loan_given_first_repaid"] = {"b": one(pf, f"co22 ~ r2 | l1 + {FE}", P(m.filter(pl.col("co") == 0)), "l1 + l2")}
log("second loan, first repaid", Q["second_loan_given_first_repaid"])
Q["raw_lender_rates"] = {"same_borrower": one(pf, f"d_co ~ d_w + d_amt | {FE}", d, "l1 + l2")}
Q["no_controls"] = {"same_borrower": one(pf, "d_co ~ d_r", d, "l1 + l2")}
Q["griffin_list_switch"] = {"same_borrower": one(pf, f"d_co ~ d_ft + d_amt | {FE}", d, "l1 + l2")}
Q["wider_list_switch"] = {"same_borrower": one(pf, f"d_co ~ d_fx + d_amt | {FE}", d, "l1 + l2")}
for t in ("raw_lender_rates", "no_controls", "griffin_list_switch", "wider_list_switch"):
    log(t, Q[t])
top = pl.concat([m["lname"], m["lname2"]]).value_counts(sort=True)["lname"].to_list()[:15]
J["leave_out"] = {t: one(pf, f"d_co ~ d_r + d_amt | {FE}", P(m.filter((pl.col("lname") != t) & (pl.col("lname2") != t))), "l1 + l2") for t in top}
J["regressions"] = Q
log(json.dumps({k_: v_ for k_, v_ in J.items() if k_ != "regressions"}, default=str))
json.dump(J, open(os.path.join(a.out, "movers_unpaid_results.json" if a.unpaid else "movers_results.json"), "w"), indent=1, default=str)
if a.unpaid:
    raise SystemExit
# rates of both loans by risk group and by size of move
CUT = 3.0
g = pl.concat([stay.with_columns(kind=pl.lit("stayed")).select("kind", "r1", "r2", "co", "co2", "schedc", "amt"), m.with_columns(kind=pl.lit("moved")).select("kind", "r1", "r2", "co", "co2", "schedc", "amt")])
g = g.with_columns(h1=pl.col("r1") >= CUT, h2=pl.col("r2") >= CUT).group_by("kind", "h1", "h2").agg(
    n=pl.len(), first=100 * pl.col("co").mean(), second=100 * pl.col("co2").mean(), r1=pl.col("r1").mean(), r2=pl.col("r2").mean(), schedc=100 * pl.col("schedc").mean(), median_first=pl.col("amt").median()).sort("kind", "h1", "h2")
g.write_csv(os.path.join(a.out, "two_loans_risk.csv"))
print(g.write_csv(), flush=True)
bins = [-10, -5, -2, -0.5, 0.5, 2, 5, 10]
t = m.with_columns(bin=pl.col("d_r").cut(bins, labels=["under -10", "-10 to -5", "-5 to -2", "-2 to -0.5", "-0.5 to 0.5", "0.5 to 2", "2 to 5", "5 to 10", "over 10"]).cast(pl.String))
t = t.group_by("bin").agg(n=pl.len(), d_r=pl.col("d_r").mean(), first=pl.col("co1").mean(), second=pl.col("co22").mean()).sort("d_r")
t.write_csv(os.path.join(a.out, "two_loans_by_move.csv"))
print(t.write_csv(), flush=True)


def binned(y, x, ctl, d, name, B=20):
    f = pf.feols(f"{y} ~ {ctl}", data=d, vcov="iid")
    g = pf.feols(f"{x} ~ {ctl}", data=d, vcov="iid")
    u = pl.DataFrame({"y": np.asarray(f._u_hat).ravel(), "x": np.asarray(g._u_hat).ravel()}).sort("x").with_row_index()
    u = u.with_columns(b=(pl.col("index") * B // u.height)).group_by("b").agg(x=pl.col("x").mean(), y=pl.col("y").mean(), n=pl.len()).sort("b")
    u.write_csv(os.path.join(a.out, name))
    print(name, u.write_csv(), flush=True)


binned("d_co", "d_r", f"d_amt | {FE}", d, "binned_same_borrower.csv")
binned("y", "own", "la | ym + state + bt9", stack(m), "binned_across_borrowers.csv")
log("done")
