"""
Made-up borrowers who sort between lenders, to check that the checks in ppp_chargeoff_revision.py find what was planted. No real loans.
Each lender adds its own risk (planted); each borrower carries a fixed risk and tends to pick lenders whose customers are like them.
Lender 5 to 9 stop before 2021; most movers from lender 5 go to lender 6's namesake successor; 5% of pairs are wrong matches of two people.
Writes test_data_sorting/ and test_data_sorting/planted.csv (the true lender effects, in points).

Usage: python make_test_data_sorting.py, then point --data at test_data_sorting
"""
import datetime as dt, os
import numpy as np, pandas as pd

rng = np.random.default_rng(8)
K, N1, N2 = 120, 260_000, 120_000
names = [f"Lender {i} Bank" for i in range(K)]
for i, n in {20: "Harvest Small Business Finance, LLC", 21: "Benworth Capital", 22: "Cross River Bank", 23: "Kabbage, Inc.", 24: "Customers Bank", 25: "Celtic Bank Corporation", 26: "Square Capital, LLC"}.items():
    names[i] = n
q = np.r_[rng.uniform(0, 4, K - 25), rng.uniform(8, 20, 25)]       # what the lender's customers are like
rng.shuffle(q)
own = 0.35 * q + rng.normal(0, .6, K).clip(-1, 1)                    # what the lender itself adds
size = rng.lognormal(0, .8, K)
stop = np.arange(K) < 5 + 5
stop[:5] = False


def choose(t, w):
    """Pick a lender for each borrower: closer in type and larger lenders more often."""
    out = np.empty(len(t), int)
    for k in np.unique(np.round(t)):
        i = np.where(np.round(t) == k)[0]
        p = w * np.exp(-np.abs(q - k) / 4)
        out[i] = rng.choice(K, len(i), p=p / p.sum())
    return out


def block(l, t, start, days, draw, first_id):
    n = len(l)
    d = [(start + dt.timedelta(int(x))).strftime("%m/%d/%Y") for x in rng.integers(0, days, n)]
    co = rng.random(n) < (1 + own[l] + .65 * t).clip(0, 90) / 100
    amt = np.exp(rng.normal(10, 1, n)).round(2)
    sc = rng.random(n) < .45
    return pd.DataFrame(dict(LoanNumber=np.arange(first_id, first_id + n), DateApproved=d, ProcessingMethod=draw, BorrowerState=rng.choice(["CA", "TX", "NY", "FL"], n), BorrowerZip="90001",
                             ProjectState="CA", ProjectCountyName="C1", LoanStatus=np.where(co, "Charged Off", "Paid in Full"), LoanStatusDate="09/01/2022", InitialApprovalAmount=amt, CurrentApprovalAmount=amt,
                             RuralUrbanIndicator=rng.choice(["R", "U"], n), LMIIndicator=rng.choice(["Y", "N"], n), BusinessAgeDescription="Existing or more than 2 years old", JobsReported=rng.integers(1, 6, n),
                             NAICSCode=rng.choice(["722511", "541110", "812112", "485310"], n), Race=rng.choice(["Unanswered", "White"], n), BusinessType=np.where(sc, "Sole Proprietorship", "Corporation"),
                             OriginatingLenderLocationID=l, OriginatingLender=np.array(names)[l], ForgivenessAmount=np.where(co, 0, amt), PAYROLL_PROCEED=amt * rng.uniform(.6, 1, n), OriginatingLenderState="CA", ServicingLenderLocationID=l))


T = lambda n: rng.choice([0, 2, 10, 16], n, p=[.45, .3, .15, .1]) + rng.uniform(-1, 1, n).clip(0)
t1 = T(N1)
A = block(choose(t1, size), t1, dt.date(2020, 4, 5), 110, "PPP", 1)
A["BorrowerName"] = [f"ONCE {i}" for i in range(N1)]
A["BorrowerAddress"] = [f"{i} MAIN" for i in range(N1)]
t = T(N2)
l1 = choose(t, size)
l2 = np.where(rng.random(N2) < .5, l1, choose(t, size * ~stop))
l2 = np.where(stop[l2], choose(t, size * ~stop), l2)
hand = (l1 == 5) & (rng.random(N2) < .8)
l2[hand] = 4
wrong = rng.random(N2) < .05
t2 = np.where(wrong, T(N2), t)
l2 = np.where(wrong, choose(t2, size * ~stop), l2)
F, S = block(l1, t, dt.date(2020, 4, 5), 110, "PPP", 10**6), block(l2, t2, dt.date(2021, 1, 15), 120, "PPS", 2 * 10**6)
F["BorrowerName"] = S["BorrowerName"] = [f"TWICE {i}" for i in range(N2)]
F["BorrowerAddress"] = [f"{i} OAK" for i in range(N2)]
S["BorrowerAddress"] = np.where(wrong | (rng.random(N2) < .1), [f"{i} ELM" for i in range(N2)], F["BorrowerAddress"])
for c in ("BorrowerState", "BusinessType", "NAICSCode", "JobsReported"):
    S[c] = np.where(wrong, S[c], F[c])
k = np.exp(rng.normal(0, .2, N2))
S["InitialApprovalAmount"] = S["CurrentApprovalAmount"] = (F["InitialApprovalAmount"] * k).round(2)
S["ForgivenessAmount"] = np.where(S["LoanStatus"] == "Charged Off", 0, S["CurrentApprovalAmount"])
lost = rng.random(N2) < .1                                           # second loans whose first loan is filed under another name
F.loc[lost, "BorrowerName"] = [f"OTHER {i}" for i in range(lost.sum())]
D = pd.concat([A, F, S])
os.makedirs("test_data_sorting", exist_ok=True)
D.iloc[:200_000].to_csv("test_data_sorting/public_150k_plus_T.csv", index=False)
D.iloc[200_000:].to_csv("test_data_sorting/public_up_to_150k_1_T.csv", index=False)
pd.DataFrame(dict(lender=names, own=own, customers=.65 * q, stopped=stop)).to_csv("test_data_sorting/planted.csv", index=False)
print("rows", len(D), "movers", int(((l1 != l2) & ~lost).sum()), "wrong matches among movers", float(wrong[(l1 != l2) & ~lost].mean()))
