"""
Made-up borrowers with two loans, to check the same-borrower comparison. No real loans are used.
Reads test_data/ (run make_test_data.py first) and writes test_data_two_loans/. Lender risk is planted to pass one for one to
the borrower, and one borrower in ten is given 15 points of extra risk that follows them from lender to lender.

Usage: python make_test_data_two_loans.py, then point --data at test_data_two_loans
"""
import pandas as pd, numpy as np, os
rng=np.random.default_rng(3)
D=pd.concat([pd.read_csv(f,dtype=str) for f in ["test_data/public_150k_plus_TEST.csv","test_data/public_up_to_150k_1_TEST.csv"]])
n=len(D); L=D[["OriginatingLenderLocationID","OriginatingLender"]].drop_duplicates()
st=dict(zip(L.OriginatingLenderLocationID,rng.choice(["CA","TX","NY"],len(L))))
D["OriginatingLenderState"]=D.OriginatingLenderLocationID.map(st); D["ServicingLenderLocationID"]=np.where(rng.random(n)<.05,"999",D.OriginatingLenderLocationID)
# unique borrowers, then second loans for 30% of 2020 first draws; half switch lender. planted: lender effect passes one for one, borrower effect separate
D["BorrowerName"]=["BORROWER%d"%i for i in range(n)]
lid=L.OriginatingLenderLocationID.to_numpy(); lr=pd.Series(np.clip(rng.normal(3,4,len(lid)),0,20),index=lid)
D=D[D.ProcessingMethod=="PPP"].copy(); n=len(D)
be=np.where(rng.random(n)<.1,15,0)
p=(1+be+D.OriginatingLenderLocationID.map(lr).to_numpy())/100
act=D.LoanStatus=="Exemption 4"
D["LoanStatus"]=np.where(act,"Exemption 4",np.where(rng.random(n)<p,"Charged Off","Paid in Full"))
f=D[(pd.to_datetime(D.DateApproved)<"2021-01-01")&~act]; i=rng.choice(len(f),int(.6*len(f)),replace=False); S=f.iloc[i].copy(); b2=be[np.flatnonzero((pd.to_datetime(D.DateApproved)<"2021-01-01")&~act)[i]]
sw=rng.random(len(S))<.5
newl=rng.choice(L.index.size,len(S)); LL=L.reset_index(drop=True)
S.loc[sw,"OriginatingLenderLocationID"]=LL.OriginatingLenderLocationID.to_numpy()[newl][sw]; S["OriginatingLender"]=S.OriginatingLenderLocationID.map(dict(zip(LL.OriginatingLenderLocationID,LL.OriginatingLender)))
k=np.exp(rng.normal(0,.2,len(S)))
for c in ("InitialApprovalAmount","CurrentApprovalAmount"): S[c]=(S[c].astype(float)*k).round(2).astype(str)
S["ProcessingMethod"]="PPS"; S["LoanNumber"]=np.arange(10**7,10**7+len(S)).astype(str)
S["DateApproved"]=[(pd.Timestamp("2021-01-15")+pd.Timedelta(days=int(k))).strftime("%m/%d/%Y") for k in rng.integers(0,100,len(S))]
p=(1+b2+S.OriginatingLenderLocationID.map(lr).to_numpy())/100
S["LoanStatus"]=np.where(rng.random(len(S))<p,"Charged Off","Paid in Full"); S["OriginatingLenderState"]=S.OriginatingLenderLocationID.map(st); S["ServicingLenderLocationID"]=S.OriginatingLenderLocationID
D=pd.concat([D,S]); D.loc[D.LoanStatus=="Charged Off","ForgivenessAmount"]=""
os.makedirs("test_data_two_loans",exist_ok=True); D.iloc[:100000].to_csv("test_data_two_loans/public_150k_plus_T.csv",index=False); D.iloc[100000:].to_csv("test_data_two_loans/public_up_to_150k_1_T.csv",index=False); print(len(D),len(S),sw.sum())
