"""
Made-up PPP-style files with known effects, to check that the regressions find them. No real loans are used.
Writes test_data/ (about 400,000 rows). Planted effects on charge-off, in percentage points: FinTech lender 5, Schedule C 3,
$20,833 loan 2, Schedule C after 4 March 2021 3; the share of Schedule C loans at $20,833 rises by 20 points after the rule.

Usage: python make_test_data.py, then point --data at test_data
"""
import numpy as np, pandas as pd, datetime as dt, os
rng=np.random.default_rng(0); n=400_000
L=[f"Bank {i}" for i in range(300)]+["Cross River Bank","Harvest Small Business Finance, LLC","Kabbage, Inc.","Capital One, National Association","Legacy Bank","Prestamos CDFI, LLC"]
pr=np.r_[np.full(300,.6/300),np.full(6,.4/6)]
l=rng.choice(len(L),n,p=pr); ft=(l>=300)
bts=["Sole Proprietorship","Limited  Liability Company(LLC)","Corporation","Subchapter S Corporation","Self-Employed Individuals","Independent Contractors","Non-Profit Organization","Partnership","Single Member LLC","Limited Liability Partnership","Cooperative"]
b=rng.choice(11,n,p=[.28,.2,.2,.1,.07,.07,.03,.02,.01,.01,.01]); sc=np.isin(b,[0,4,5])
d0=dt.date(2021,1,11); y21=rng.random(n)<.6
day=np.where(y21,rng.integers(0,140,n),-rng.integers(160,280,n))
date=[d0+dt.timedelta(int(x)) for x in day]
post=day>(dt.date(2021,3,4)-d0).days
capd=sc&(rng.random(n)<(.2+.2*post)); amt=np.where(capd,20833,np.round(np.exp(rng.normal(10,1.2,n)),2)); 
st=rng.choice(["CA","TX","NY","FL","GA","SD"],n)
leff=rng.normal(0,.01,306)[l]
p=.02+.05*ft+.03*sc+.02*capd+.03*(sc&post)+leff
u=rng.random(n); co=u<np.clip(p,0,1); act=rng.random(n)<.02
s=np.where(act,"Exemption 4",np.where(co,"Charged Off","Paid in Full"))
cols=dict(LoanNumber=np.arange(n),DateApproved=[x.strftime("%m/%d/%Y") for x in date],ProcessingMethod=np.where(y21&(rng.random(n)<.4),"PPS","PPP"),
BorrowerName=[f"NAME {i}" for i in rng.integers(0,n*3,n)],BorrowerAddress=[f"{i} Main St" for i in rng.integers(0,n,n)],BorrowerState=st,BorrowerZip="90001-1234",ProjectState=st,ProjectCountyName=[f"C{i}" for i in rng.integers(0,50,n)],LoanStatus=s,
LoanStatusDate=np.where(act,"",[ (x+dt.timedelta(400)).strftime("%m/%d/%Y") for x in date]),InitialApprovalAmount=amt,CurrentApprovalAmount=amt,RuralUrbanIndicator=rng.choice(["R","U"],n),LMIIndicator=rng.choice(["Y","N"],n),
BusinessAgeDescription=rng.choice(["Existing or more than 2 years old","New Business or 2 years or less","Unanswered"],n),JobsReported=np.where(sc,1,rng.integers(1,15,n)),NAICSCode=rng.choice(["722511","541110","812112","485310",""],n),Race=rng.choice(["Unanswered","White","Black or African American"],n,p=[.75,.15,.1]),
BusinessType=np.array(bts)[b],OriginatingLenderLocationID=l,OriginatingLender=np.array(L)[l],ForgivenessAmount=np.where(co|act,"",amt),PAYROLL_PROCEED=amt*.9)
D=pd.DataFrame(cols); os.makedirs("test_data",exist_ok=True)
D.iloc[:100000].to_csv("test_data/public_150k_plus_TEST.csv",index=False); D.iloc[100000:].to_csv("test_data/public_up_to_150k_1_TEST.csv",index=False)
