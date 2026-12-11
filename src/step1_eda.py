"""Step 1: data audit & understanding. Run: python src/step1_eda.py <path/to/assessment_train.csv>"""
import sys, re, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = sys.argv[1] if len(sys.argv)>1 else "data/assessment_train.csv"
OUT="outputs/"; T=OUT+"tables/"; F=OUT+"figures/"
df = pd.read_csv(P, parse_dates=["policy_start_date"])
log=[]; 
def say(*a): s=" ".join(str(x) for x in a); print(s); log.append(s)

# ---- 1. basic integrity
say("rows",len(df),"policies",df.policy_id.nunique(),"vehicles",df.vehicle_id.nunique())
say("row_id unique:",df.row_id.is_unique)
say("vehicle->policy unique:",(df.groupby("vehicle_id").policy_id.nunique()==1).all())
say("negative incurred rows:",(df.incurred_loss<0).sum(),"| ultimate>0 & incurred<=0:",((df.ultimate_loss>0)&(df.incurred_loss<=0)).sum(),
    "| incurred>0 & ultimate==0:",((df.incurred_loss>0)&(df.ultimate_loss==0)).sum())
say("earned_premium == written_premium_per_year*exposure (max rel err):",
    float((df.earned_premium/(df.written_premium_per_year*df.earned_exposure_years).replace(0,np.nan)-1).abs().max()))
miss=df.isna().mean().sort_values(ascending=False).round(4); miss.to_csv(T+"missingness.csv")

# ---- 2. decode fields
df["driver_age_yrs"]=df.driver_age/365.25                       # raw field is age in DAYS
rs=df.vehicle_risk_scores.str.extract(r"vISO:(\d*):(\d*):(\d*):(\d*);")
for i,c in enumerate(["iso_s1","iso_s2","iso_s3","iso_s4"]): df[c]=pd.to_numeric(rs[i],errors="coerce")
say("risk score parse failures (non-null string, unparsed):",int((df.vehicle_risk_scores.notna()&rs[0].isna()).sum()))
say("risk score components missing %:",df[["iso_s1","iso_s2","iso_s3","iso_s4"]].isna().mean().round(3).to_dict())
for c in ["iso_s1","iso_s2","iso_s3","iso_s4"]: say(c,df[c].describe()[["min","50%","max"]].to_dict())
say("risk score string constant within vehicle?",df.groupby("vehicle_id").vehicle_risk_scores.nunique().mean().round(2),"(avg distinct per vehicle)")

# ---- 3. rebuild time axis: rows are consecutive earned slices of a vehicle-coverage
# order by driver_age (age in days advances with calendar time); date = policy start + cumulative prior exposure
df=df.sort_values(["vehicle_id","coverage_name","driver_age"]).reset_index(drop=True)
g=df.groupby(["vehicle_id","coverage_name"])
df["slice_no"]=g.cumcount()
df["cum_prior_expo"]=g.earned_exposure_years.cumsum()-df.earned_exposure_years
df["slice_start"]=df.policy_start_date+pd.to_timedelta(df.cum_prior_expo*365.25,unit="D")
df["slice_end"]=df.slice_start+pd.to_timedelta(df.earned_exposure_years*365.25,unit="D")
gap=g.driver_age.diff(); prev=g.earned_exposure_years.shift()*365.25
df["age_gap_vs_prev_expo_days"]=gap-prev
say("share of consecutive slices where age gap ~ prior exposure (|diff|<=3d):",float((df.age_gap_vs_prev_expo_days.abs()<=3).mean()))
say("vehicle-coverage chains with a big age jump (>1yr beyond exposure => driver change on same vehicle_id):",
    int(df.loc[df.age_gap_vs_prev_expo_days>365,["vehicle_id","coverage_name"]].drop_duplicates().shape[0]))
val=df.groupby("policy_id").slice_end.max()
say("slice_end distribution (policy max):",val.quantile([0,.5,.9,.99,1]).dt.date.to_dict())
VAL=df.slice_end.quantile(.99); say("Approx valuation date (99th pct of slice_end):",VAL.date())
df["calendar_q"]=df.slice_start.dt.to_period("Q")
df["maturity_days"]=(VAL-df.slice_end).dt.days.clip(lower=0)    # days since slice finished earning

# ---- 4. target definition & development
df["ult_per_year"]=df.ultimate_loss/df.earned_exposure_years
df["inc_per_year"]=df.incurred_loss/df.earned_exposure_years
df["has_claim"]=(df.ultimate_loss>0).astype(int)
ldf=df[df.incurred_loss>0].copy(); ldf["ldf"]=ldf.ultimate_loss/ldf.incurred_loss
ldf["mat_bucket"]=pd.cut(ldf.maturity_days,[-1,90,180,365,540,730,1100,2000],labels=["0-90","91-180","181-365","366-540","541-730","731-1100","1100+"])
t=ldf.groupby(["coverage_name","mat_bucket"],observed=True).agg(n=("ldf","size"),ldf_median=("ldf","median"),ldf_mean=("ldf","mean"),ldf_min=("ldf","min"),ldf_max=("ldf","max")); t.to_csv(T+"ldf_by_maturity.csv"); print(t)
say("claim-bearing rows:",int(df.has_claim.sum()),f"({df.has_claim.mean():.2%}); LDF overall median {ldf.ldf.median():.3f}")
say("claims with LDF>10:",int((ldf.ldf>10).sum()))

# ---- 5. coverage economics
cv=df.groupby("coverage_name").agg(rows=("row_id","size"),expo=("earned_exposure_years","sum"),ep=("earned_premium","sum"),inc=("incurred_loss","sum"),ult=("ultimate_loss","sum"),claim_rows=("has_claim","sum"))
cv["freq_per_expo"]=cv.claim_rows/cv.expo; cv["sev"]=cv.ult/cv.claim_rows; cv["loss_cost"]=cv.ult/cv.expo; cv["loss_ratio"]=cv.ult/cv.ep
cv.to_csv(T+"coverage_summary.csv"); print(cv.round(3).T)
q=df.groupby("calendar_q").agg(expo=("earned_exposure_years","sum"),ep=("earned_premium","sum"),ult=("ultimate_loss","sum"),inc=("incurred_loss","sum"))
q["lc"]=q.ult/q.expo; q["lr"]=q.ult/q.ep; q.to_csv(T+"calendar_quarter_summary.csv"); print(q.round(3))
sev=df.loc[df.ultimate_loss>0,["coverage_name","ultimate_loss"]]
tail=sev.groupby("coverage_name").ultimate_loss.describe(percentiles=[.5,.9,.99]); tail.to_csv(T+"severity_tail.csv"); print(tail.round(0))
top=df.sort_values("ultimate_loss",ascending=False)
say("top 1% of claim rows share of total ultimate:",float(top.ultimate_loss.head(int(.01*df.has_claim.sum())).sum()/df.ultimate_loss.sum()))
pol=df.groupby("policy_id").agg(expo=("earned_exposure_years","sum"),ult=("ultimate_loss","sum"),ep=("earned_premium","sum"))
say("policies with zero ultimate:",float((pol.ult==0).mean()),"| policy-level LC per expo-year quantiles:",(pol.ult/pol.expo).quantile([.5,.9,.99]).round(0).to_dict())

# ---- 6. one-way relativities (exposure-weighted loss cost)
def oneway(col,bins=None,name=None):
    x=df[[col,"earned_exposure_years","ultimate_loss","has_claim","coverage_name"]].copy()
    x["b"]=pd.qcut(x[col],bins,duplicates="drop") if bins else x[col].astype(object).fillna("MISSING")
    r=x.groupby(["coverage_name","b"],observed=True).agg(expo=("earned_exposure_years","sum"),ult=("ultimate_loss","sum"),cl=("has_claim","sum"))
    r["loss_cost"]=r.ult/r.expo; r["freq"]=r.cl/r.expo; r.to_csv(T+f"oneway_{name or col}.csv"); return r
for col,b in [("driver_age_yrs",8),("driver_months_licensed",8),("vehicle_age",8),("zipcode_population_density",8),("iso_s1",6),("iso_s3",5),("written_premium_per_year",8),("vehicle_cost_new",5),("excess_driver_count",None),("vehicle_count",None),("driver_marital",None),("driver_license_status",None),("coverage_deductible",None),("coverage_limit_1",None),("coverage_limit_2",None)]:
    oneway(col,b)
fig,ax=plt.subplots(2,3,figsize=(16,8))
for a,(col,b) in zip(ax.ravel(),[("driver_age_yrs",10),("driver_months_licensed",8),("vehicle_age",8),("zipcode_population_density",8),("iso_s1",8),("written_premium_per_year",10)]):
    x=df[[col,"earned_exposure_years","ultimate_loss","coverage_name"]].dropna(); x["b"]=pd.qcut(x[col],b,duplicates="drop")
    r=x.groupby(["b","coverage_name"],observed=True).agg(e=("earned_exposure_years","sum"),u=("ultimate_loss","sum")); r=(r.u/r.e).unstack()
    r.index=[f"{i.mid:.3g}" for i in r.index]; r.plot(ax=a,marker="o"); a.set_title(f"Loss cost / exposure-yr vs {col}"); a.set_xlabel("")
plt.tight_layout(); plt.savefig(F+"oneways.png",dpi=110); plt.close()
fig,ax=plt.subplots(1,3,figsize=(16,4))
q[["lc"]].plot(ax=ax[0],marker="o",title="Loss cost / exposure-yr by slice-start quarter"); 
ldf.boxplot(column="ldf",by="mat_bucket",ax=ax[1]); ax[1].set_ylim(0.9,3); ax[1].set_title("Ultimate/incurred on claim rows vs maturity")
np.log10(sev.ultimate_loss).hist(bins=60,ax=ax[2]); ax[2].set_title("log10 ultimate (claim rows)")
plt.tight_layout(); plt.savefig(F+"time_dev_severity.png",dpi=110); plt.close()
fig,a=plt.subplots(figsize=(7,4)); df.earned_exposure_years.hist(bins=100,ax=a); a.set_title("earned_exposure_years per row"); plt.savefig(F+"exposure.png",dpi=110); plt.close()

# ---- 7. leakage screen: does a field 'know' the outcome?
df["claim_q"]=df.has_claim
chk={}
for c in ["written_premium_per_year","vehicle_count","excess_driver_count","driver_license_status","driver_months_licensed","zipcode_population_density"]:
    pass
# written premium moves after a claim within a vehicle-coverage chain? compare premium change into next slice after a claim vs no claim
df["prem_next"]=g.written_premium_per_year.shift(-1); df["prem_chg"]=(df.prem_next/df.written_premium_per_year.replace(0,np.nan)-1).replace([np.inf,-np.inf],np.nan)
df["claim_prev"]=g.has_claim.shift(1)
say("mean premium change into next slice | claim in this slice:",float(df.loc[df.has_claim==1,"prem_chg"].mean()),"| no claim:",float(df.loc[df.has_claim==0,"prem_chg"].mean()))
say("premium change in slice AFTER no-claim vs AFTER claim, median:",float(df.loc[df.has_claim==1,"prem_chg"].median()),float(df.loc[df.has_claim==0,"prem_chg"].median()))
for c in ["vehicle_count","excess_driver_count","producer_code","vehicle_age","driver_license_status"]:
    say(f"{c}: avg # distinct values within a vehicle chain =",round(df.groupby('vehicle_id')[c].nunique().mean(),2))
# claim propensity by chain position (is first slice systematically cleaner? cold-start)
r=df.groupby(df.slice_no.clip(upper=8)).agg(e=("earned_exposure_years","sum"),u=("ultimate_loss","sum"),ep=("earned_premium","sum")); r["lc"]=r.u/r.e; r["lr"]=r.u/r.ep; print(r.round(2)); r.to_csv(T+"by_slice_no.csv")
open(OUT+"step1_log.txt","w").write("\n".join(log))
