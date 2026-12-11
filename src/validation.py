"""Validation design: time-ordered, policy-grouped, maturity-aware, scored at policy level."""
import numpy as np, pandas as pd
VAL_DATE=pd.Timestamp("2025-07-02")   # estimated in step 1
def add_dates(df):
    df=df.copy(); df["policy_start_date"]=pd.to_datetime(df["policy_start_date"])
    s=df.sort_values(["vehicle_id","coverage_name","driver_age"])
    prior=s.groupby(["vehicle_id","coverage_name"]).earned_exposure_years.cumsum()-s.earned_exposure_years   # exposure earned before this slice
    df["slice_start"]=df.policy_start_date+pd.to_timedelta(prior.reindex(df.index)*365.25,unit="D")
    df["slice_end"]=df.slice_start+pd.to_timedelta(df.earned_exposure_years*365.25,unit="D")
    return df
def mature_mask(df,months=6): return df.slice_end<=VAL_DATE-pd.Timedelta(days=30.4*months)
def tweedie_dev(y,mu,w,p=1.5):
    mu=np.maximum(mu,1e-9); y=np.asarray(y)
    d=2*(np.where(y>0,y**(2-p)/((1-p)*(2-p)),0)-y*mu**(1-p)/(1-p)+mu**(2-p)/(2-p)); return float((w*d).sum()/w.sum())
def gini(actual,pred_rate,expo):
    """Normalised exposure-weighted Gini: rank by predicted rate (desc risk first)."""
    o=np.argsort(-pred_rate/1); a=actual[o]; e=expo[o]
    cl=np.r_[0,np.cumsum(a)]/a.sum(); ce=np.r_[0,np.cumsum(e)]/e.sum()
    g=1-2*np.trapezoid(cl,ce)  # area under loss-vs-exposure curve; high-risk-first => curve above diagonal
    # perfect ordering: sort by actual rate
    o2=np.argsort(-(actual/e)); cl2=np.r_[0,np.cumsum(actual[o2])]/a.sum(); ce2=np.r_[0,np.cumsum(e[o2])]/e.sum()
    gp=1-2*np.trapezoid(cl2,ce2); return float(-g/-gp) if gp!=0 else np.nan
def policy_level(df,pred_rate):
    t=pd.DataFrame({"policy_id":df.policy_id.values,"pred_loss":pred_rate*df.earned_exposure_years.values,"act":df.ultimate_loss.values,"expo":df.earned_exposure_years.values,"prem":df.earned_premium.values})
    return t.groupby("policy_id").sum()
def decile_table(p,n=10):
    p=p.copy(); p["rate"]=p.pred_loss/p.expo; p=p.sort_values("rate"); p["cum"]=p.expo.cumsum()/p.expo.sum()
    p["dec"]=np.minimum((p.cum*n).astype(int),n-1)+0
    t=p.groupby("dec").agg(expo=("expo","sum"),pred=("pred_loss","sum"),act=("act","sum"),prem=("prem","sum"),pol=("expo","size"))
    t["pred_lc"]=t.pred/t.expo; t["act_lc"]=t.act/t.expo; t["AE"]=t.act/t.pred; t["actual_LR"]=t.act/t.prem; return t
def metrics(df,pred_rate):
    y=df.ultimate_loss.values; w=df.earned_exposure_years.values
    p=policy_level(df,pred_rate); r=p.pred_loss/p.expo
    return {"row_tweedie_dev":tweedie_dev(y,pred_rate*w,np.ones_like(w)),"row_gini":gini(y,pred_rate,w),
            "policy_gini":gini(p.act.values,r.values,p.expo.values),"AE_total":float(y.sum()/(pred_rate*w).sum()),"n_policies":len(p)}

def bootstrap_gini(df,pred_rate,n=300,seed=0):
    p=policy_level(df,pred_rate); r=(p.pred_loss/p.expo).values; a=p.act.values; e=p.expo.values; rng=np.random.default_rng(seed); out=[]
    for _ in range(n):
        i=rng.integers(0,len(p),len(p)); out.append(gini(a[i],r[i],e[i]))
    return np.percentile(out,[2.5,50,97.5])
