"""Final model bundle: per-coverage Tweedie trees on an incumbent-premium offset (BI/PD), premium x scalar fallback (COMP/COLL),
no-premium backup variant, per-coverage calibration scalar and tail cap. Annual loss-cost per row."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from features import build, COVS
from modeling import GRIDS, P, best_alpha, prem_rate
STR_COLS=["vehicle_make","vehicle_model","driver_marital","driver_license_status","producer_code","vehicle_risk_scores","coverage_name"]
NUM_COLS=["vehicle_count","excess_driver_count","vehicle_age","vehicle_cost_new","driver_age","driver_months_licensed","zipcode_population_density",
          "coverage_deductible","coverage_limit_1","coverage_limit_2"]
BASE_PRM=dict(verbose=-1,bagging_fraction=0.8,bagging_freq=1,seed=7,num_threads=1,max_bin=63,feature_fraction=0.7,learning_rate=0.02,
              cat_smooth=200,cat_l2=100,min_data_per_group=300,max_cat_threshold=16)
def harmonise(df):
    """Make an incoming frame look like training data: add missing columns, fix dtypes, driver_age in days."""
    d=df.copy()
    for c in STR_COLS:
        if c not in d: d[c]=pd.Series(pd.NA,index=d.index,dtype="str")
    for c in NUM_COLS:
        d[c]=pd.to_numeric(d[c],errors="coerce") if c in d else np.nan
    if d.driver_age.notna().any() and d.driver_age.median()<150: d["driver_age"]=d.driver_age*365.25   # years supplied instead of days
    d["vehicle_risk_scores"]=d.vehicle_risk_scores.astype("object")
    if "written_premium_per_year" in d: d["written_premium_per_year"]=pd.to_numeric(d.written_premium_per_year,errors="coerce")
    return d
def _prep(train,other,use_prem):
    Xt,maps=build(train); Xo,_=build(other,maps)
    Xt=Xt.drop(columns=["written_premium_per_year"],errors="ignore"); Xo=Xo.drop(columns=["written_premium_per_year"],errors="ignore")
    dt={}
    for c in Xt.columns:
        if not pd.api.types.is_numeric_dtype(Xt[c]):
            t=pd.api.types.CategoricalDtype(sorted(Xt[c].unique())); dt[c]=t; Xt[c]=Xt[c].astype(t); Xo[c]=Xo[c].astype(t)
    return Xt,Xo,maps,dt
def fit_variant(train,use_prem,tree_covs=("BI","PD"),capq=0.98):
    Xt,_,maps,dt=_prep(train,train.head(5),use_prem); V={"maps":maps,"dtypes":dt,"cov":{}}
    for cov in COVS:
        mt=(train.coverage_name==cov).values; d=train[mt]; e=d.earned_exposure_years.values
        pr=prem_rate(d) if use_prem else None
        alpha=best_alpha(pr,e,d.ultimate_loss.values) if use_prem else 0.0
        rel=pr**alpha if use_prem else np.ones(len(d)); k=d.ultimate_loss.sum()/(e*rel).sum()
        M={"alpha":alpha,"k":k,"booster":None,"calib":1.0,"cap":np.inf}
        if cov in tree_covs:
            A=Xt[mt].drop(columns="coverage_name"); cap=d.loc[d.ultimate_loss>0,"ultimate_loss"].quantile(capq); y=np.minimum(d.ultimate_loss.values,cap)
            ds=lgb.Dataset(A,label=y,init_score=np.log(e*k*rel),free_raw_data=False); folds=list(GroupKFold(3).split(A,groups=d.policy_id.values)); best=None
            for g in GRIDS:
                prm=dict(objective="tweedie",tweedie_variance_power=P,**BASE_PRM,**g)
                cv=lgb.cv(prm,ds,num_boost_round=800,folds=folds,callbacks=[lgb.early_stopping(100,verbose=False)],stratified=False)
                kk=[x for x in cv if x.endswith("-mean")][0]; sc=min(cv[kk]); nb=int(np.argmin(cv[kk])+1)
                if best is None or sc<best[0]: best=(sc,nb,prm)
            M["booster"]=lgb.train(best[2],ds,num_boost_round=best[1]); M["rounds"]=best[1]; M["cols"]=list(A.columns)
        V["cov"][cov]=M
    return V
def raw_rate(V,df,use_prem):
    """Annual loss-cost per row before calibration/cap."""
    df=harmonise(df); X,_=build(df,V["maps"]); X=X.drop(columns=["written_premium_per_year"],errors="ignore")
    for c,t in V["dtypes"].items(): X[c]=X[c].astype(t)
    out=np.full(len(df),np.nan); cov=df.coverage_name.values
    for c,M in V["cov"].items():
        m=cov==c
        if not m.any(): continue
        rel=prem_rate(df[m])**M["alpha"] if use_prem else np.ones(m.sum())
        r=M["k"]*rel
        if M["booster"] is not None: r=r*np.exp(M["booster"].predict(X[m].drop(columns="coverage_name")[M["cols"]],raw_score=True))
        out[m]=r
    return out
def calibrate(V,df,use_prem,cap_q=0.99,recent_start=None):
    """Set per-coverage scalar so recent predicted == recent actual; cap = quantile of training predictions."""
    r=raw_rate(V,df,use_prem); cov=df.coverage_name.values; w=df.earned_exposure_years.values
    for c,M in V["cov"].items():
        m=cov==c; M["cap"]=float(np.quantile(r[m],cap_q))
        rr=df[m]; sel=(rr.slice_start>=recent_start).values if recent_start is not None else np.ones(m.sum(),bool)
        pl=(np.minimum(r[m],M["cap"])*w[m])[sel].sum(); M["calib"]=float(rr.ultimate_loss.values[sel].sum()/pl) if pl>0 else 1.0
    return V
def predict(V,df,use_prem):
    r=raw_rate(V,df,use_prem); cov=df.coverage_name.values; out=np.zeros(len(r))
    base=np.nanmean([M["k"] for M in V["cov"].values()])
    for c,M in V["cov"].items():
        m=cov==c; out[m]=np.minimum(r[m],M["cap"])*M["calib"]
    unk=~np.isin(cov,list(V["cov"])); out[unk]=base
    out=np.where(np.isfinite(out),out,base); return np.clip(out,0,None)
