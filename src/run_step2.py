import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"src")
from features import build, COVS
from validation import *
from sklearn.linear_model import TweedieRegressor
from sklearn.model_selection import GroupKFold
OUT="outputs/step2/"; import os; os.makedirs(OUT,exist_ok=True)
CUT=pd.Timestamp("2023-10-01"); P=1.5; CAPQ=0.98
df=add_dates(pd.read_csv("data/assessment_train.csv"))
df["ultimate_loss"]=df.ultimate_loss.clip(lower=0)
mat=mature_mask(df,6)
tr_mask=(df.policy_start_date<CUT)&(df.slice_start<CUT)&mat          # strict: only experience observable before cutoff
tr_relax=(df.policy_start_date<CUT)&mat                              # sensitivity: later slices of old policies allowed
va_mask=(df.policy_start_date>=CUT)&mat
print("train rows/policies",tr_mask.sum(),df[tr_mask].policy_id.nunique(),"| relaxed",tr_relax.sum(),"| valid",va_mask.sum(),df[va_mask].policy_id.nunique())
tr,va,trr=df[tr_mask],df[va_mask],df[tr_relax]
assert set(tr.policy_id).isdisjoint(va.policy_id)
res={}
def rec(name,pred,d=va):
    m=metrics(d,pred); res[name]=m; print(name,{k:round(v,4) for k,v in m.items()}); return m
# ---- baselines
cov_lc=tr.groupby("coverage_name").apply(lambda g:g.ultimate_loss.sum()/g.earned_exposure_years.sum())
rec("0_coverage_mean",va.coverage_name.map(cov_lc).values)
rec("0b_incumbent_premium_only",va.written_premium_per_year.values)   # existing rating plan as a ranking benchmark
# ---- features
def feats(train,other,prem):
    Xt,maps=build(train); Xo,_=build(other,maps)
    if not prem: Xt=Xt.drop(columns="written_premium_per_year"); Xo=Xo.drop(columns="written_premium_per_year")
    return Xt,Xo,maps
# ---- GLM per coverage
def glm_fit_predict(train,other,prem=False):
    Xt,Xo,_=feats(train,other,prem); pred=np.zeros(len(other))
    for cov in COVS:
        mt=(train.coverage_name==cov).values; mo=(other.coverage_name==cov).values
        A=Xt[mt].drop(columns="coverage_name"); B=Xo[mo].drop(columns="coverage_name")
        cats=[c for c in A.columns if not pd.api.types.is_numeric_dtype(A[c])]; nums=[c for c in A.columns if c not in cats]
        A=A.dropna(axis=1,how="all"); nums=[c for c in nums if c in A.columns]; B=B[A.columns]
        med=A[nums].median(); 
        def prep(Z): 
            Z=Z.copy(); 
            for c in nums: Z[c+"_na"]=Z[c].isna().astype(int)
            Z[nums]=Z[nums].fillna(med); return Z
        A,B=prep(A),prep(B)
        # basic nonlinearity: bands for driver age and licence months
        for Z in (A,B):
            Z["age2"]=Z.driver_age_yrs**2/100; Z["lic_log"]=np.log1p(Z.driver_months_licensed)
        A=pd.get_dummies(A,columns=cats,dtype=float); B=pd.get_dummies(B,columns=cats,dtype=float).reindex(columns=A.columns,fill_value=0)
        mu,sd=A.mean(),A.std().replace(0,1); A=(A-mu)/sd; B=(B-mu)/sd
        keep=A.columns[A.std()>0]; A,B=A[keep],B[keep]
        g=TweedieRegressor(power=P,link="log",alpha=1e-2,max_iter=2000,solver="lbfgs")
        w=train.earned_exposure_years.values[mt]; y=train.ultimate_loss.values[mt]/w; ok=w>=0.02
        g.fit(A[ok.astype(bool)],y[ok],sample_weight=w[ok]); pred[mo]=np.clip(g.predict(B),0,float(np.quantile(y,0.999)))
    return pred
t=time.time(); pg=glm_fit_predict(tr,va); rec("1_glm_tweedie",pg); print("glm sec",round(time.time()-t))
# ---- LightGBM
BASE={}
CAPS={}
def lgb_data(X,d):
    X=X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]): X[c]=X[c].astype("category")
    return lgb.Dataset(X,label=np.minimum(d.ultimate_loss.values,d.coverage_name.map(CAPS).values),init_score=np.log(d.earned_exposure_years.values)+np.log(d.coverage_name.map(BASE).values),free_raw_data=False)
GRID=[dict(num_leaves=8,min_child_samples=400,learning_rate=0.02,feature_fraction=0.7,lambda_l2=50),
      dict(num_leaves=16,min_child_samples=800,learning_rate=0.02,feature_fraction=0.7,lambda_l2=100),
      dict(num_leaves=31,min_child_samples=1500,learning_rate=0.02,feature_fraction=0.6,lambda_l2=200)]
def lgb_fit_predict(train,other,prem=False,tag=""):
    CAPS.update(train[train.ultimate_loss>0].groupby('coverage_name').ultimate_loss.quantile(CAPQ).to_dict())
    BASE.update(train.groupby('coverage_name').apply(lambda g:g.ultimate_loss.sum()/g.earned_exposure_years.sum()).to_dict())
    Xt,Xo,maps=feats(train,other,prem)
    for c in Xt.columns:
        if not pd.api.types.is_numeric_dtype(Xt[c]):
            cats=pd.api.types.CategoricalDtype(sorted(Xt[c].unique())); Xt[c]=Xt[c].astype(cats); Xo[c]=Xo[c].astype(cats)
    dtr=lgb_data(Xt,train); folds=list(GroupKFold(3).split(Xt,groups=train.policy_id))
    best=None
    for i,g in enumerate(GRID):
        prm=dict(objective="tweedie",tweedie_variance_power=P,verbose=-1,bagging_fraction=0.8,bagging_freq=1,seed=7,num_threads=1,max_bin=63,cat_smooth=200,cat_l2=100,min_data_per_group=500,max_cat_threshold=16,**g)
        cv=lgb.cv(prm,dtr,num_boost_round=1500,folds=folds,callbacks=[lgb.early_stopping(150,verbose=False)],stratified=False)
        k=[x for x in cv if x.endswith("-mean")][0]; sc=min(cv[k]); nb=int(np.argmin(cv[k])+1)
        print(tag,"grid",i,"cv tweedie",round(sc,4),"rounds",nb)
        if best is None or sc<best[0]: best=(sc,nb,prm,i)
    m=lgb.train(best[2],dtr,num_boost_round=best[1])
    raw=m.predict(Xo,raw_score=True); return np.exp(raw)*other.coverage_name.map(BASE).values,m,best
t=time.time()
p2,m2,b2=lgb_fit_predict(tr,va,False,"lgb"); rec("2_lgbm_no_premium",p2); print("lgb sec",round(time.time()-t))
p3,m3,b3=lgb_fit_predict(tr,va,True,"lgb+prem"); rec("3_lgbm_with_premium",p3)
# ablations on the flagged fields (reuse best params of model 2, fixed rounds)
def quick(drop,tag):
    Xt,Xo,_=feats(tr,va,False)
    for c in drop: Xt=Xt.drop(columns=c); Xo=Xo.drop(columns=c)
    for c in Xt.columns:
        if not pd.api.types.is_numeric_dtype(Xt[c]):
            cats=pd.api.types.CategoricalDtype(sorted(Xt[c].unique())); Xt[c]=Xt[c].astype(cats); Xo[c]=Xo[c].astype(cats)
    m=lgb.train(b2[2],lgb_data(Xt,tr),num_boost_round=b2[1]); rec(tag,np.exp(m.predict(Xo,raw_score=True))*va.coverage_name.map(BASE).values)
quick(["producer_agency"],"2a_no_producer")
quick(["driver_license_status"],"2b_no_license_status")
quick(["producer_agency","driver_license_status","vehicle_model"],"2c_no_producer_license_model")
# relaxed-train sensitivity
p2r,_,_=lgb_fit_predict(trr,va,False,"lgb-relaxed"); rec("2r_lgbm_relaxed_train",p2r)
# per-coverage evaluation of model 2
for cov in COVS:
    mk=(va.coverage_name==cov).values; res[f"2_by_cov_{cov}"]=metrics(va[mk],p2[mk]); 
ci={}
for n,pp in [('0b_incumbent_premium_only',va.written_premium_per_year.values),('1_glm_tweedie',pg),('2_lgbm_no_premium',p2),('3_lgbm_with_premium',p3),('2r_lgbm_relaxed_train',p2r)]:
    ci[n]=bootstrap_gini(va,pp); res[n]['policy_gini_ci_lo'],res[n]['policy_gini_ci_hi']=ci[n][0],ci[n][2]
pd.DataFrame(res).T.to_csv(OUT+"metrics.csv"); print(pd.DataFrame(res).T.round(4).to_string())
# decile tables
for n,pp in [("glm",None),("lgbm",p2),("lgbm_prem",p3)]:
    if pp is None: continue
    dt=decile_table(policy_level(va,pp)); dt.to_csv(OUT+f"decile_{n}.csv"); print(n); print(dt[["pol","pred_lc","act_lc","AE","actual_LR"]].round(2))
# lift plot
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
for n,pp in [("LGBM",p2),("LGBM+premium",p3),("incumbent premium",va.written_premium_per_year.values)]:
    dt=decile_table(policy_level(va,pp)); ax[0].plot(dt.index+1,dt.act_lc,marker="o",label=n)
ax[0].set_title("Actual loss cost by predicted decile (policy level, validation)"); ax[0].legend(); ax[0].set_xlabel("decile (1 = lowest predicted)")
dt=decile_table(policy_level(va,p2)); ax[1].plot(dt.index+1,dt.pred_lc,marker="o",label="predicted"); ax[1].plot(dt.index+1,dt.act_lc,marker="o",label="actual"); ax[1].legend(); ax[1].set_title("Calibration by decile – LGBM"); 
plt.tight_layout(); plt.savefig(OUT+"lift.png",dpi=110)
imp=pd.Series(m2.feature_importance("gain"),index=m2.feature_name()).sort_values(ascending=False); imp.to_csv(OUT+"lgbm_importance.csv"); print(imp.head(15))
json.dump({"cut":str(CUT),"best_params_nopremium":b2[2],"rounds":b2[1],"cv_dev":b2[0]},open(OUT+"best.json","w"),default=str)
