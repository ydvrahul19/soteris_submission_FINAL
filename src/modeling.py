"""Per-coverage LightGBM models: Tweedie pure-premium, and frequency x severity; optional incumbent-premium offset."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from features import build, COVS
P=1.5
GRIDS=[dict(num_leaves=4,min_child_samples=300,lambda_l2=100),dict(num_leaves=8,min_child_samples=500,lambda_l2=200)]
def prep(train,other,drop=(),prem_feature=False):
    Xt,maps=build(train); Xo,_=build(other,maps)
    drop=list(drop)+([] if prem_feature else ["written_premium_per_year"])
    Xt=Xt.drop(columns=drop); Xo=Xo.drop(columns=drop)
    for c in Xt.columns:
        if not pd.api.types.is_numeric_dtype(Xt[c]):
            t=pd.api.types.CategoricalDtype(sorted(Xt[c].unique())); Xt[c]=Xt[c].astype(t); Xo[c]=Xo[c].astype(t)
    return Xt,Xo
def prem_rate(d): return d.written_premium_per_year.clip(lower=20,upper=3000).values
def best_alpha(pr,e,y,grid=(0.4,0.6,0.8,1.0)):
    """premium elasticity chosen on TRAINING data by Tweedie deviance of mu = k * premium^alpha * exposure."""
    from validation import tweedie_dev
    out=[]
    for a in grid:
        rel=pr**a; k=y.sum()/(e*rel).sum(); out.append((tweedie_dev(y,k*rel*e,np.ones_like(e)),a))
    return min(out)[1]
def mono(cols,on):
    m={"driver_months_licensed":-1,"iso_s1":1}; return [m.get(c,0) for c in cols] if on else None
def fit_predict(train,other,kind="tweedie",offset="base",drop=(),prem_feature=False,monotone=False,capq=0.98,seed=7,verbose=False):
    """offset: 'base' (coverage base rate) or 'premium' (incumbent premium x coverage loss ratio)."""
    Xt,Xo=prep(train,other,drop,prem_feature); pred=np.zeros(len(other)); info={}
    for cov in COVS:
        mt=(train.coverage_name==cov).values; mo=(other.coverage_name==cov).values
        A,B=Xt[mt].drop(columns="coverage_name"),Xo[mo].drop(columns="coverage_name"); d=train[mt]; e=d.earned_exposure_years.values
        cap=d.loc[d.ultimate_loss>0,"ultimate_loss"].quantile(capq); y=np.minimum(d.ultimate_loss.values,cap)
        if offset=="premium":
            pr=prem_rate(d); prm_o=prem_rate(other[mo]); alpha=best_alpha(pr,e,d.ultimate_loss.values)
            rel=pr**alpha; rel_o=prm_o**alpha; info[cov+"_alpha"]=alpha
        else:
            rel=np.ones(len(d)); rel_o=np.ones(mo.sum())
        k=d.ultimate_loss.sum()/(e*rel).sum(); base=k*rel; base_o=k*rel_o
        eo=other.earned_exposure_years.values[mo]
        folds=list(GroupKFold(3).split(A,groups=d.policy_id.values))
        base_prm=dict(verbose=-1,bagging_fraction=0.8,bagging_freq=1,seed=seed,num_threads=1,max_bin=63,feature_fraction=0.7,learning_rate=0.02,
                      cat_smooth=200,cat_l2=100,min_data_per_group=300,max_cat_threshold=16)
        mc=mono(list(A.columns),monotone)
        if mc: base_prm["monotone_constraints"]=mc
        if kind=="tweedie":
            ds=lgb.Dataset(A,label=y,init_score=np.log(e*base),free_raw_data=False)
            best=None
            for g in GRIDS:
                prm=dict(objective="tweedie",tweedie_variance_power=P,**base_prm,**g)
                if cov in("COMP","COLL"): prm["min_child_samples"]=max(80,g["min_child_samples"]//3)
                cv=lgb.cv(prm,ds,num_boost_round=800,folds=folds,callbacks=[lgb.early_stopping(100,verbose=False)],stratified=False)
                kk=[x for x in cv if x.endswith("-mean")][0]; sc=min(cv[kk]); nb=int(np.argmin(cv[kk])+1)
                if best is None or sc<best[0]: best=(sc,nb,prm)
            m=lgb.train(best[2],ds,num_boost_round=best[1]); pred[mo]=np.exp(m.predict(B,raw_score=True))*base_o; info[cov]=(round(best[0],3),best[1])
        else:  # frequency x severity
            cnt=(d.ultimate_loss.values>0).astype(float)
            fbase=cnt.sum()/(e*rel).sum(); fb=np.log(e*fbase*rel)
            dsf=lgb.Dataset(A,label=cnt,init_score=fb,free_raw_data=False); bestf=None
            for g in GRIDS:
                prm=dict(objective="poisson",**base_prm,**g)
                if cov in("COMP","COLL"): prm["min_child_samples"]=max(80,g["min_child_samples"]//3)
                cv=lgb.cv(prm,dsf,num_boost_round=800,folds=folds,callbacks=[lgb.early_stopping(100,verbose=False)],stratified=False)
                kk=[x for x in cv if x.endswith("-mean")][0]; sc=min(cv[kk]); nb=int(np.argmin(cv[kk])+1)
                if bestf is None or sc<bestf[0]: bestf=(sc,nb,prm)
            mf=lgb.train(bestf[2],dsf,num_boost_round=bestf[1])
            freq=np.exp(mf.predict(B,raw_score=True))*fbase*rel_o          # claims per exposure-year
            pos=cnt>0; sev_mean=y[pos].mean()
            sprm=dict(objective="gamma",**{**base_prm,"feature_fraction":0.8,"learning_rate":0.03},num_leaves=3,min_child_samples=60,lambda_l2=300)
            dss=lgb.Dataset(A[pos],label=y[pos],init_score=np.full(pos.sum(),np.log(sev_mean)),free_raw_data=False)
            scv=lgb.cv(sprm,dss,num_boost_round=300,folds=list(GroupKFold(3).split(A[pos],groups=d.policy_id.values[pos])),callbacks=[lgb.early_stopping(40,verbose=False)],stratified=False)
            kk=[x for x in scv if x.endswith("-mean")][0]; nbs=int(np.argmin(scv[kk])+1)
            ms=lgb.train(sprm,dss,num_boost_round=nbs); sev=np.exp(ms.predict(B,raw_score=True))*sev_mean
            pred[mo]=freq*sev; info[cov]=(round(bestf[0],4),bestf[1],nbs)
    return pred,info
