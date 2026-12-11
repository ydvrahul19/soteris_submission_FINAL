import sys, pickle, json, os, numpy as np, pandas as pd
sys.path.insert(0,"src")
from validation import *; from final_model import *
OUT="outputs/step4/"; os.makedirs(OUT,exist_ok=True); os.makedirs("models",exist_ok=True)
CUT=pd.Timestamp("2023-10-01")
df=add_dates(pd.read_csv("data/assessment_train.csv")); df["ultimate_loss"]=df.ultimate_loss.clip(lower=0)
mat=mature_mask(df,6); tr=df[(df.policy_start_date<CUT)&(df.slice_start<CUT)&mat]; va=df[(df.policy_start_date>=CUT)&mat]
res={}; preds={}
def ev(n,p):
    m=metrics(va,p); res[n]=m
    for c in COVS: k=(va.coverage_name==c).values; res[n]["gini_"+c]=metrics(va[k],p[k])["policy_gini"]
    preds[n]=p; print(n,{k:round(v,3) for k,v in m.items()},flush=True)
ev("incumbent_premium",va.written_premium_per_year.values)
# --- experiment on validation split: fit on tr only
V3=fit_variant(tr,True,tree_covs=("BI","PD","COMP","COLL")); p=raw_rate(V3,va,True); ev("C_all_trees_raw",p)
V=fit_variant(tr,True,tree_covs=("BI","PD"));  ev("C1_trees_BI_PD_fallback_COMP_COLL_raw",raw_rate(V,va,True))
calibrate(V,tr,True,cap_q=1.0,recent_start=None); ev("C2_+scalar_all_train",predict(V,va,True))
calibrate(V,tr,True,cap_q=1.0,recent_start=pd.Timestamp("2022-10-01")); ev("C3_+scalar_last12m_of_train",predict(V,va,True))
calibrate(V,tr,True,cap_q=0.99,recent_start=pd.Timestamp("2022-10-01")); ev("C4_+scalar_last12m+cap_p99",predict(V,va,True))
calibrate(V,tr,True,cap_q=0.995,recent_start=pd.Timestamp("2022-10-01")); ev("C5_+scalar_last12m+cap_p995",predict(V,va,True))
Vn=fit_variant(tr,False); calibrate(Vn,tr,False,cap_q=0.99,recent_start=pd.Timestamp("2022-10-01")); ev("N_noprem_backup",predict(Vn,va,False))
M=pd.DataFrame(res).T; M.to_csv(OUT+"validation_metrics.csv"); pd.set_option("display.width",250); print(M.round(3).to_string())
for n in ["C3_+scalar_last12m_of_train","C4_+scalar_last12m+cap_p99"]:
    d=decile_table(policy_level(va,preds[n])); d.to_csv(OUT+f"decile_{n[:2]}.csv"); print(n); print(d[["pol","pred_lc","act_lc","AE"]].round(2).T.to_string())
np.save(OUT+"val_preds.npy",preds,allow_pickle=True)
