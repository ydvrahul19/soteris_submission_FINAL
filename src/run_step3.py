import sys, json, time, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"src")
from validation import *; from modeling import *
OUT="outputs/step3/"; os.makedirs(OUT,exist_ok=True)
CUT=pd.Timestamp("2023-10-01")
df=add_dates(pd.read_csv("data/assessment_train.csv")); df["ultimate_loss"]=df.ultimate_loss.clip(lower=0)
mat=mature_mask(df,6); tr=df[(df.policy_start_date<CUT)&(df.slice_start<CUT)&mat]; va=df[(df.policy_start_date>=CUT)&mat]
assert set(tr.policy_id).isdisjoint(va.policy_id)
preds={"0_incumbent_premium":va.written_premium_per_year.values}; res={}; infos={}
CONF={"A_pc_tweedie":dict(kind="tweedie",offset="base"),
      "B_pc_tweedie_prem_feature":dict(kind="tweedie",offset="base",prem_feature=True),
      "C_pc_tweedie_prem_offset":dict(kind="tweedie",offset="premium"),
      "H_pc_tweedie_prem_offset_plus_feature":dict(kind="tweedie",offset="premium",prem_feature=True),
      "D_pc_tweedie_prem_offset_slim_mono":dict(kind="tweedie",offset="premium",drop=("vehicle_model","producer_agency"),monotone=True),
      "E_pc_tweedie_base_slim_mono":dict(kind="tweedie",offset="base",drop=("vehicle_model","producer_agency"),monotone=True),
      "F_pc_freqsev_prem_offset":dict(kind="freqsev",offset="premium"),
      "G_pc_freqsev_base":dict(kind="freqsev",offset="base")}
for n,c in CONF.items():
    t=time.time(); p,info=fit_predict(tr,va,**c); preds[n]=p; infos[n]=info; print(n,info,round(time.time()-t),"s",flush=True)
    res[n]=metrics(va,p)
res["0_incumbent_premium"]=metrics(va,preds["0_incumbent_premium"])
# paired bootstrap on policy-level Gini
pl={n:policy_level(va,p) for n,p in preds.items()}; idx=pl["0_incumbent_premium"].index
rate={n:(x.pred_loss/x.expo).values for n,x in pl.items()}; a=pl["0_incumbent_premium"].act.values; e=pl["0_incumbent_premium"].expo.values
rng=np.random.default_rng(1); B=300; draws=[rng.integers(0,len(a),len(a)) for _ in range(B)]
G={n:np.array([gini(a[i],r[i],e[i]) for i in draws]) for n,r in rate.items()}
for n in preds:
    res[n]["policy_gini_ci_lo"],res[n]["policy_gini_ci_hi"]=np.percentile(G[n],[2.5,97.5])
    d=G[n]-G["0_incumbent_premium"]; res[n]["gini_diff_vs_incumbent"]=d.mean(); res[n]["P(better than incumbent)"]=(d>0).mean()
    d2=G[n]-G["A_pc_tweedie"]; res[n]["P(better than A)"]=(d2>0).mean()
M=pd.DataFrame(res).T; M.to_csv(OUT+"metrics.csv"); pd.set_option("display.width",250); print(M.round(4).to_string())
# per-coverage gini for all models
pc={}
for n,p in preds.items():
    pc[n]={cov:metrics(va[(va.coverage_name==cov).values],p[(va.coverage_name==cov).values])["policy_gini"] for cov in COVS}
pd.DataFrame(pc).T.round(3).to_csv(OUT+"gini_by_coverage.csv"); print(pd.DataFrame(pc).T.round(3))
# blend of best model and premium (rank average) to test complementarity
best=M.drop("0_incumbent_premium")["policy_gini"].idxmax(); print("best by policy gini:",best)
np.save(OUT+"val_preds.npy",{k:v for k,v in preds.items()},allow_pickle=True)
dt=decile_table(policy_level(va,preds[best])); dt.to_csv(OUT+"decile_best.csv"); print(dt[["pol","pred_lc","act_lc","AE","actual_LR"]].round(2))
fig,ax=plt.subplots(figsize=(7,4.5))
for n in ["0_incumbent_premium",best,"A_pc_tweedie"]:
    t=decile_table(policy_level(va,preds[n])); ax.plot(t.index+1,t.act_lc,marker="o",label=n)
ax.legend(); ax.set_title("Actual loss cost by predicted decile (validation, policy level)"); plt.tight_layout(); plt.savefig(OUT+"lift.png",dpi=110)
json.dump({k:{c:(list(map(float,v)) if hasattr(v,"__iter__") else float(v)) for c,v in i.items()} for k,i in infos.items()},open(OUT+"cv_info.json","w"))
