"""Refit the chosen model on ALL mature training data and save models/model.pkl."""
import sys, pickle, json, numpy as np, pandas as pd
sys.path.insert(0,"src")
from validation import add_dates, mature_mask, VAL_DATE
from final_model import fit_variant, calibrate
data=sys.argv[1] if len(sys.argv)>1 else "data/assessment_train.csv"
df=add_dates(pd.read_csv(data)); df["ultimate_loss"]=df.ultimate_loss.clip(lower=0)
m=df[mature_mask(df,6)]; recent=VAL_DATE-pd.Timedelta(days=30.4*6)-pd.Timedelta(days=365)   # last 12 months of mature slices
print("rows",len(m),"policies",m.policy_id.nunique(),"recent window starts",recent.date())
Vp=fit_variant(m,True,tree_covs=("BI","PD")); calibrate(Vp,m,True,cap_q=0.995,recent_start=recent)
Vn=fit_variant(m,False,tree_covs=("BI","PD")); calibrate(Vn,m,False,cap_q=0.995,recent_start=recent)
pickle.dump({"premium":Vp,"noprem":Vn,"meta":{"target":"annual ultimate loss cost per exposure-year","valuation_date":str(VAL_DATE)}},open("models/model.pkl","wb"))
summ={n:{c:{k:(round(float(v),4) if not isinstance(v,(list,type(None))) and k!="booster" else None) for k,v in M.items() if k not in("booster","cols")} for c,M in V["cov"].items()} for n,V in [("premium",Vp),("noprem",Vn)]}
json.dump(summ,open("outputs/step4/final_model_summary.json","w"),indent=1,default=str); print(json.dumps(summ["premium"],indent=1))
