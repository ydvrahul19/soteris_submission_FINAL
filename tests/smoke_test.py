"""python tests/smoke_test.py data/assessment_train.csv  -- checks the scoring contract on a sample, incl. a quote-time-only schema."""
import subprocess, sys, os, numpy as np, pandas as pd
src=sys.argv[1]; root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df=pd.read_csv(src,dtype={"row_id":str}).sample(3000,random_state=3); LEAK=["earned_exposure_years","earned_premium","incurred_loss","ultimate_loss"]
def run(d,name,extra=()):
    d.to_csv(f"/tmp/{name}_in.csv",index=False); subprocess.run([sys.executable,os.path.join(root,"score.py"),"--input",f"/tmp/{name}_in.csv","--output",f"/tmp/{name}_out.csv",*extra],check=True)
    o=pd.read_csv(f"/tmp/{name}_out.csv",dtype={"row_id":str}); assert list(o.columns)==["row_id","prediction"],o.columns
    assert len(o)==len(d) and (o.row_id.values==d.row_id.values).all(); assert np.isfinite(o.prediction).all() and (o.prediction>=0).all(); return o
a=run(df,"full"); b=run(df.drop(columns=LEAK),"quote_time")                    # holdout will not have outcome / earning fields
assert np.allclose(a.prediction,b.prediction),"predictions must not depend on outcome/earning fields"
c=run(df.drop(columns=LEAK+["written_premium_per_year"]),"no_premium")        # fallback model
d=df.drop(columns=LEAK).copy(); d.loc[d.index[:50],"vehicle_make"]="UNSEEN_MAKE"; d.loc[d.index[50:100],"coverage_name"]="XYZ"; d.loc[d.index[100:150],"driver_age"]=np.nan
run(d,"messy")                                                                  # unseen levels / unknown coverage / missing values
# regression tests: rows with a missing premium must get a sensible (no-premium model) rate, and ids must round-trip as text
f=df.drop(columns=LEAK).copy(); f["row_id"]="000"+f.row_id.str[-5:]; f.loc[f.index[:300],"written_premium_per_year"]=np.nan
g=run(f,"nan_premium"); assert (g.row_id.values==f.row_id.values).all(), "row_id must keep leading zeros"
base=g.prediction.values[300:].mean(); assert g.prediction.values[:300].mean()>0.3*base, "missing-premium rows must not collapse to a placeholder rate"
e=run(df.drop(columns=LEAK),"expected",["--mode","expected_loss"])
print("ALL SMOKE TESTS PASSED | mean annual prediction by coverage:\n",a.assign(cov=df.coverage_name.values).groupby("cov").prediction.mean().round(1).to_dict())
