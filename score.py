#!/usr/bin/env python3
"""Score a CSV with the same quote-time schema and write exactly: row_id,prediction (one row per input row, same order).
prediction = expected ULTIMATE loss cost per exposure-YEAR (annual rate), finite and >= 0.
Usage: python score.py --input data.csv --output predictions.csv [--model models/model.pkl] [--mode annual|expected_loss]
 --mode expected_loss multiplies by earned_exposure_years when that column exists (loss over the row's exposure instead of annual)."""
import argparse, os, pickle, sys, numpy as np, pandas as pd
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"src"))
from final_model import predict
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--output",required=True)
    ap.add_argument("--model",default=os.path.join(os.path.dirname(os.path.abspath(__file__)),"models","model.pkl")); ap.add_argument("--mode",default="annual",choices=["annual","expected_loss"])
    a=ap.parse_args(); df=pd.read_csv(a.input,dtype={"row_id":str}); B=pickle.load(open(a.model,"rb"))   # row_id kept as text (no id mangling)
    prem=pd.to_numeric(df["written_premium_per_year"],errors="coerce") if "written_premium_per_year" in df else pd.Series(np.nan,index=df.index)
    use_prem=bool(prem.notna().mean()>0.5)
    if use_prem:
        p=predict(B["premium"],df,True); miss=prem.isna().values
        if miss.any(): p[miss]=predict(B["noprem"],df[miss],False)     # rows with no premium use the no-premium model, not a placeholder rate
    else: p=predict(B["noprem"],df,False)
    if a.mode=="expected_loss" and "earned_exposure_years" in df: p=p*pd.to_numeric(df.earned_exposure_years,errors="coerce").fillna(0).values
    p=np.nan_to_num(p,nan=0.0,posinf=0.0,neginf=0.0).clip(min=0)
    pd.DataFrame({"row_id":df["row_id"].values,"prediction":p}).to_csv(a.output,index=False,float_format="%.6f")
    print(f"scored {len(df)} rows with {'premium' if use_prem else 'no-premium'} model -> {a.output}")
if __name__=="__main__": main()
