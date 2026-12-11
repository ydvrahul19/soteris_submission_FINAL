"""Quote-time feature engineering shared by training and scoring. Uses NO outcome or earning fields."""
import numpy as np, pandas as pd
COVS=["BI","PD","COMP","COLL"]
NUM=["vehicle_count","excess_driver_count","vehicle_age","vehicle_cost_new","driver_age_yrs","driver_months_licensed",
     "log_density","coverage_deductible","coverage_limit_1","coverage_limit_2","iso_s1","iso_s2","iso_s3","iso_s4","iso_diff","young_driver","cost_new_missing"]
CAT=["coverage_name","vehicle_make","vehicle_model","driver_marital","driver_license_status","producer_agency"]
def build(df, maps=None, min_count=1500):
    """maps: dict of level->kept sets learned on training data (None => learn)."""
    x=pd.DataFrame(index=df.index)
    for c in ["vehicle_count","excess_driver_count","vehicle_age","driver_months_licensed","coverage_deductible","coverage_limit_1","coverage_limit_2"]:
        x[c]=pd.to_numeric(df[c],errors="coerce")
    x["vehicle_cost_new"]=pd.to_numeric(df["vehicle_cost_new"],errors="coerce").clip(5000,120000)
    x["cost_new_missing"]=x.vehicle_cost_new.isna().astype(int)
    x["driver_age_yrs"]=df.driver_age/365.25
    x["young_driver"]=(x.driver_age_yrs<25).astype(int)
    x["log_density"]=np.log1p(df.zipcode_population_density.clip(lower=0))
    rs=df.vehicle_risk_scores.str.extract(r"vISO:(\d*):(\d*):(\d*):(\d*);")
    for i in range(4): x[f"iso_s{i+1}"]=pd.to_numeric(rs[i],errors="coerce")
    x["iso_diff"]=x.iso_s1-x.iso_s2
    x["coverage_name"]=df.coverage_name
    for c in ["vehicle_make","vehicle_model","driver_marital","driver_license_status"]:
        x[c]=df[c].fillna("MISSING").astype(str)
    x["producer_agency"]=df.producer_code.astype(str).str[:6]
    learn = maps is None; maps = {} if learn else maps
    for c in ["vehicle_make","vehicle_model","driver_marital","producer_agency"]:
        if learn: vc=x[c].value_counts(); maps[c]=set(vc[vc>=min_count].index)|{"MISSING"}
        x[c]=x[c].where(x[c].isin(maps[c]),"OTHER")
    if "written_premium_per_year" in df: x["written_premium_per_year"]=df.written_premium_per_year.clip(upper=3000)
    return x, maps
