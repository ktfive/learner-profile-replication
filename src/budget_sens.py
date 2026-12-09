"""Targeting results with 10%, 20% and 30% support budgets (run stage3.py consec with BUDGET=0.10 and 0.30 first)."""
import pandas as pd, numpy as np, pickle, json
from lib import cohort_mask
from config import out as outp
F = pickle.load(open(outp("features.pkl"),"rb"))["cohorts"]
def nc_rate(r):
    c = F[r.tgt]; m = cohort_mask(c, r.W, r.zeta)
    return c["info"].final_result.isin(["Fail","Withdrawn"]).values[m].mean()
out = {}
rng = np.random.default_rng(3)
for tag, fn in [("10", "s3_consec_b10.pkl"), ("20", "s3_consec.pkl"), ("30", "s3_consec_b30.pkl")]:
    C = pd.read_pickle(outp(fn))
    C["ncr"] = C.apply(nc_rate, axis=1)
    mods = sorted(C.module.unique()); miss = (C.rec_C - C.rec_P).values
    by = {m: miss[(C.module == m).values] for m in mods}
    boots = [np.median(np.concatenate([by[m] for m in rng.choice(mods, len(mods))])) for _ in range(2000)]
    row = dict(recP=100*C.rec_P.median(), recC=100*C.rec_C.median(), recV=100*C.rec_V.median(),
               recPV=100*C.rec_PV.median(), recPC=100*C.rec_PC.median(), recB=100*C.rec_B.median(),
               PC_lt_C=100*(C.rec_PC < C.rec_C).mean(), PV_lt_V=100*(C.rec_PV < C.rec_V).mean(),
               P_lt_C=100*(C.rec_P < C.rec_C).mean(), P_lt_V=100*(C.rec_P < C.rec_V).mean(),
               miss_pp=100*np.median(miss), miss_ci=list(100*np.percentile(boots, [2.5, 97.5])),
               per1000=((C.rec_C - C.rec_P)*C.ncr*1000).median())
    for g in ["disability","deprived","age35plus","female"]:
        row[f"gapP_{g}"] = 100*(C[f"recP_{g}"]-C[f"recP_not_{g}"]).median(); row[f"gapC_{g}"] = 100*(C[f"recC_{g}"]-C[f"recC_not_{g}"]).median()
    out[tag] = {k: (round(v, 1) if not isinstance(v, list) else [round(x, 1) for x in v]) for k, v in row.items()}
for k, v in out.items(): print(k, v)
json.dump(out, open(outp("budget_sensitivity.json"), "w"), indent=1)
