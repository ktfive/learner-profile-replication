"""Study 2 (KU Leuven): statistics reported in Section 6 and Table 10. Run after prep_kul.py and stage1-4 with OUT_DIR set
to the Study 2 results folder. Writes results_kul.json."""
import pickle, os, glob, json, numpy as np, pandas as pd
from config import out
F = pickle.load(open(out("features.pkl"), "rb"))["cohorts"]
C = pd.read_pickle(out("s3_consec.pkl")); FW = pd.read_pickle(out("s3_forward.pkl")); REF = pd.read_pickle(out("s4_reference.pkl"))
S2 = {}
for f in glob.glob(out("s2_*.pkl")):
    _, m, p = os.path.basename(f)[:-4].split("_"); S2[(m, p)] = pickle.load(open(f, "rb"))
st = C.apply(lambda r: S2[r.src][(r.W, r.zeta, r.phi, "rank" if r.tau == "rank" else "z", r.algo, r.ks)], axis=1)
C["S_seed"] = [a for a, b in st]; C["S_boot"] = [b for a, b in st]; C["D"] = C.S_boot - C.R
for d in (C, REF): d["src_s"] = d.src.astype(str); d["tgt_s"] = d.tgt.astype(str)
C = C.merge(REF.drop(columns=["src", "tgt"]), on=["src_s", "tgt_s", "W", "zeta", "phi", "tau", "algo", "kappa"], how="left")
C["Delta"] = C.R - C.Rref_mean; C["distinct"] = C.R > C.Rref_max
C["pipe"] = C[["phi", "tau", "algo", "kappa", "W", "zeta"]].astype(str).agg("|".join, axis=1)
C["pair"] = C.src.apply(lambda s: s[0] + " " + s[1]) + " → " + C.tgt.apply(lambda t: t[1])
def ncr(r):
    c = F[r.tgt]; m = np.ones(len(c["ids"]), bool) if r.zeta == "retain" else ~c[r.W]["inactive"]
    return (c["info"].final_result.values[m] == "Fail").mean()
C["ncr"] = C.apply(ncr, axis=1); C["missed"] = C.rec_C - C.rec_P
q = lambda x: f"{np.nanmedian(x):.2f} ({np.nanpercentile(x, 25):.2f}–{np.nanpercentile(x, 75):.2f})"
R = {"rows": len(C), "missing_ref": int(C.Rref_mean.isna().sum())}
R["cohorts"] = [(k[0], k[1], F[k]["day0"], len(F[k]["ids"]), round(100 * F[k][28]["inactive"].mean(), 1),
                 round(100 * (F[k]["info"].final_result == "Fail").mean(), 1)) for k in sorted(F)]
R["N_total"] = int(sum(len(F[k]["ids"]) for k in F))
R["overall"] = dict(S_seed=q(C.S_seed), S_boot=q(C.S_boot), R=q(C.R), PS=q(C.PS), IGP_min=q(C.IGP_min), D=q(C.D))
R["D_pos"] = round(100 * (C.D > 0).mean(), 1); R["R_below65"] = round(100 * (C.R < .65).mean(), 1)
R["stable_poor"] = round(100 * ((C.S_boot >= .8) & (C.R < .65)).mean(), 1); R["PS08"] = round(100 * (C.PS >= .8).mean(), 1)
R["corr_boot_R"] = round(C[["S_boot", "R"]].corr(method="spearman").iloc[0, 1], 2)
R["by_phi"] = {p: dict(S_boot=round(d.S_boot.median(), 2), R=round(d.R.median(), 2)) for p, d in C.groupby("phi")}
R["by_k2"] = {str(k): dict(R=round(d.R.median(), 2), S_boot=round(d.S_boot.median(), 2), below65=round(100 * (d.R < .65).mean(), 1),
                           distinct=round(100 * d.distinct.mean(), 1), n=len(d)) for k, d in C.groupby(C.ks == 2)}
R["k_sil"] = C[C.kappa == "sil"].ks.value_counts(normalize=True).round(3).sort_index().to_dict()
R["k_ps"] = C[C.kappa == "ps"].ks.value_counts(normalize=True).round(3).sort_index().to_dict()
R["by_algo_R"] = C.groupby("algo").R.median().round(2).to_dict(); R["by_kappa_R"] = C.groupby("kappa").R.median().round(2).to_dict()
R["by_tau_R"] = C.groupby("tau").R.median().round(2).to_dict(); R["by_W_R"] = C.groupby("W").R.median().round(2).to_dict()
R["fixed4_R"] = round(C[C.kappa == "fixed4"].R.median(), 2)
R["Rref_med"] = round(C.Rref_mean.median(), 2); R["Delta_med"] = q(C.Delta); R["distinct_pct"] = round(100 * C.distinct.mean(), 1)
R["R_forward"] = round(FW.R.median(), 2)
# partial eta^2 (type II, main effects) with the pair of cohorts as the context factor
def sse(X, y): b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; return r @ r
facs = ["phi", "tau", "algo", "kappa", "W", "zeta", "pair"]; blocks = {}; cols = [np.ones(len(C))]
for f in facs:
    dm = pd.get_dummies(C[f].astype(str), drop_first=True).astype(float)
    blocks[f] = list(range(len(cols), len(cols) + dm.shape[1])); cols += [dm[c].values for c in dm]
X = np.column_stack(cols); y = C.R.values; full = sse(X, y)
R["eta2"] = {f: round((sse(X[:, [i for i in range(X.shape[1]) if i not in ix]], y) - full) /
                      (sse(X[:, [i for i in range(X.shape[1]) if i not in ix]], y)), 3) for f, ix in blocks.items()}
# criterion and decision value
R["AUC_cont"] = round(C.AUC_cont.median(), 2); R["AUC_prof"] = round(C.AUC_prof.median(), 2)
R["rho"] = q(C.rho); R["V"] = round(C.V.median(), 2)
R["recP"] = round(100 * C.rec_P.median(), 1); R["recC"] = round(100 * C.rec_C.median(), 1); R["recV"] = round(100 * C.rec_V.median(), 1)
R["P_lt_C"] = round(100 * (C.rec_P < C.rec_C).mean(), 1); R["P_lt_V"] = round(100 * (C.rec_P < C.rec_V).mean(), 1)
R["missed_pp"] = round(100 * C.missed.median(), 1)
R["per1000_C"] = round((C.missed * C.ncr * 1000).median(), 1); R["per1000_V"] = round(((C.rec_V - C.rec_P) * C.ncr * 1000).median(), 1)
R["corr_R_missed"] = round(C[["R", "missed"]].corr(method="spearman").iloc[0, 1], 2)
bud = {}
for tag, fn in [("10", "s3_consec_b10.pkl"), ("20", "s3_consec.pkl"), ("30", "s3_consec_b30.pkl")]:
    B = pd.read_pickle(out(fn))
    bud[tag] = dict(recP=round(100 * B.rec_P.median(), 1), recC=round(100 * B.rec_C.median(), 1), recV=round(100 * B.rec_V.median(), 1),
                    P_lt_C=round(100 * (B.rec_P < B.rec_C).mean(), 1), P_lt_V=round(100 * (B.rec_P < B.rec_V).mean(), 1))
R["budgets"] = bud
# per pair (Table 10)
t10 = []
for p, d in C.groupby("pair", sort=False):
    s, t = d.src.iloc[0], d.tgt.iloc[0]
    t10.append(dict(pair=p, n_s=len(F[s]["ids"]), n_t=len(F[t]["ids"]), S_boot=round(d.S_boot.median(), 2), R=round(d.R.median(), 2),
                    below65=round(100 * (d.R < .65).mean(), 1), Delta=round(d.Delta.median(), 2), distinct=round(100 * d.distinct.mean(), 1),
                    recP=round(100 * d.rec_P.median(), 1), recC=round(100 * d.rec_C.median(), 1), recV=round(100 * d.rec_V.median(), 1),
                    P_lt_C=round(100 * (d.rec_P < d.rec_C).mean(), 1), tau_anch=round(d[d.tau == "anchored"].R.median(), 2),
                    tau_z=round(d[d.tau == "z"].R.median(), 2)))
order = ["ACC 2018-19 → 2019-20", "ACC 2019-20 → 2020-21", "GE 2018-19 → 2019-20", "GE 2019-20 → 2020-21"]
R["t10"] = sorted(t10, key=lambda r: order.index(r["pair"]))
# prospective selection: select on the first pair of each course, evaluate on the second
sel = []
for m in ["ACC", "GE"]:
    dS = C[C.pair == f"{m} 2018-19 → 2019-20"]; dH = C[C.pair == f"{m} 2019-20 → 2020-21"].set_index("pipe")
    bR = dS.groupby("pipe").R.mean().idxmax(); bD = dS.groupby("pipe").rec_P.mean().idxmax(); bS = dH.S_boot.idxmax()
    conv = [p for p in dH.index if p.split("|")[1] == "z" and p.split("|")[2] == "kmeans" and p.split("|")[3] == "sil"]
    sel.append(dict(course=m, R_selR=dH.loc[bR, "R"], R_stab=dH.loc[bS, "R"], P_selD=dH.loc[bD, "rec_P"], P_selR=dH.loc[bR, "rec_P"],
                    P_stab=dH.loc[bS, "rec_P"], P_conv=dH.loc[conv, "rec_P"].median(), C_selD=dH.loc[bD, "rec_C"], V=dH.rec_V.iloc[0],
                    best_R=bR, best_D=bD, best_S=bS))
R["selection"] = pd.DataFrame(sel).round(3).to_dict("records")
C.to_pickle(out("C_final_kul.pkl")); json.dump(R, open(out("results_kul.json"), "w"), default=str, indent=1, ensure_ascii=False)
for k, v in R.items(): print(k, v)
