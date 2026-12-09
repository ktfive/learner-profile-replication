import pickle, os, numpy as np, pandas as pd, json, glob
from lib import choose_k, cohort_mask
from config import out
F = pickle.load(open(out("features.pkl"),"rb"))["cohorts"]
C = pd.read_pickle(out("s3_consec.pkl")); FW = pd.read_pickle(out("s3_forward.pkl")); CR = pd.read_pickle(out("s3_cross.pkl"))
REF = pd.read_pickle(out("s4_reference.pkl"))
S2 = {}
for f in glob.glob(out("s2_*.pkl")):
    _, m, p = os.path.basename(f)[:-4].split("_"); S2[(m, p)] = pickle.load(open(f, "rb"))
def stab(r):
    tsrc = "rank" if r.tau == "rank" else "z"
    return S2[r.src][(r.W, r.zeta, r.phi, tsrc, r.algo, r.ks)]
st = C.apply(stab, axis=1)
C["S_seed"] = [a[0] for a in st]; C["S_boot"] = [a[1] for a in st]; C["S_bootA"] = [a[2] for a in st]
C["D"] = C.S_boot - C.R             # conventional: bootstrap Jaccard minus cross-cohort ARI
C["D_half"] = C.R_half - C.R        # same scale and same procedure: split-half ARI minus cross-cohort ARI
C["D_bootA"] = C.S_bootA - C.R      # same scale: bootstrap ARI minus cross-cohort ARI
key = ["src","tgt","W","zeta","phi","tau","algo","kappa"]
for d in (C, REF):
    d["src_s"] = d.src.astype(str); d["tgt_s"] = d.tgt.astype(str)
C = C.merge(REF.drop(columns=["src","tgt"]), on=["src_s","tgt_s","W","zeta","phi","tau","algo","kappa"], how="left")
# Monte Carlo test against each structureless reference: p = (1 + #{R_ref >= R}) / (Q + 1)
QG = int(os.environ.get("Q_GAUSS", "20"))
C["Rref_vals"] = [np.asarray(v)[:QG] for v in C.Rref_vals]
C["Rref_mean"] = [float(np.mean(v)) for v in C.Rref_vals]; C["Rref_max"] = [float(np.max(v)) for v in C.Rref_vals]
C["Rcop_mean"] = [float(np.mean(v)) for v in C.Rcop_vals]
C["p_g"] = [(1 + int((v >= r).sum())) / (len(v) + 1) for v, r in zip(C.Rref_vals, C.R)]
C["p_c"] = [(1 + int((v >= r).sum())) / (len(v) + 1) for v, r in zip(C.Rcop_vals, C.R)]
Q_REF = {"gauss": QG, "copula": int(len(C.Rcop_vals.iloc[0]))}; C = C.drop(columns=["Rref_vals", "Rcop_vals"])
C["Delta"] = C.R - C.Rref_mean; C["Delta_c"] = C.R - C.Rcop_mean
C["distinct"] = C.p_g < .05; C["distinct_c"] = C.p_c < .05
C["pipe"] = C[["phi","tau","algo","kappa","W","zeta"]].astype(str).agg("|".join, axis=1)
print("rows", len(C), "missing ref", C.Rref_mean.isna().sum())
q = lambda x: f"{np.nanmedian(x):.2f} ({np.nanpercentile(x,25):.2f}–{np.nanpercentile(x,75):.2f})"
rng = np.random.default_rng(1)
mods = sorted(C.module.unique())
def cboot(col, fn=np.nanmedian, n=2000, df=None):
    df = C if df is None else df
    vals = []
    by = {m: df[df.module == m][col].values for m in mods}
    for _ in range(n):
        smp = rng.choice(mods, len(mods), replace=True)
        vals.append(fn(np.concatenate([by[m] for m in smp])))
    return np.percentile(vals, [2.5, 97.5])
R = {}
# Table 2
t2 = []
for m in mods:
    ks = sorted([k for k in F if k[0] == m], key=lambda k: (k[1][:4], k[1][4]))
    n = sum(len(F[k]["ids"]) for k in ks)
    e28 = np.concatenate([F[k][28]["enrolled"] for k in ks]); e56 = np.concatenate([F[k][56]["enrolled"] for k in ks])
    ina = np.concatenate([F[k][28]["inactive"][F[k][28]["enrolled"]] for k in ks]).mean() * 100
    nc = np.concatenate([F[k]["info"].final_result.isin(["Fail","Withdrawn"]).values[F[k][28]["enrolled"]] for k in ks]).mean() * 100
    t2.append((m, ", ".join(k[1] for k in ks), n, round(100 * (~e28).mean(), 1), round(100 * (~e56).mean(), 1), round(ina, 1), round(nc, 1)))
R["t2"] = t2; R["N_total"] = int(sum(r[2] for r in t2))
allk = list(F.keys())
R["inactive_all"] = round(100*np.concatenate([F[k][28]["inactive"][F[k][28]["enrolled"]] for k in allk]).mean(), 1)
R["noncomp_all"] = round(100*np.concatenate([F[k]["info"].final_result.isin(["Fail","Withdrawn"]).values[F[k][28]["enrolled"]] for k in allk]).mean(), 1)
R["noncomp_registered"] = round(100*np.concatenate([F[k]["info"].final_result.isin(["Fail","Withdrawn"]).values for k in allk]).mean(), 1)
for W in (28, 56):
    e = np.concatenate([F[k][W]["enrolled"] for k in allk]); R[f"enrolled_{W}"] = int(e.sum()); R[f"withdrawn_{W}_pct"] = round(100 * (~e).mean(), 1)
    nc = np.concatenate([F[k]["info"].final_result.isin(["Fail","Withdrawn"]).values for k in allk])
    R[f"withdrawn_{W}_share_of_noncomp"] = round(100 * ((~e) & nc).sum() / nc.sum(), 1)
print("T2", t2, R["N_total"], R["inactive_all"], R["noncomp_all"])
# Table 3
t3 = []
for name, df in [("Activity mix", C[C.phi=="A"]), ("Engagement indicators", C[C.phi=="E"]), ("Weekly trajectory", C[C.phi=="T"]), ("All pipelines", C)]:
    t3.append((name, q(df.S_seed), q(df.S_boot), q(df.S_bootA), q(df.R_half), q(df.R), q(df.PS), q(df.IGP_min), q(df.D_half)))
R["t3"] = t3
for r in t3: print(r)
R["D_pos"] = round(100*(C.D > 0).mean(), 1); R["PS08"] = round(100*(C.PS >= 0.8).mean(), 1)
R["R_ci"] = cboot("R").round(2).tolist(); R["D_ci"] = cboot("D").round(2).tolist()
R["R_below65"] = round(100*(C.R < .65).mean(), 1); R["Sboot_above80"] = round(100*(C.S_boot >= .8).mean(),1)
R["both"] = round(100*((C.S_boot >= .8) & (C.R < .65)).mean(), 1)
R["seed_med"] = round(np.nanmedian(C.S_seed), 2); R["boot_med"] = round(np.nanmedian(C.S_boot), 2); R["R_med"] = round(np.nanmedian(C.R), 2)
R["corr_boot_R"] = round(C[["S_boot","R"]].corr(method="spearman").iloc[0,1], 2)
R["corr_half_R"] = round(C[["R_half","R"]].corr(method="spearman").iloc[0,1], 2)
R["half_med"] = round(C.R_half.median(), 2); R["bootA_med"] = round(C.S_bootA.median(), 2)
R["Dhalf_med"] = round(C.D_half.median(), 2); R["Dhalf_pos"] = round(100*(C.D_half > 0).mean(), 1)
R["Dhalf_ci"] = cboot("D_half").round(2).tolist(); R["DbootA_med"] = round(C.D_bootA.median(), 2); R["DbootA_pos"] = round(100*(C.D_bootA > 0).mean(), 1)
R["half_poor"] = round(100*((C.R_half >= .8) & (C.R < .65)).mean(), 1)
R["Q_ref"] = Q_REF
print({k: R[k] for k in ["D_pos","PS08","R_ci","D_ci","R_below65","Sboot_above80","both","seed_med","boot_med","R_med","corr_boot_R",
                          "corr_half_R","half_med","bootA_med","Dhalf_med","Dhalf_pos","Dhalf_ci","DbootA_med","DbootA_pos","half_poor"]})
# sensitivity
R["R_forward"] = round(np.nanmedian(FW.R), 2); R["R_cross"] = round(np.nanmedian(CR.R), 2)
C["same_season"] = C.src.apply(lambda x: x[1][4]) == C.tgt.apply(lambda x: x[1][4])
R["R_same_season"] = round(np.nanmedian(C[C.same_season].R), 2); R["R_diff_season"] = round(np.nanmedian(C[~C.same_season].R), 2)
print("sens forward", R["R_forward"], "cross", R["R_cross"], "same season", R["R_same_season"], "diff", R["R_diff_season"])
# Table 4
t4 = []
for phi, pn in [("A","Activity mix"),("E","Engagement indicators"),("T","Weekly trajectory")]:
    for z, zn in [("retain","Retained"),("exclude","Excluded")]:
        d = C[(C.phi==phi)&(C.zeta==z)]
        t4.append((pn, zn, f"{d.R.median():.2f}", f"{d.Rref_mean.median():.2f}", f"{d.Delta.median():.2f}", f"{100*d.distinct.mean():.1f}",
                   f"{d.Rcop_mean.median():.2f}", f"{d.Delta_c.median():.2f}", f"{100*d.distinct_c.mean():.1f}"))
R["t4"] = t4
for r in t4: print(r)
R["Rref_med"] = round(C.Rref_mean.median(), 2); R["Delta_med"] = round(C.Delta.median(), 2); R["distinct_pct"] = round(100*C.distinct.mean(), 1)
R["distinct_retain"] = round(100*C[C.zeta=="retain"].distinct.mean(),1); R["distinct_exclude"] = round(100*C[C.zeta=="exclude"].distinct.mean(),1)
R["Delta_ci"] = cboot("Delta").round(2).tolist()
R["Rcop_med"] = round(C.Rcop_mean.median(), 2); R["Deltac_med"] = round(C.Delta_c.median(), 2); R["Deltac_ci"] = cboot("Delta_c").round(2).tolist()
R["distinctc_pct"] = round(100*C.distinct_c.mean(), 1); R["distinct_both"] = round(100*(C.distinct & C.distinct_c).mean(), 1)
R["Deltac_iqr"] = [round(C.Delta_c.quantile(.25), 2), round(C.Delta_c.quantile(.75), 2)]
R["distinctc_by_k2"] = C.groupby(C.ks == 2).distinct_c.mean().round(3).to_dict()
print({k: R[k] for k in ["Rref_med","Delta_med","distinct_pct","distinct_retain","distinct_exclude","Delta_ci","Rcop_med","Deltac_med","Deltac_ci","distinctc_pct","distinct_both","Deltac_iqr","distinctc_by_k2"]})
# Table 5: ANOVA type II partial eta^2
def design(df, factors, inter=None):
    cols = [np.ones(len(df))]; names = ["(i)"]; groups = {}
    for f in factors:
        dm = pd.get_dummies(df[f].astype(str), prefix=f, drop_first=True).astype(float)
        groups[f] = list(range(len(cols), len(cols) + dm.shape[1])); cols += [dm[c].values for c in dm]; names += list(dm.columns)
    if inter:
        a, b = inter
        da = pd.get_dummies(df[a].astype(str), drop_first=True).astype(float); db = pd.get_dummies(df[b].astype(str), drop_first=True).astype(float)
        idx = []
        for ca in da:
            for cb in db:
                idx.append(len(cols)); cols.append(da[ca].values * db[cb].values)
        groups[f"{a}x{b}"] = idx
    return np.column_stack(cols), groups
def sse(X, y): b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; return r @ r
facs = ["phi","tau","algo","kappa","W","zeta","module"]
X, G = design(C, facs, ("phi","zeta")); y = C.R.values
full = sse(X, y); t5 = []
for f, idx in G.items():
    keep = [i for i in range(X.shape[1]) if i not in idx]
    if f in ("phi","zeta"):  # type II: drop interaction too
        keep = [i for i in keep if i not in G["phixzeta"]]
        red = sse(X[:, keep], y); fullf = sse(X[:, [i for i in range(X.shape[1]) if i not in G["phixzeta"]]], y)
        ss = red - fullf
    else:
        ss = sse(X[:, keep], y) - full
    t5.append((f, len(idx), round(ss / (ss + full), 3)))
R["t5"] = t5; print(t5)
# Table 6 criterion and decision
t6 = []
for phi, pn in [("A","Activity mix"),("E","Engagement indicators"),("T","Weekly trajectory"),("all","All pipelines")]:
    d = C if phi == "all" else C[C.phi == phi]
    t6.append((pn, f"{d.AUC_cont.median():.2f}", f"{d.AUC_prof.median():.2f}", f"{d.AUC_both.median():.2f}", q(d.rho), f"{d.V.median():.2f}",
               f"{100*d.rec_P.median():.1f}", f"{100*d.rec_PV.median():.1f}", f"{100*d.rec_PC.median():.1f}", f"{100*d.rec_V.median():.1f}",
               f"{100*d.rec_C.median():.1f}", f"{100*d.rec_B.median():.1f}", f"{100*(d.rec_P < d.rec_C).mean():.1f}"))
R["t6"] = t6
for r in t6: print(r)
R["recV"] = round(100*C.rec_V.median(), 1); R["recP"] = round(100*C.rec_P.median(),1); R["recC"] = round(100*C.rec_C.median(),1)
R["rho_med"] = round(C.rho.median(), 2); R["P_lt_C"] = round(100*(C.rec_P < C.rec_C).mean(), 1)
C["missed"] = C.rec_C - C.rec_P
R["missed_ci"] = (100*cboot("missed")).round(1).tolist(); R["missed_med"] = round(100*C.missed.median(), 1)
# expected missed noncompleters per 1000 learners: (recC-recP)*noncomp
print("recV", R["recV"], "rho", R["rho_med"], "P<C", R["P_lt_C"], "missed", R["missed_med"], R["missed_ci"])
# hybrid rules and added value of profiles
R["recPV"] = round(100*C.rec_PV.median(), 1); R["recPC"] = round(100*C.rec_PC.median(), 1); R["recB"] = round(100*C.rec_B.median(), 1)
R["PV_lt_V"] = round(100*(C.rec_PV < C.rec_V).mean(), 1); R["PC_lt_C"] = round(100*(C.rec_PC < C.rec_C).mean(), 1)
R["PV_gt_P"] = round(100*(C.rec_PV > C.rec_P).mean(), 1); R["PC_gt_P"] = round(100*(C.rec_PC > C.rec_P).mean(), 1)
R["B_minus_C"] = round(100*(C.rec_B - C.rec_C).median(), 1); R["B_gt_C"] = round(100*(C.rec_B > C.rec_C).mean(), 1)
R["AUC_both"] = round(C.AUC_both.median(), 3); R["AUC_cont3"] = round(C.AUC_cont.median(), 3)
R["dAUC_both"] = round((C.AUC_both - C.AUC_cont).median(), 3); R["dAUC_both_iqr"] = [round((C.AUC_both - C.AUC_cont).quantile(q_), 3) for q_ in (.25, .75)]
R["PC_minus_C"] = round(100*(C.rec_C - C.rec_PC).median(), 1); R["PV_minus_V"] = round(100*(C.rec_V - C.rec_PV).median(), 1)
print({k: R[k] for k in ["recPV","recPC","recB","PV_lt_V","PC_lt_C","PV_gt_P","PC_gt_P","B_minus_C","B_gt_C","AUC_both","AUC_cont3","dAUC_both","dAUC_both_iqr","PC_minus_C","PV_minus_V"]})
# correlation of R with decision gap
R["corr_R_missed"] = round(C[["R","missed"]].corr(method="spearman").iloc[0,1], 2)
print("corr R vs missed", R["corr_R_missed"])
# Table 7 equity
t7 = []
for g, gn in [("disability","Declared disability"),("deprived","Most deprived areas (IMD 0–20%)"),("age35plus","Aged 35 or over"),("female","Female")]:
    gp = C[f"recP_{g}"] - C[f"recP_not_{g}"]; gc = C[f"recC_{g}"] - C[f"recC_not_{g}"]; gr = C[f"R_{g}"] - C[f"R_not_{g}"]
    t7.append((gn, f"{100*C[f'recP_{g}'].median():.1f}", f"{100*C[f'recP_not_{g}'].median():.1f}", f"{100*gp.median():+.1f}",
               f"{100*gc.median():+.1f}", f"{gr.median():+.2f}"))
R["t7"] = t7
for r in t7: print(r)
# prospective selection
sel = []
pipes = C["pipe"].unique()
for m in mods:
    pairs = C[C.module == m][["src_s","tgt_s"]].drop_duplicates().sort_values("src_s", key=lambda s: s.map(lambda x: (x[9:13], x[13])))
    pl = [tuple(r) for r in pairs.values]
    if len(pl) < 2: continue
    hold = pl[-1]; selp = pl[:-1]
    dS = C[(C.module == m) & (C.src_s.isin([p[0] for p in selp]))]
    dH = C[(C.module == m) & (C.src_s == hold[0])].set_index("pipe")
    best_R = dS.groupby("pipe").R.mean().idxmax()
    best_dec = dS.groupby("pipe").rec_P.mean().idxmax()
    best_stab = dH.S_boot.idxmax()
    conv = [p for p in pipes if p.split("|")[1] == "z" and p.split("|")[2] == "kmeans" and p.split("|")[3] == "sil"]
    sel.append(dict(module=m, hold=hold,
        R_pros=dH.loc[best_R, "R"], R_stab=dH.loc[best_stab, "R"], R_conv=dH.loc[conv, "R"].median(), R_all=dH.R.median(),
        P_pros=dH.loc[best_dec, "rec_P"], P_prosR=dH.loc[best_R, "rec_P"], P_stab=dH.loc[best_stab, "rec_P"], P_conv=dH.loc[conv, "rec_P"].median(),
        P_all=dH.rec_P.median(), C_all=dH.rec_C.median(), C_dec=dH.loc[best_dec, "rec_C"], best_R=best_R, best_dec=best_dec, best_stab=best_stab))
S = pd.DataFrame(sel); R["sel"] = S.drop(columns=["hold"]).round(3).to_dict("records")
print(S.drop(columns=["hold","best_R","best_dec","best_stab"]).round(3).to_string())
print(S[["module","best_R","best_dec","best_stab"]].to_string())
# best pipelines overall by median R
top = C.groupby("pipe").R.median().sort_values(ascending=False)
R["top5"] = [(p, round(v, 2)) for p, v in top.head(5).items()]; R["bottom5"] = [(p, round(v, 2)) for p, v in top.tail(5).items()]
R["pipe_med_range"] = (round(top.min(), 2), round(top.max(), 2))
print("top", R["top5"]); print("bottom", R["bottom5"])
# k choices
R["k_sil_dist"] = C[C.kappa=="sil"].ks.value_counts().sort_index().to_dict(); R["k_ps_dist"] = C[C.kappa=="ps"].ks.value_counts().sort_index().to_dict()
R["k_agree"] = round(100*(C.ks == C.kt).mean(), 1)
print("k sil", R["k_sil_dist"], "k ps", R["k_ps_dist"], "ks==kt", R["k_agree"])
C["k2"] = C.ks == 2
R["by_k"] = C.groupby("k2").agg(R=("R","median"), S_boot=("S_boot","median"), S_seed=("S_seed","median"), distinct=("distinct","mean"), rec_P=("rec_P","median")).round(3).to_dict()
R["by_kappa_R"] = C.groupby("kappa").R.median().round(3).to_dict(); R["by_algo_R"] = C.groupby("algo").R.median().round(3).to_dict()
R["by_module_R"] = C.groupby("module").R.median().round(3).to_dict()
k3 = C[C.ks >= 3]; R["k3_below65"] = round(100*(k3.R < .65).mean(), 1)
def nc_rate(r):
    c = F[r.tgt]; m = cohort_mask(c, r.W, r.zeta)
    return c["info"].final_result.isin(["Fail","Withdrawn"]).values[m].mean()
C["ncr"] = C.apply(nc_rate, axis=1)
R["missed_per1000_vs_C"] = round(((C.rec_C - C.rec_P) * C.ncr * 1000).median(), 1)
R["missed_per1000_vs_V"] = round(((C.rec_V - C.rec_P) * C.ncr * 1000).median(), 1)
R["P_lt_V"] = round(100*(C.rec_P < C.rec_V).mean(), 1)
for gname in ["disability","deprived","age35plus","female"]:
    R[f"below_rest_{gname}"] = round(100*((C[f"recP_{gname}"] - C[f"recP_not_{gname}"]) < 0).mean(), 1)
print({k: R[k] for k in ["by_kappa_R","by_algo_R","k3_below65","missed_per1000_vs_C","missed_per1000_vs_V","P_lt_V"]})
# leave-one-module-out sensitivity
lomo = []
for m in mods:
    d = C[C.module != m]
    lomo.append(dict(left_out=m, R=d.R.median(), R_half=d.R_half.median(), D_half=d.D_half.median(), below65=100*(d.R < .65).mean(),
                     Delta_c=d.Delta_c.median(), distinct_c=100*d.distinct_c.mean(), recP=100*d.rec_P.median(), recC=100*d.rec_C.median(),
                     recV=100*d.rec_V.median(), P_lt_C=100*(d.rec_P < d.rec_C).mean(), P_lt_V=100*(d.rec_P < d.rec_V).mean()))
L = pd.DataFrame(lomo); R["lomo"] = L.round(3).to_dict("records")
R["lomo_range"] = {c: [round(L[c].min(), 2), round(L[c].max(), 2)] for c in L.columns if c != "left_out"}
print(L.round(3).to_string())
C.to_pickle(out("C_final.pkl")); json.dump(R, open(out("results.json"),"w"), default=str, indent=1)
