"""Statistics of the sensitivity analyses in Appendix A (both studies). Run with OUT_DIR set to a study's results folder after
analyze.py / analyze_kul.py and stage5_matched.py, stage4b.py, stage4c.py (and, for Study 1, stage3_overlap.py and
sim_control2.py). Writes results_appendix.json to OUT_DIR."""
import os, glob, json, pickle, numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr, skew
from lib import cohort_mask, choose_k, copula_like, gauss_like
from config import out
STUDY1 = os.path.exists(out("C_final.pkl"))
C = pd.read_pickle(out("C_final.pkl" if STUDY1 else "C_final_kul.pkl"))
F = pickle.load(open(out("features.pkl"), "rb"))["cohorts"]
KEY = ["src_s", "tgt_s", "W", "zeta", "phi", "tau", "algo", "kappa"]
def strkeys(d):
    d = d.copy(); d["src_s"] = d.src.astype(str); d["tgt_s"] = d.tgt.astype(str); return d.drop(columns=["src", "tgt"])
mods = sorted(C.module.unique()); rng = np.random.default_rng(1)
def cboot(df, fn, n=2000):
    """95% interval of a statistic when modules (courses) are resampled with replacement"""
    by = {m: df[df.module == m] for m in mods}; vals = []
    for _ in range(n):
        vals.append(fn(pd.concat([by[m] for m in rng.choice(mods, len(mods), replace=True)])))
    return [round(float(v), 3) for v in np.nanpercentile(vals, [2.5, 97.5])]
med = lambda x: round(float(np.nanmedian(x)), 3)
pct = lambda b: round(100 * float(np.mean(b)), 1)
R = {}

# 1. prediction-strength rule: solutions with no k reaching PS >= .8 (the rule then returns k = 2)
S1 = {}
for f in glob.glob(out("s1_*.pkl")):
    name = os.path.basename(f)[3:-4]; m, p = name.split("_", 1); S1[(m, p)] = pickle.load(open(f, "rb"))
fb = {(c,) + k: not any(e[kk]["ps"] >= .8 for kk in e) for c, d in S1.items() for k, e in d.items()}
def isfb(r, side):
    c = tuple(r.src if side == "s" else r.tgt); return fb[(c, r.W, r.zeta, r.phi, "rank" if r.tau == "rank" else "z", r.algo)]
C["fallback"] = [r.kappa == "ps" and (isfb(r, "s") or isfb(r, "t")) for r in C.itertuples()]
def summ(d):
    return dict(rows=len(d), R=med(d.R), R_half=med(d.R_half), D_half=med(d.D_half), distinct_c=pct(d.distinct_c),
                Delta_c=med(d.Delta_c), recP=round(100 * np.nanmedian(d.rec_P), 1), recC=round(100 * np.nanmedian(d.rec_C), 1),
                P_lt_C=pct(d.rec_P < d.rec_C))
R["fallback"] = dict(entries_pct=pct(list(fb.values())), ps_rows_pct=pct(C[C.kappa == "ps"].fallback),
                     all=summ(C), excluding=summ(C[~C.fallback]), ps_supported=summ(C[(C.kappa == "ps") & ~C.fallback]),
                     ps_fallback=summ(C[C.fallback]))

# 2. sample-size-matched replicability
M = strkeys(pd.read_pickle(out("s5_matched.pkl"))).drop(columns=["ks", "kt"])
C = C.merge(M, on=KEY, how="left")
C["D_matched"] = C.R_half_ind - C.R_matched; C["size_effect"] = C.R - C.R_matched
R["matched"] = dict(missing=int(C.R_matched.isna().sum()), R_half=med(C.R_half), R_half_ind=med(C.R_half_ind), R_matched=med(C.R_matched),
                    R_full=med(C.R), D_half=med(C.D_half), D_matched=med(C.D_matched), D_matched_iqr=[med(np.nanpercentile(C.D_matched, 25)), med(np.nanpercentile(C.D_matched, 75))],
                    D_matched_pos=pct(C.D_matched > 0), D_matched_ci=cboot(C, lambda d: np.nanmedian(d.D_matched)),
                    full_minus_matched=med(C.size_effect), half_ind_poor=pct((C.R_half_ind >= .8) & (C.R_matched < .65)),
                    ps_supported=dict(R_half=med(C[(C.kappa == "ps") & ~C.fallback].R_half), R_half_ind=med(C[(C.kappa == "ps") & ~C.fallback].R_half_ind),
                                      R_matched=med(C[(C.kappa == "ps") & ~C.fallback].R_matched), D_matched=med(C[(C.kappa == "ps") & ~C.fallback].D_matched)),
                    by_phi={p: dict(R_half_ind=med(d.R_half_ind), R_matched=med(d.R_matched), D_matched=med(d.D_matched)) for p, d in C.groupby("phi")})

# 3. alternative structureless references (k fixed at the observed choice)
B = strkeys(pd.read_pickle(out("s4b_reference.pkl")))
C = C.merge(B, on=KEY, how="left")
alt = {}
for nl in ("perm", "pca"):
    v = C[f"R_{nl}_vals"]
    C[f"Delta_{nl}"] = C.R - [float(np.mean(x)) for x in v]
    C[f"p_{nl}"] = [(1 + int((np.asarray(x) >= r).sum())) / (len(x) + 1) for x, r in zip(v, C.R)]
    alt[nl] = dict(Rref=med([float(np.mean(x)) for x in v]), Delta=med(C[f"Delta_{nl}"]), distinct=pct(C[f"p_{nl}"] < .05),
                   by_phi={p: pct(d[f"p_{nl}"] < .05) for p, d in C.groupby("phi")})
alt["gauss_Q20"] = dict(Rref=med(C.Rref_mean), Delta=med(C.Delta), distinct=pct(C.distinct))
alt["copula_Q100"] = dict(Rref=med(C.Rcop_mean), Delta=med(C.Delta_c), distinct=pct(C.distinct_c))
alt["distinct_all4"] = pct((C.p_perm < .05) & (C.p_pca < .05) & C.distinct & C.distinct_c)
alt["distinct_any"] = pct((C.p_perm < .05) | (C.p_pca < .05) | C.distinct | C.distinct_c)
R["alt_refs"] = alt
C = C.drop(columns=["R_perm_vals", "R_pca_vals"])

# 4. full-pipeline copula reference vs fixed-k reference on the same draws (W = 28)
Fp = strkeys(pd.read_pickle(out("s4c_fullpipe.pkl")))
Q = len(Fp.Rfull_vals.iloc[0])
REF = strkeys(pd.read_pickle(out("s4_reference.pkl")))[KEY + ["Rcop_vals"]]
D4 = C[C.W.isin(Fp.W.unique())][KEY + ["R", "module"]].merge(Fp, on=KEY).merge(REF, on=KEY)
D4["p_full"] = [(1 + int((x >= r).sum())) / (Q + 1) for x, r in zip(D4.Rfull_vals, D4.R)]
D4["p_fix"] = [(1 + int((np.asarray(x)[:Q] >= r).sum())) / (Q + 1) for x, r in zip(D4.Rcop_vals, D4.R)]
D4["Rref_full"] = [float(np.mean(x)) for x in D4.Rfull_vals]; D4["Rref_fix"] = [float(np.mean(np.asarray(x)[:Q])) for x in D4.Rcop_vals]
kref = np.concatenate([x for x in D4[D4.kappa == "ps"].k_ref])
R["full_pipeline"] = dict(Q=Q, W=sorted(int(w) for w in Fp.W.unique()), rows=len(D4),
                          Rref_fix=med(D4.Rref_fix), Rref_full=med(D4.Rref_full), Delta_fix=med(D4.R - D4.Rref_fix), Delta_full=med(D4.R - D4.Rref_full),
                          distinct_fix=pct(D4.p_fix < .05), distinct_full=pct(D4.p_full < .05),
                          by_kappa={k: dict(distinct_fix=pct(d.p_fix < .05), distinct_full=pct(d.p_full < .05),
                                            Rref_fix=med(d.Rref_fix), Rref_full=med(d.Rref_full)) for k, d in D4.groupby("kappa")},
                          ref_ps_k2_pct=pct(kref == 2))

# 5. properties of the reference data sets (one draw per cohort, window, inactive-learner rule and representation)
prop = []
for key in sorted(F):
    c = F[key]
    for W in (28, 56):
        for zeta in ("retain", "exclude"):
            m = cohort_mask(c, W, zeta)
            for phi in ("A", "E", "T"):
                X = c[W][phi][m]; g = np.random.default_rng(99)
                G = copula_like(X, g); N = gauss_like(X, g)
                keep = X.std(0) > 1e-9
                ks = [ks_2samp(X[:, j], G[:, j]).statistic for j in np.where(keep)[0]]
                z0, zc, zg = (X == 0).mean(0), (G == 0).mean(0), (N == 0).mean(0)
                rs = spearmanr(X[:, keep]).statistic; rc = spearmanr(G[:, keep]).statistic
                off = ~np.eye(keep.sum(), dtype=bool) if keep.sum() > 2 else None
                prop.append(dict(ks_max=max(ks), zero_obs=z0[keep].mean(), zero_diff=np.abs(z0 - zc)[keep].max(), zero_gauss=zg[keep].mean(),
                                 rho_diff=float(np.abs(rs - rc)[off].mean()) if off is not None else np.nan,
                                 skew_med=float(np.median(skew(X[:, keep], axis=0))), skew_max=float(np.max(np.abs(skew(X[:, keep], axis=0)))),
                                 zero_var_cols=int((~keep).sum())))
P = pd.DataFrame(prop)
R["ref_properties"] = dict(n=len(P), ks_max_median=med(P.ks_max), ks_max_max=round(float(P.ks_max.max()), 3),
                           zero_share_obs=med(P.zero_obs), zero_diff_max=round(float(P.zero_diff.max()), 3), zero_share_gauss=med(P.zero_gauss),
                           rho_diff_median=med(P.rho_diff), rho_diff_max=round(float(np.nanmax(P.rho_diff)), 3),
                           skew_median=med(P.skew_med), skew_absmax_median=med(P.skew_max), with_zero_var_cols_pct=pct(P.zero_var_cols > 0))

# 6. smallest profiles of the chosen solutions (source cohort)
def minsize(r):
    e = S1[tuple(r.src)][(r.W, r.zeta, r.phi, "rank" if r.tau == "rank" else "z", r.algo)][r.ks]["labels"]
    cnt = np.bincount(e.astype(int), minlength=r.ks); return cnt.min(), cnt.min() / len(e)
ms = [minsize(r) for r in C.itertuples()]
R["small_profiles"] = dict(singleton_pct=pct([a <= 1 for a, b in ms]), below1pct_pct=pct([b < .01 for a, b in ms]),
                           below5pct_pct=pct([b < .05 for a, b in ms]))

# 7. agreement bands (Steinley, 2004)
R["ari_bands"] = dict(ge90=pct(C.R >= .9), b80_90=pct((C.R >= .8) & (C.R < .9)), b65_80=pct((C.R >= .65) & (C.R < .8)), lt65=pct(C.R < .65))

# 8. registrations and students; ties in the activity ranking
ids = np.concatenate([F[k]["ids"] for k in F])
R["counts"] = dict(registrations=int(len(ids)), unique_ids=int(len(np.unique(ids))),
                   note="Study 2 identifiers are renumbered every academic year" if not STUDY1 else "")
ties = []
for (s, t) in C[["src", "tgt"]].drop_duplicates().itertuples(index=False):
    ct = F[tuple(t)]
    for W in (28, 56):
        for zeta in ("retain", "exclude"):
            v = np.sort(ct[W]["total"][cohort_mask(ct, W, zeta)])[::-1]; b = int(round(.2 * len(v))); cut = v[b - 1]
            ties.append(dict(tied_at_cut=int((v == cut).sum()), b=b, cut_zero=bool(cut == 0)))
T = pd.DataFrame(ties); R["ties_volume"] = dict(median_tied_at_cut=med(T.tied_at_cut), max_tied_at_cut=int(T.tied_at_cut.max()), median_b=med(T.b))

if STUDY1:
    # 9. variance decomposition of R: crossed random effects of cohort pair and pipeline (balanced design),
    #    and module-resampled intervals for the partial eta^2 of Table 5
    C["pair"] = C.src_s + C.tgt_s
    Y = C.pivot_table(index="pair", columns="pipe", values="R"); a, b = Y.shape; g = Y.values.mean()
    msp = b * ((Y.mean(1) - g) ** 2).sum() / (a - 1); msq = a * ((Y.mean(0) - g) ** 2).sum() / (b - 1)
    res = Y.values - Y.mean(1).values[:, None] - Y.mean(0).values[None, :] + g; mse = (res ** 2).sum() / ((a - 1) * (b - 1))
    vp, vq, ve = max((msp - mse) / b, 0), max((msq - mse) / a, 0), mse; tot = vp + vq + ve
    # pipeline variance split into the six pipeline factors (fixed effects on the pipeline means)
    pm = C.groupby("pipe")[["R"]].mean().join(C.groupby("pipe")[["phi", "tau", "algo", "kappa", "W", "zeta"]].first())
    R["variance_components"] = dict(pairs=a, pipelines=b, pair=round(vp / tot, 3), pipeline=round(vq / tot, 3), pair_x_pipeline=round(ve / tot, 3))
    def design(df, factors, inter=("phi", "zeta")):
        cols = [np.ones(len(df))]; groups = {}
        for f in factors:
            dm = pd.get_dummies(df[f].astype(str), prefix=f, drop_first=True).astype(float)
            groups[f] = list(range(len(cols), len(cols) + dm.shape[1])); cols += [dm[c].values for c in dm]
        da = pd.get_dummies(df[inter[0]].astype(str), drop_first=True).astype(float); db = pd.get_dummies(df[inter[1]].astype(str), drop_first=True).astype(float)
        groups["phixzeta"] = []
        for ca in da:
            for cb in db:
                groups["phixzeta"].append(len(cols)); cols.append(da[ca].values * db[cb].values)
        return np.column_stack(cols), groups
    def sse(X, y): bb, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ bb; return r @ r
    facs = ["phi", "tau", "algo", "kappa", "W", "zeta", "module"]
    def eta(df):
        """partial eta^2 with type II sums of squares, as in Table 5 (analyze.py)"""
        X, G = design(df, facs); y = df.R.values; full = sse(X, y); allc = range(X.shape[1]); out_ = {}
        noint = [i for i in allc if i not in G["phixzeta"]]; full_noint = sse(X[:, noint], y)
        for f, idx in G.items():
            if f in ("phi", "zeta"):
                ss = sse(X[:, [i for i in noint if i not in idx]], y) - full_noint
            else:
                ss = sse(X[:, [i for i in allc if i not in idx]], y) - full
            out_[f] = ss / (ss + full)
        return out_
    e0 = eta(C); boots = []
    for _ in range(500):
        smp = rng.choice(mods, len(mods), replace=True)
        d = pd.concat([C[C.module == m].assign(module=f"{m}_{i}") for i, m in enumerate(smp)]); boots.append(eta(d))
    R["eta_ci"] = {f: [round(e0[f], 3)] + [round(float(v), 3) for v in np.percentile([bt[f] for bt in boots], [2.5, 97.5])] for f in e0}
    # 10. equity: module-resampled intervals and absolute reach of each rule within each group
    eq = {}
    for gname in ["disability", "deprived", "age35plus", "female"]:
        gp = C[f"recP_{gname}"] - C[f"recP_not_{gname}"]; gc = C[f"recC_{gname}"] - C[f"recC_not_{gname}"]
        C["_gp"], C["_gc"], C["_abs"] = gp, gc, C[f"recC_{gname}"] - C[f"recP_{gname}"]
        eq[gname] = dict(gapP=med(100 * gp), gapP_ci=[round(100 * v, 1) for v in cboot(C, lambda d: np.nanmedian(d._gp))],
                         gapC=med(100 * gc), gapC_ci=[round(100 * v, 1) for v in cboot(C, lambda d: np.nanmedian(d._gc))],
                         reachP=round(100 * np.nanmedian(C[f"recP_{gname}"]), 1), reachC=round(100 * np.nanmedian(C[f"recC_{gname}"]), 1),
                         C_minus_P=med(100 * C._abs), C_minus_P_ci=[round(100 * v, 1) for v in cboot(C, lambda d: np.nanmedian(d._abs))],
                         C_more_pct=pct(C._abs > 0), gapP_below0_pct=pct(gp < 0), gapC_below0_pct=pct(gc < 0))
    C = C.drop(columns=["_gp", "_gc", "_abs"]); R["equity"] = eq
    # 11. repeat registrations
    O = strkeys(pd.read_pickle(out("s3_overlap.pkl")))
    D = C.merge(O, on=KEY)
    pairs = O.drop_duplicates(["src_s", "tgt_s"])
    R["overlap"] = dict(rows=len(D), share_repeat_median=med(100 * (1 - pairs.n_new / pairs.n_tgt)), share_repeat_max=round(float(100 * (1 - pairs.n_new / pairs.n_tgt).max()), 1),
                        R=med(D.R), R_new=med(D.R_new), recP=round(100 * np.nanmedian(D.rec_P), 1), recP_new=round(100 * np.nanmedian(D.recP_new), 1),
                        recC=round(100 * np.nanmedian(D.rec_C), 1), recC_new=round(100 * np.nanmedian(D.recC_new), 1),
                        recV_new=round(100 * np.nanmedian(D.recV_new), 1), P_lt_C_new=pct(D.recP_new < D.recC_new))
    if os.path.exists(out("sim_control2.json")):
        R["sim2"] = json.load(open(out("sim_control2.json")))

json.dump(R, open(out("results_appendix.json"), "w"), indent=1, default=str)
for k, v in R.items():
    if k != "sim2": print(k, json.dumps(v, default=str))
