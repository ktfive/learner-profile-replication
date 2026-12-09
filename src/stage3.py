import os
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import pickle, time, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from lib import *
from config import out
F = pickle.load(open(out("features.pkl"),"rb"))["cohorts"]
ALGOS = ["kmeans","ward","gmm","kmedoids"]; KAPPAS = ["sil","fixed4","ps"]; TAUS = ["z","anchored","rank"]
BUDGET = float(os.environ.get("BUDGET", "0.20"))
SUFFIX = "" if abs(BUDGET - 0.20) < 1e-9 else f"_b{int(round(BUDGET*100))}"
def order(ps): return sorted(ps, key=lambda p: (p[:4], p[4]))
MODS = sorted({k[0] for k in F})
CONSEC, FORWARD = [], []
for m in MODS:
    ps = order([k[1] for k in F if k[0]==m])
    CONSEC += [((m, ps[i]), (m, ps[i+1])) for i in range(len(ps)-1)]
    FORWARD += [((m, ps[i]), (m, ps[j])) for i in range(len(ps)) for j in range(i+2, len(ps))]
CROSS = [((a, p), (b, p)) for p in ["2013B","2013J","2014B","2014J"] for a in MODS for b in MODS
         if a != b and (a, p) in F and (b, p) in F]

def groups(info):
    if "gender" not in info:   # Study 2 (KU Leuven) has no demographic fields
        return {}
    return {"disability": (info.disability == "Y").values,
            "deprived": info.imd_band.isin(["0-10%","10-20"]).values,
            "age35plus": (info.age_band != "0-35").values,
            "female": (info.gender == "F").values}

def profile_alloc(pred, prio, y, b):
    """expected selection weight per learner when filling budget b by profile priority"""
    w = np.zeros(len(pred)); left = b
    for j in prio:
        idx = np.where(pred == j)[0]
        if left <= 0: break
        if len(idx) <= left: w[idx] = 1.0; left -= len(idx)
        else: w[idx] = left / len(idx); left = 0
    return w

def profile_rank_alloc(pred, prio, score, b):
    """hybrid rule: profiles in order of priority, learners within a profile by a continuous score (higher first)"""
    rank = np.empty(len(prio), int); rank[np.asarray(prio)] = np.arange(len(prio))
    order = np.lexsort((-score, rank[pred]))
    w = np.zeros(len(pred)); w[order[:b]] = 1.0
    return w

def topk_alloc(score, b, rng):
    s = score + rng.uniform(0, 1e-9, len(score))
    w = np.zeros(len(score)); w[np.argsort(-s)[:b]] = 1.0
    return w

def recall(w, y, g=None):
    m = (y == 1) if g is None else ((y == 1) & g)
    return float(w[m].sum() / m.sum()) if m.sum() > 0 else np.nan

def cramers_v(a, b):
    ct = pd.crosstab(a, b).values.astype(float)
    if ct.shape[0] < 2 or ct.shape[1] < 2: return 0.0
    n = ct.sum(); e = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - e) ** 2 / e).sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))

S1 = {}
def s1(key):
    if key not in S1: S1[key] = pickle.load(open(out(f"s1_{key[0]}_{key[1]}.pkl"),"rb"))
    return S1[key]

def run_pair(args):
    (s, t), full = args
    t0 = time.time(); rows = []; rng = np.random.default_rng(0)
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    for W in (28, 56):
        for zeta in ("retain","exclude"):
            ms = cohort_mask(cs, W, zeta); mt = cohort_mask(ct, W, zeta)
            info_s = cs["info"][ms].reset_index(drop=True); info_t = ct["info"][mt].reset_index(drop=True)
            ys = info_s.final_result.isin(["Fail","Withdrawn"]).values.astype(int)
            yt = info_t.final_result.isin(["Fail","Withdrawn"]).values.astype(int)
            G = groups(info_t); b = int(round(BUDGET * len(yt)))
            vol = -ct[W]["total"][mt].astype(float)
            wV = topk_alloc(vol, b, rng)
            for phi in ("A","E","T"):
                Xs_raw = cs[W][phi][ms]; Xt_raw = ct[W][phi][mt]
                cont_cache = {}
                for tau in TAUS:
                    tsrc = "rank" if tau == "rank" else "z"
                    Xs = transform(Xs_raw, tsrc)
                    if tau == "anchored": Xt = transform(Xt_raw, "z", zparams(Xs_raw))
                    else: Xt = transform(Xt_raw, tsrc)
                    if full:
                        lr = LogisticRegression(max_iter=2000).fit(Xs, ys); pc = lr.predict_proba(Xt)[:, 1]
                        auc_c = roc_auc_score(yt, pc); wC = topk_alloc(pc, b, rng)
                        from sklearn.neighbors import NearestNeighbors
                        nb = NearestNeighbors(n_neighbors=2).fit(Xt).kneighbors(Xt, return_distance=False)[:, 1]
                    for algo in ALGOS:
                        es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                        for kappa in KAPPAS:
                            ks, kt = choose_k(es, kappa), choose_k(et, kappa)
                            model = es[ks]["model"]; lab_s = es[ks]["labels"].astype(int); lab_t = et[kt]["labels"].astype(int)
                            pred = model.predict(Xt)
                            row = dict(src=s, tgt=t, module=s[0], W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kappa,
                                       ks=ks, kt=kt, R=adjusted_rand_score(pred, lab_t), PS=comembership_strength(lab_t, pred),
                                       sil_s=es[ks]["sil"], R_half=es[ks]["rhalf"])
                            if full:
                                vals = [np.mean(pred[nb[pred == j]] == j) for j in np.unique(pred)]
                                row.update(IGP_mean=float(np.mean(vals)), IGP_min=float(np.min(vals)))
                                Hs = np.eye(ks)[lab_s]; Ht = np.eye(ks)[pred]
                                if len(np.unique(ys)) > 1 and len(np.unique(lab_s)) > 1:
                                    lp = LogisticRegression(max_iter=2000).fit(Hs, ys); pp = lp.predict_proba(Ht)[:, 1]
                                    auc_p = roc_auc_score(yt, pp) if len(np.unique(pp)) > 1 else 0.5
                                else: auc_p = 0.5
                                # continuous indicators plus profile memberships: do profiles add information?
                                lb = LogisticRegression(max_iter=2000).fit(np.hstack([Xs, Hs]), ys)
                                pbth = lb.predict_proba(np.hstack([Xt, Ht]))[:, 1]
                                auc_b = roc_auc_score(yt, pbth); wB = topk_alloc(pbth, b, rng)
                                row.update(AUC_prof=auc_p, AUC_cont=auc_c, AUC_both=auc_b, rec_B=recall(wB, yt),
                                           rho=(auc_p - .5) / (auc_c - .5) if auc_c >= .55 else np.nan,
                                           V=cramers_v(pred, info_t.final_result.values))
                                rates = np.array([ys[lab_s == j].mean() if (lab_s == j).any() else 0 for j in range(ks)])
                                prio = np.argsort(-rates)
                                wP = profile_alloc(pred, prio, yt, b)
                                wPV = profile_rank_alloc(pred, prio, vol + rng.uniform(0, 1e-9, len(vol)), b)   # within profile: lowest activity first
                                wPC = profile_rank_alloc(pred, prio, pc + rng.uniform(0, 1e-9, len(pc)), b)     # within profile: highest risk first
                                row.update(rec_P=recall(wP, yt), rec_C=recall(wC, yt), rec_V=recall(wV, yt),
                                           rec_PV=recall(wPV, yt), rec_PC=recall(wPC, yt))
                                for gname, g in G.items():
                                    row[f"recP_{gname}"] = recall(wP, yt, g); row[f"recP_not_{gname}"] = recall(wP, yt, ~g)
                                    row[f"recC_{gname}"] = recall(wC, yt, g); row[f"recC_not_{gname}"] = recall(wC, yt, ~g)
                                    row[f"R_{gname}"] = adjusted_rand_score(pred[g], lab_t[g]) if g.sum() > 10 else np.nan
                                    row[f"R_not_{gname}"] = adjusted_rand_score(pred[~g], lab_t[~g])
                            rows.append(row)
    return rows, (s, t), round(time.time() - t0, 1)

if __name__ == "__main__":
    which = sys.argv[1]
    jobs = {"consec": [(p, True) for p in CONSEC], "forward": [(p, False) for p in FORWARD], "cross": [(p, False) for p in CROSS]}[which]
    print(which, len(jobs), "pairs", flush=True)
    allrows = []; t0 = time.time()
    with Pool(2) as pool:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run_pair, jobs), 1):
            allrows += rows; el = time.time() - t0
            print(f"{i}/{len(jobs)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(jobs)-i)/60:.1f} min", flush=True)
    pd.DataFrame(allrows).to_pickle(out(f"s3_{which}{SUFFIX}.pkl")); print("saved", len(allrows), "rows")
