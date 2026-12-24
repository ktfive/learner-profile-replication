"""Repeat registrations (sensitivity analysis, Study 1 only): some OULAD students are registered in both cohorts of a
pair. Replicability and targeting are recomputed on the target learners who are not registered in the source cohort
(budget = 20% of these learners). Study 2 cannot be checked, because KU Leuven student identifiers are renumbered
every academic year. Writes s3_overlap.pkl to OUT_DIR. Run time: about 3 minutes on two cores."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS, TAUS, s1, profile_alloc, topk_alloc, recall
BUDGET = 0.20

def run_pair(pair):
    s, t = pair; t0 = time.time(); rows = []; rng = np.random.default_rng(0)
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    new = ~np.isin(ct["ids"], cs["ids"])                      # target learners not registered in the source cohort
    for W in (28, 56):
        for zeta in ("retain", "exclude"):
            ms, mt = cohort_mask(cs, W, zeta), cohort_mask(ct, W, zeta); sub = new[mt]
            ys = cs["info"][ms].final_result.isin(["Fail", "Withdrawn"]).values.astype(int)
            yt = ct["info"][mt].final_result.isin(["Fail", "Withdrawn"]).values.astype(int)[sub]
            b = int(round(BUDGET * len(yt))); vol = -ct[W]["total"][mt].astype(float)[sub]
            wV = topk_alloc(vol, b, rng)
            for phi in ("A", "E", "T"):
                Xs_raw, Xt_raw = cs[W][phi][ms], ct[W][phi][mt]
                for tau in TAUS:
                    tsrc = "rank" if tau == "rank" else "z"
                    Xs = transform(Xs_raw, tsrc)
                    Xt = transform(Xt_raw, "z", zparams(Xs_raw)) if tau == "anchored" else transform(Xt_raw, tsrc)
                    pc = LogisticRegression(max_iter=2000).fit(Xs, ys).predict_proba(Xt)[:, 1][sub]; wC = topk_alloc(pc, b, rng)
                    for algo in ALGOS:
                        es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                        for kappa in KAPPAS:
                            ks, kt = choose_k(es, kappa), choose_k(et, kappa)
                            lab_s = es[ks]["labels"].astype(int); lab_t = et[kt]["labels"].astype(int)[sub]
                            pred = es[ks]["model"].predict(Xt)[sub]
                            rates = np.array([ys[lab_s == j].mean() if (lab_s == j).any() else 0 for j in range(ks)])
                            wP = profile_alloc(pred, np.argsort(-rates), yt, b)
                            rows.append(dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kappa,
                                             n_new=int(sub.sum()), n_tgt=int(len(sub)), R_new=adjusted_rand_score(pred, lab_t),
                                             recP_new=recall(wP, yt), recC_new=recall(wC, yt), recV_new=recall(wV, yt)))
    return rows, pair, round(time.time() - t0, 1)

if __name__ == "__main__":
    allrows = []; t0 = time.time()
    with Pool(2) as p:
        for i, (rows, key, dt) in enumerate(p.imap_unordered(run_pair, CONSEC), 1):
            allrows += rows; el = time.time() - t0
            print(f"{i}/{len(CONSEC)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(CONSEC)-i)/60:.1f} min", flush=True)
    pd.DataFrame(allrows).to_pickle(out("s3_overlap.pkl")); print("saved", len(allrows), "rows")
