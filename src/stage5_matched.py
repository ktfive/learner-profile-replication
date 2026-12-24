"""Sample-size-matched replicability (sensitivity analysis, Appendix A).
For every consecutive pair and pipeline, both quantities are computed on half samples drawn independently of the
choice of k (new random splits, repeated S times):
  R_half_ind : model fitted on one half of the source cohort, applied to the other half, compared with that half's own clustering
  R_matched  : model fitted on one half of the source cohort, applied to one half of the target cohort, compared with
               that half's own clustering (the cross-cohort procedure at the sample size of the split-half procedure)
Writes s5_matched.pkl to OUT_DIR. Run time: about 5 minutes on two cores for OULAD."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS, s1
S = int(os.environ.get("MATCH_SPLITS", "3"))

def halves(n, rng):
    p = rng.permutation(n); h = n // 2
    return p[:h], p[h:2 * h]

def run_pair(pair):
    s, t = pair; t0 = time.time(); rows = []
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    for W in (28, 56):
        for zeta in ("retain", "exclude"):
            ms, mt = cohort_mask(cs, W, zeta), cohort_mask(ct, W, zeta)
            for phi in ("A", "E", "T"):
                Xs_raw, Xt_raw = cs[W][phi][ms], ct[W][phi][mt]
                for tsrc in ("z", "rank"):
                    Xs, Xt = transform(Xs_raw, tsrc), transform(Xt_raw, tsrc)
                    preds = {"rank": Xt} if tsrc == "rank" else {"z": Xt, "anchored": transform(Xt_raw, "z", zparams(Xs_raw))}
                    for algo in ALGOS:
                        es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                        cache = {}
                        for kappa in KAPPAS:
                            ks, kt = choose_k(es, kappa), choose_k(et, kappa)
                            if (ks, kt) not in cache:
                                rh, rm = [], {tau: [] for tau in preds}
                                for r in range(S):
                                    rng = np.random.default_rng(777 + 31 * r)
                                    a, b = halves(len(Xs), rng); c, d = halves(len(Xt), rng)
                                    ma, mb = fit(Xs[a], ks, algo, 11 + r), fit(Xs[b], ks, algo, 21 + r)
                                    lc, ld = fit(Xt[c], kt, algo, 31 + r).labels, fit(Xt[d], kt, algo, 41 + r).labels
                                    rh.append(0.5 * (adjusted_rand_score(ma.predict(Xs[b]), mb.labels) + adjusted_rand_score(mb.predict(Xs[a]), ma.labels)))
                                    for tau, Xp in preds.items():
                                        rm[tau].append(0.5 * (adjusted_rand_score(ma.predict(Xp[c]), lc) + adjusted_rand_score(mb.predict(Xp[d]), ld)))
                                cache[(ks, kt)] = (float(np.mean(rh)), {tau: float(np.mean(v)) for tau, v in rm.items()})
                            rhv, rmv = cache[(ks, kt)]
                            for tau in preds:
                                rows.append(dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kappa,
                                                 ks=ks, kt=kt, R_half_ind=rhv, R_matched=rmv[tau]))
    return rows, pair, round(time.time() - t0, 1)

if __name__ == "__main__":
    allrows = []; t0 = time.time()
    with Pool(2) as p:
        for i, (rows, key, dt) in enumerate(p.imap_unordered(run_pair, CONSEC), 1):
            allrows += rows; el = time.time() - t0
            print(f"{i}/{len(CONSEC)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(CONSEC)-i)/60:.1f} min", flush=True)
    pd.DataFrame(allrows).to_pickle(out("s5_matched.pkl")); print("saved", len(allrows), "rows")
