"""Alternative structureless references (sensitivity analysis, Appendix A).
  perm : every feature permuted independently (keeps each marginal distribution exactly, removes all dependence)
  pca  : uniform distribution on the box spanned by the principal components of the data (the reference of the gap
         statistic; Tibshirani, Walther & Hastie, 2001)
Each reference is analyzed exactly as the Gaussian and copula references in stage4.py (k fixed at the observed choice).
Resumable; writes s4b_reference.pkl to OUT_DIR. Run time: about 45 minutes on two cores for OULAD."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS, s1

def perm_like(X, rng):
    return np.column_stack([X[rng.permutation(len(X)), j] for j in range(X.shape[1])])

def pca_unif(X, rng):
    mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Z = (X - mu) @ Vt.T
    return rng.uniform(Z.min(0), Z.max(0), size=Z.shape) @ Vt + mu

NULLS = {"perm": perm_like, "pca": pca_unif}
Q = int(os.environ.get("Q_ALT", "20"))
OUTF = out("s4b_reference.pkl")

def run_pair(job):
    (s, t), W, zeta = job; t0 = time.time(); rows = []
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    ms, mt = cohort_mask(cs, W, zeta), cohort_mask(ct, W, zeta)
    for phi in ("A", "E", "T"):
        Xs_raw, Xt_raw = cs[W][phi][ms], ct[W][phi][mt]
        for tsrc in ("z", "rank"):
            for algo in ALGOS:
                es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                kpairs = {kp: (choose_k(es, kp), choose_k(et, kp)) for kp in KAPPAS}
                res = {}
                for (ks, kt) in set(kpairs.values()):
                    vals = {(nl, tau): [] for nl in NULLS for tau in ("z", "anchored", "rank")}
                    for q in range(Q):
                        rng = np.random.default_rng(3000 + q)
                        for nl, gen in NULLS.items():
                            Gs, Gt = gen(Xs_raw, rng), gen(Xt_raw, rng)
                            Ss, St = transform(Gs, tsrc), transform(Gt, tsrc)
                            msrc = fit(Ss, ks, algo, seed=q); lt = fit(St, kt, algo, seed=q + 50).labels
                            if tsrc == "rank":
                                vals[(nl, "rank")].append(adjusted_rand_score(msrc.predict(St), lt))
                            else:
                                vals[(nl, "z")].append(adjusted_rand_score(msrc.predict(St), lt))
                                vals[(nl, "anchored")].append(adjusted_rand_score(msrc.predict(transform(Gt, "z", zparams(Gs))), lt))
                    res[(ks, kt)] = vals
                for kp, kk in kpairs.items():
                    for tau in (["rank"] if tsrc == "rank" else ["z", "anchored"]):
                        row = dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kp)
                        for nl in NULLS: row[f"R_{nl}_vals"] = np.array(res[kk][(nl, tau)], np.float32)
                        rows.append(row)
    return rows, job, round(time.time() - t0, 1)

if __name__ == "__main__":
    done = pd.read_pickle(OUTF) if os.path.exists(OUTF) else pd.DataFrame()
    finished = set()
    if len(done):
        for r in done[["src", "tgt", "W", "zeta"]].drop_duplicates().itertuples(index=False):
            finished.add(((tuple(r.src), tuple(r.tgt)), int(r.W), r.zeta))
    todo = [(p, W, z) for p in CONSEC for W in (28, 56) for z in ("retain", "exclude") if (p, W, z) not in finished]
    stop_after = float(os.environ.get("STOP_AFTER", "inf"))
    print("alternative references Q=%d; %d of %d jobs to do" % (Q, len(todo), 4 * len(CONSEC)), flush=True)
    parts = [done] if len(done) else []; t0 = time.time(); pool = Pool(2)
    try:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run_pair, todo), 1):
            parts.append(pd.DataFrame(rows)); pd.concat(parts).to_pickle(OUTF); el = time.time() - t0
            print(f"{i}/{len(todo)} {key[0]} W={key[1]} {key[2]} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
            if el > stop_after: print("time budget reached; run again to continue", flush=True); break
    finally:
        pool.terminate(); pool.join()
