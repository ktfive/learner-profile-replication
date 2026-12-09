import os
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import pickle, time, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS, s1
NULLS = {"g": gauss_like, "c": copula_like}   # Gaussian reference and Gaussian-copula reference
# number of reference draws: 100 for the copula reference (primary Monte Carlo test), 20 for the Gaussian reference.
# Both references are drawn from the same random stream in every draw, so the draws do not depend on these numbers.
QN = {"g": int(os.environ.get("Q_GAUSS", "20")), "c": int(os.environ.get("Q_COPULA", "100"))}
Q = max(QN.values())

def run_pair(job):
    """one source-target pair, window and treatment of inactive learners (results do not depend on how jobs are split)"""
    pair, W, zeta = job; s, t = pair; t0 = time.time(); rows = []
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    for W in (W,):
        for zeta in (zeta,):
            ms = cohort_mask(cs, W, zeta); mt = cohort_mask(ct, W, zeta)
            for phi in ("A","E","T"):
                Xs_raw = cs[W][phi][ms]; Xt_raw = ct[W][phi][mt]
                for tsrc in ("z","rank"):
                    for algo in ALGOS:
                        es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                        kpairs = {kp: (choose_k(es, kp), choose_k(et, kp)) for kp in KAPPAS}
                        res = {}
                        for (ks, kt) in set(kpairs.values()):
                            vals = {(nl, tau): [] for nl in NULLS for tau in ("z", "anchored", "rank")}
                            for q in range(Q):
                                rng = np.random.default_rng(1000 + q)
                                for nl, gen in NULLS.items():
                                    Gs, Gt = gen(Xs_raw, rng), gen(Xt_raw, rng)
                                    if q >= QN[nl]: continue
                                    Ss = transform(Gs, tsrc); St = transform(Gt, tsrc)
                                    msrc = fit(Ss, ks, algo, seed=q); lt = fit(St, kt, algo, seed=q + 50).labels
                                    if tsrc == "rank":
                                        vals[(nl, "rank")].append(adjusted_rand_score(msrc.predict(St), lt))
                                    else:
                                        vals[(nl, "z")].append(adjusted_rand_score(msrc.predict(St), lt))
                                        Sa = transform(Gt, "z", zparams(Gs))
                                        vals[(nl, "anchored")].append(adjusted_rand_score(msrc.predict(Sa), lt))
                            res[(ks, kt)] = vals
                        taus = ["rank"] if tsrc == "rank" else ["z", "anchored"]
                        for kp, kk in kpairs.items():
                            for tau in taus:
                                vg = np.array(res[kk][("g", tau)], np.float32); vc = np.array(res[kk][("c", tau)], np.float32)
                                rows.append(dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kp,
                                                 Rref_mean=float(vg.mean()), Rref_max=float(vg.max()), Rref_vals=vg,
                                                 Rcop_mean=float(vc.mean()), Rcop_max=float(vc.max()), Rcop_vals=vc))
    return rows, job, round(time.time() - t0, 1)

if __name__ == "__main__":
    # resumable: finished (pair, window, inactive-learner) jobs are kept in s4_reference.pkl; STOP_AFTER (seconds) ends the run cleanly
    done = pd.read_pickle(out("s4_reference.pkl")) if os.path.exists(out("s4_reference.pkl")) else pd.DataFrame()
    finished = set()
    if len(done):
        for r in done[["src", "tgt", "W", "zeta"]].drop_duplicates().itertuples(index=False):
            finished.add(((tuple(r.src), tuple(r.tgt)), int(r.W), r.zeta))
    todo = [(p, W, z) for p in CONSEC for W in (28, 56) for z in ("retain", "exclude") if (p, W, z) not in finished]
    if len(sys.argv) > 1: todo = todo[:int(sys.argv[1])]
    stop_after = float(os.environ.get("STOP_AFTER", "inf"))
    print("references: Gaussian Q=%d, Gaussian copula Q=%d; %d of %d jobs to do" % (QN["g"], QN["c"], len(todo), 4 * len(CONSEC)), flush=True)
    parts = [done] if len(done) else []; t0 = time.time()
    pool = Pool(2)
    try:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run_pair, todo), 1):
            parts.append(pd.DataFrame(rows)); pd.concat(parts).to_pickle(out("s4_reference.pkl")); el = time.time() - t0
            print(f"{i}/{len(todo)} {key[0]} W={key[1]} {key[2]} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
            if el > stop_after:
                print("time budget reached; run stage4.py again to continue", flush=True); break
    finally:
        pool.terminate(); pool.join()
