"""Full-pipeline copula reference (sensitivity analysis, Appendix A).
stage4.py fixes k in every reference data set at the value chosen in the observed data. Here the whole pipeline,
including the choice of k by each rule, is repeated in every reference data set. The reference data sets are the
first Q copula draws of stage4.py (same random stream), so fixed-k and full-pipeline references can be compared
draw by draw. Windows in W_LIST (default 28). Resumable; writes s4c_fullpipe.pkl to OUT_DIR.
Run time: about 1.5 hours on two cores for OULAD with W_LIST=28."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS
Q = int(os.environ.get("Q_FULL", "20"))
WS = [int(w) for w in os.environ.get("W_LIST", "28").split(",")]
OUTF = out("s4c_fullpipe.pkl")

def profiles(X, algo):
    """the profile step of stage1.py: every k, its silhouette, prediction strength (same seeds and split)"""
    rng = np.random.default_rng(12345); perm = rng.permutation(len(X)); h = len(X) // 2; a, b = perm[:h], perm[h:]
    entry = {}
    for k in KS:
        m = fit(X, k, algo, 0); nl = len(np.unique(m.labels))
        sil = silhouette_score(X, m.labels) if nl > 1 else -1
        ma, mb = fit(X[a], k, algo, 1), fit(X[b], k, algo, 2); pb, pa = ma.predict(X[b]), mb.predict(X[a])
        entry[k] = {"model": m, "labels": m.labels, "sil": sil,
                    "ps": 0.5 * (comembership_strength(mb.labels, pb) + comembership_strength(ma.labels, pa))}
    return entry

def run_pair(job):
    (s, t), W, zeta = job; t0 = time.time(); rows = []
    cs, ct = F[s], F[t]; ms, mt = cohort_mask(cs, W, zeta), cohort_mask(ct, W, zeta)
    for phi in ("A", "E", "T"):
        Xs_raw, Xt_raw = cs[W][phi][ms], ct[W][phi][mt]
        draws = []
        for q in range(Q):   # identical to the copula draws of stage4.py: Gaussian draws first, then copula draws
            rng = np.random.default_rng(1000 + q)
            gauss_like(Xs_raw, rng); gauss_like(Xt_raw, rng)
            draws.append((copula_like(Xs_raw, rng), copula_like(Xt_raw, rng)))
        for tsrc in ("z", "rank"):
            for algo in ALGOS:
                vals = {(kp, tau): [] for kp in KAPPAS for tau in ("z", "anchored", "rank")}
                kk = {kp: [] for kp in KAPPAS}
                for Gs, Gt in draws:
                    Ss, St = transform(Gs, tsrc), transform(Gt, tsrc)
                    es, et = profiles(Ss, algo), profiles(St, algo)
                    Sa = None if tsrc == "rank" else transform(Gt, "z", zparams(Gs))
                    for kp in KAPPAS:
                        ks, kt = choose_k(es, kp), choose_k(et, kp); kk[kp].append((ks, kt))
                        lt = et[kt]["labels"]; mdl = es[ks]["model"]
                        if tsrc == "rank": vals[(kp, "rank")].append(adjusted_rand_score(mdl.predict(St), lt))
                        else:
                            vals[(kp, "z")].append(adjusted_rand_score(mdl.predict(St), lt))
                            vals[(kp, "anchored")].append(adjusted_rand_score(mdl.predict(Sa), lt))
                for kp in KAPPAS:
                    for tau in (["rank"] if tsrc == "rank" else ["z", "anchored"]):
                        rows.append(dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kp,
                                         Rfull_vals=np.array(vals[(kp, tau)], np.float32), k_ref=np.array(kk[kp], np.int8)))
    return rows, job, round(time.time() - t0, 1)

if __name__ == "__main__":
    done = pd.read_pickle(OUTF) if os.path.exists(OUTF) else pd.DataFrame()
    finished = set()
    if len(done):
        for r in done[["src", "tgt", "W", "zeta"]].drop_duplicates().itertuples(index=False):
            finished.add(((tuple(r.src), tuple(r.tgt)), int(r.W), r.zeta))
    todo = [(p, W, z) for p in CONSEC for W in WS for z in ("retain", "exclude") if (p, W, z) not in finished]
    stop_after = float(os.environ.get("STOP_AFTER", "inf"))
    print("full-pipeline copula reference Q=%d, W=%s; %d of %d jobs to do" % (Q, WS, len(todo), 2 * len(WS) * len(CONSEC)), flush=True)
    parts = [done] if len(done) else []; t0 = time.time(); pool = Pool(2)
    try:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run_pair, todo), 1):
            parts.append(pd.DataFrame(rows)); pd.concat(parts).to_pickle(OUTF); el = time.time() - t0
            print(f"{i}/{len(todo)} {key[0]} W={key[1]} {key[2]} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
            if el > stop_after: print("time budget reached; run again to continue", flush=True); break
    finally:
        pool.terminate(); pool.join()
