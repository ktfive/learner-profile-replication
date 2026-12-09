import os
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import pickle, time, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from stage3 import F, CONSEC, ALGOS, KAPPAS, s1
Q = int(os.environ.get("Q", "5"))

def gauss_like(X, rng):
    mu = X.mean(0); C = np.cov(X, rowvar=False) + 1e-9 * np.eye(X.shape[1])
    return rng.multivariate_normal(mu, C, size=len(X), method="eigh")

def run_pair(pair):
    s, t = pair; t0 = time.time(); rows = []
    cs, ct = F[s], F[t]; A, Bt = s1(s), s1(t)
    for W in (28, 56):
        for zeta in ("retain","exclude"):
            ms = np.ones(len(cs["ids"]), bool) if zeta == "retain" else ~cs[W]["inactive"]
            mt = np.ones(len(ct["ids"]), bool) if zeta == "retain" else ~ct[W]["inactive"]
            for phi in ("A","E","T"):
                Xs_raw = cs[W][phi][ms]; Xt_raw = ct[W][phi][mt]
                for tsrc in ("z","rank"):
                    for algo in ALGOS:
                        es, et = A[(W, zeta, phi, tsrc, algo)], Bt[(W, zeta, phi, tsrc, algo)]
                        kpairs = {kp: (choose_k(es, kp), choose_k(et, kp)) for kp in KAPPAS}
                        res = {}
                        for (ks, kt) in set(kpairs.values()):
                            vals = {"z": [], "anchored": [], "rank": []}
                            for q in range(Q):
                                rng = np.random.default_rng(1000 + q)
                                Gs, Gt = gauss_like(Xs_raw, rng), gauss_like(Xt_raw, rng)
                                Ss = transform(Gs, tsrc); St = transform(Gt, tsrc)
                                msrc = fit(Ss, ks, algo, seed=q); lt = fit(St, kt, algo, seed=q + 50).labels
                                if tsrc == "rank":
                                    vals["rank"].append(adjusted_rand_score(msrc.predict(St), lt))
                                else:
                                    vals["z"].append(adjusted_rand_score(msrc.predict(St), lt))
                                    Sa = transform(Gt, "z", zparams(Gs))
                                    vals["anchored"].append(adjusted_rand_score(msrc.predict(Sa), lt))
                            res[(ks, kt)] = vals
                        taus = ["rank"] if tsrc == "rank" else ["z", "anchored"]
                        for kp, kk in kpairs.items():
                            for tau in taus:
                                v = res[kk][tau]
                                rows.append(dict(src=s, tgt=t, W=W, zeta=zeta, phi=phi, tau=tau, algo=algo, kappa=kp,
                                                 Rref_mean=float(np.mean(v)), Rref_max=float(np.max(v))))
    return rows, pair, round(time.time() - t0, 1)

if __name__ == "__main__":
    done = pd.read_pickle(out("s4_reference.pkl")) if os.path.exists(out("s4_reference.pkl")) else pd.DataFrame()
    finished = set(map(tuple, done[["src","tgt"]].drop_duplicates().apply(lambda r: (tuple(r.src), tuple(r.tgt)), axis=1))) if len(done) else set()
    todo = [p for p in CONSEC if p not in finished]
    if len(sys.argv) > 1: todo = todo[:int(sys.argv[1])]
    print("reference Q=%d, %d pairs to do" % (Q, len(todo)), flush=True)
    parts = [done] if len(done) else []; t0 = time.time()
    with Pool(2) as pool:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run_pair, todo), 1):
            parts.append(pd.DataFrame(rows)); pd.concat(parts).to_pickle(out("s4_reference.pkl")); el = time.time() - t0
            print(f"{i}/{len(todo)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
