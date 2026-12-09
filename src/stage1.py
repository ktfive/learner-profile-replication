import os
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import pickle, time, sys, numpy as np
from multiprocessing import Pool
from lib import *
from config import out
F = pickle.load(open(out("features.pkl"),"rb"))["cohorts"]
ALGOS = ["kmeans","ward","gmm","kmedoids"]

def run_cohort(key):
    t0 = time.time(); c = F[key]; res = {}
    for W in (28, 56):
        for zeta in ("retain","exclude"):
            mask = cohort_mask(c, W, zeta)
            for phi in ("A","E","T"):
                Xraw = c[W][phi][mask]
                for tau in ("z","rank"):
                    X = transform(Xraw, tau)
                    for algo in ALGOS:
                        entry = {}
                        rng = np.random.default_rng(12345)
                        perm = rng.permutation(len(X)); h = len(X)//2
                        a_idx, b_idx = perm[:h], perm[h:]
                        for k in KS:
                            m = fit(X, k, algo, 0)
                            nlab = len(np.unique(m.labels))
                            sil = silhouette_score(X, m.labels) if nlab > 1 else -1
                            ma = fit(X[a_idx], k, algo, 1); mb = fit(X[b_idx], k, algo, 2)
                            pb, pa = ma.predict(X[b_idx]), mb.predict(X[a_idx])
                            ps = 0.5*(comembership_strength(mb.labels, pb) + comembership_strength(ma.labels, pa))
                            # split-half replicability: the cross-cohort procedure applied to two halves of one cohort (ARI)
                            rh = 0.5*(adjusted_rand_score(pb, mb.labels) + adjusted_rand_score(pa, ma.labels))
                            entry[k] = {"model": m, "labels": m.labels.astype(np.int8), "sil": float(sil), "ps": float(ps), "rhalf": float(rh)}
                        res[(W, zeta, phi, tau, algo)] = entry
    pickle.dump(res, open(out(f"s1_{key[0]}_{key[1]}.pkl"),"wb"))
    return key, round(time.time()-t0, 1)

if __name__ == "__main__":
    keys = sorted(F.keys())
    todo = [k for k in keys if not __import__("os").path.exists(out(f"s1_{k[0]}_{k[1]}.pkl"))]
    if len(sys.argv) > 1: todo = todo[:int(sys.argv[1])]
    t0 = time.time()
    with Pool(2) as p:
        for i, (key, dt) in enumerate(p.imap_unordered(run_cohort, todo), 1):
            el = time.time()-t0
            print(f"{i}/{len(todo)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
