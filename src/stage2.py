import os
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import pickle, time, sys, numpy as np
from multiprocessing import Pool
from lib import *
from config import out
F = pickle.load(open(out("features.pkl"),"rb"))["cohorts"]
R, B = 10, 20
PAIRS = []
for m in sorted({k[0] for k in F}):
    ps = sorted([k[1] for k in F if k[0]==m], key=lambda p: (p[:4], p[4]))
    PAIRS += [((m, ps[i]), (m, ps[i+1])) for i in range(len(ps)-1)]
SOURCES = sorted({s for s, t in PAIRS})

def run(key):
    t0 = time.time(); c = F[key]; s1 = pickle.load(open(out(f"s1_{key[0]}_{key[1]}.pkl"),"rb")); stab = {}
    for (W, zeta, phi, tau, algo), entry in s1.items():
        mask = np.ones(len(c["ids"]), bool) if zeta == "retain" else ~c[W]["inactive"]
        X = transform(c[W][phi][mask], tau)
        for k in sorted({choose_k(entry, kp) for kp in ("sil","fixed4","ps")}):
            base = entry[k]["labels"].astype(int)
            sb = jaccard_boot_fast(X, k, algo, base, B, seed=7)
            ss = np.nan if algo == "ward" else seed_stability(X, k, algo, R)
            stab[(W, zeta, phi, tau, algo, k)] = (ss, sb)
    pickle.dump(stab, open(out(f"s2_{key[0]}_{key[1]}.pkl"),"wb"))
    return key, round(time.time()-t0, 1)

if __name__ == "__main__":
    todo = [k for k in SOURCES if not os.path.exists(out(f"s2_{k[0]}_{k[1]}.pkl"))]
    if len(sys.argv) > 1: todo = todo[:int(sys.argv[1])]
    print(len(PAIRS), "pairs;", len(SOURCES), "sources;", len(todo), "to do", flush=True)
    t0 = time.time()
    with Pool(2) as p:
        for i, (key, dt) in enumerate(p.imap_unordered(run, todo), 1):
            el = time.time()-t0
            print(f"{i}/{len(todo)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(todo)-i)/60:.1f} min", flush=True)
