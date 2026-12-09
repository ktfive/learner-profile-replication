"""Positive control: does the replication procedure detect learner types when they exist?
Two independent cohorts are drawn from the same three-group Gaussian mixture whose group centres are separated by
delta units of Mahalanobis distance (delta = 0: no groups). Every algorithm and rule for k is applied exactly as in
the main analysis (within-cohort z scaling), and replicability is compared with both structureless references.
Writes sim_control.json and sim_control.pkl to OUT_DIR. Run time: about 10 minutes on two cores."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, json, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
D, N, WEIGHTS, RHO = 8, 1200, (0.5, 0.3, 0.2), 0.3
DELTAS = [0.0, 2.0, 3.0, 4.0, 6.0]; REPS = int(os.environ.get("SIM_REPS", "10")); QS = int(os.environ.get("SIM_Q", "20"))
ALGOS = ["kmeans", "ward", "gmm", "kmedoids"]; KAPPAS = ["sil", "fixed4", "ps"]
COV = (1 - RHO) * np.eye(D) + RHO * np.ones((D, D)); L = np.linalg.cholesky(COV)
# three group centres at unit Mahalanobis distance from each other (an equilateral triangle in a random plane of the
# whitened space, mapped back with the within-group covariance); multiplied by delta below
_Q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(D, 2)))
TRI = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]]); CENTRES = (TRI @ _Q.T) @ L.T

def draw(delta, rng):
    g = rng.choice(3, size=N, p=WEIGHTS)
    X = rng.multivariate_normal(np.zeros(D), COV, size=N) + delta * CENTRES[g]
    return X, g

def profiles(X, algo):
    rng = np.random.default_rng(12345); perm = rng.permutation(len(X)); h = len(X) // 2; a, b = perm[:h], perm[h:]
    entry = {}
    for k in KS:
        m = fit(X, k, algo, 0); nl = len(np.unique(m.labels))
        sil = silhouette_score(X, m.labels) if nl > 1 else -1
        ma, mb = fit(X[a], k, algo, 1), fit(X[b], k, algo, 2); pb, pa = ma.predict(X[b]), mb.predict(X[a])
        entry[k] = {"model": m, "labels": m.labels, "sil": sil,
                    "ps": 0.5 * (comembership_strength(mb.labels, pb) + comembership_strength(ma.labels, pa)),
                    "rhalf": 0.5 * (adjusted_rand_score(pb, mb.labels) + adjusted_rand_score(pa, ma.labels))}
    return entry

def run(args):
    delta, rep = args; t0 = time.time(); rng = np.random.default_rng(10_000 + 97 * rep + int(10 * delta))
    Xs_raw, gs = draw(delta, rng); Xt_raw, gt = draw(delta, rng)
    Xs, Xt = transform(Xs_raw, "z"), transform(Xt_raw, "z"); rows = []
    for algo in ALGOS:
        es, et = profiles(Xs, algo), profiles(Xt, algo); refs = {}
        for kappa in KAPPAS:
            ks, kt = choose_k(es, kappa), choose_k(et, kappa)
            if (ks, kt) not in refs:
                vals = {"g": [], "c": []}
                for q in range(QS):
                    r2 = np.random.default_rng(5000 + q)
                    for nl, gen in (("g", gauss_like), ("c", copula_like)):
                        Gs, Gt = transform(gen(Xs_raw, r2), "z"), transform(gen(Xt_raw, r2), "z")
                        vals[nl].append(adjusted_rand_score(fit(Gs, ks, algo, q).predict(Gt), fit(Gt, kt, algo, q + 50).labels))
                refs[(ks, kt)] = {k: np.array(v) for k, v in vals.items()}
            R = adjusted_rand_score(es[ks]["model"].predict(Xt), et[kt]["labels"]); vg, vc = refs[(ks, kt)]["g"], refs[(ks, kt)]["c"]
            rows.append(dict(delta=delta, rep=rep, algo=algo, kappa=kappa, ks=ks, kt=kt, R=R, R_half=es[ks]["rhalf"],
                             truth=adjusted_rand_score(et[kt]["labels"], gt),
                             Delta_g=R - vg.mean(), Delta_c=R - vc.mean(),
                             p_g=(1 + (vg >= R).sum()) / (QS + 1), p_c=(1 + (vc >= R).sum()) / (QS + 1)))
    return rows, (delta, rep), round(time.time() - t0, 1)

if __name__ == "__main__":
    jobs = [(d, r) for d in DELTAS for r in range(REPS)]; allrows = []; t0 = time.time()
    with Pool(int(os.environ.get("SIM_PROCS", "2"))) as p:
        for i, (rows, key, dt) in enumerate(p.imap_unordered(run, jobs), 1):
            allrows += rows; el = time.time() - t0
            print(f"{i}/{len(jobs)} delta={key[0]} rep={key[1]} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(jobs)-i)/60:.1f} min", flush=True)
    S = pd.DataFrame(allrows); S.to_pickle(out("sim_control.pkl"))
    summ = S.groupby("delta").agg(R=("R", "median"), R_half=("R_half", "median"), Delta_g=("Delta_g", "median"), Delta_c=("Delta_c", "median"),
                                  distinct_g=("p_g", lambda p: 100 * (p < .05).mean()), distinct_c=("p_c", lambda p: 100 * (p < .05).mean()),
                                  k3=("ks", lambda k: 100 * (k == 3).mean()), truth=("truth", "median")).round(3)
    summ_sil = S[S.kappa != "fixed4"].groupby("delta").ks.apply(lambda k: 100 * (k == 3).mean()).round(1)
    print(summ.to_string()); print("k=3 chosen by data-driven rules (%):", summ_sil.to_dict())
    json.dump({"summary": summ.reset_index().to_dict("records"), "k3_datadriven": summ_sil.to_dict(), "reps": REPS, "Q": QS, "n": N},
              open(out("sim_control.json"), "w"), indent=1)
