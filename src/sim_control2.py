"""Extended positive control (sensitivity analysis, Appendix A): sensitivity of the replication and reference procedure to group
separation, group proportions, covariance structure, sample size and the shape of the distributions.
One factor is changed at a time from the base design of sim_control.py (three groups, n = 1,200 per cohort,
proportions .5/.3/.2, equicorrelated features with rho = .3, Gaussian). The base condition uses the random seeds of
sim_control.py and reproduces its results.
  w_bal   proportions 1/3, 1/3, 1/3          w_rare  proportions .7, .2, .1
  cov_sph rho = 0 (spherical groups)         cov_het group covariances scaled by 0.5, 1 and 2
  n600    n = 600 per cohort                 n2400   n = 2,400 per cohort
  zip     skewed, zero-inflated counts: x = log(1 + Poisson(exp(0.5 + latent))), groups separated on the latent scale
Resumable; writes sim_control2.pkl and sim_control2.json to OUT_DIR. Run time: about 1.5 hours on two cores."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, json, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from lib import *
from config import out
from sim_control import profiles, D, ALGOS, KAPPAS
REPS = int(os.environ.get("SIM_REPS", "10")); QS = int(os.environ.get("SIM_Q", "20"))
BASE = dict(n=1200, w=(0.5, 0.3, 0.2), rho=0.3, het=False, zip=False)
CONDS = {"base": {}, "w_bal": dict(w=(1 / 3, 1 / 3, 1 / 3)), "w_rare": dict(w=(0.7, 0.2, 0.1)), "cov_sph": dict(rho=0.0),
         "cov_het": dict(het=True), "n600": dict(n=600), "n2400": dict(n=2400), "zip": dict(zip=True)}
DELTAS = {"base": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]}
for c in CONDS:
    DELTAS.setdefault(c, [0.0, 2.0, 4.0, 6.0, 8.0])
OUTF = out("sim_control2.pkl")

def design(cond):
    p = dict(BASE, **CONDS[cond]); cov = (1 - p["rho"]) * np.eye(D) + p["rho"] * np.ones((D, D)); L = np.linalg.cholesky(cov)
    Q_, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(D, 2)))
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    return p, cov, (tri @ Q_.T) @ L.T      # centres at unit Mahalanobis distance from each other

def draw(cond, delta, rng):
    p, cov, centres = design(cond)
    g = rng.choice(3, size=p["n"], p=p["w"])
    X = rng.multivariate_normal(np.zeros(D), cov, size=p["n"])
    if p["het"]: X = X * np.sqrt(np.array([0.5, 1.0, 2.0]))[g][:, None]
    X = X + delta * centres[g]
    if p["zip"]: X = np.log1p(rng.poisson(np.exp(0.5 + X)))
    return X, g

def run(job):
    cond, delta, rep = job; t0 = time.time()
    off = 0 if cond == "base" else 1_000_000 * list(CONDS).index(cond)
    rng = np.random.default_rng(10_000 + 97 * rep + int(10 * delta) + off)
    Xs_raw, gs = draw(cond, delta, rng); Xt_raw, gt = draw(cond, delta, rng)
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
            rows.append(dict(cond=cond, delta=delta, rep=rep, algo=algo, kappa=kappa, ks=ks, kt=kt, R=R, R_half=es[ks]["rhalf"],
                             truth=adjusted_rand_score(et[kt]["labels"], gt), Delta_g=R - vg.mean(), Delta_c=R - vc.mean(),
                             p_g=(1 + (vg >= R).sum()) / (QS + 1), p_c=(1 + (vc >= R).sum()) / (QS + 1)))
    return rows, job, round(time.time() - t0, 1)

def summarize(S):
    g = S.groupby(["cond", "delta"])
    summ = g.agg(R=("R", "median"), R_half=("R_half", "median"), Delta_c=("Delta_c", "median"),
                 distinct_g=("p_g", lambda p: 100 * (p < .05).mean()), distinct_c=("p_c", lambda p: 100 * (p < .05).mean()),
                 truth=("truth", "median")).round(3)
    k3 = S[S.kappa != "fixed4"].groupby(["cond", "delta"]).ks.apply(lambda k: 100 * (k == 3).mean()).round(1).rename("k3_datadriven")
    return summ.join(k3).reset_index()

if __name__ == "__main__":
    done = pickle.load(open(OUTF, "rb")) if os.path.exists(OUTF) else []
    finished = {(r["cond"], r["delta"], r["rep"]) for r in done}
    jobs = [(c, d, r) for c in CONDS for d in DELTAS[c] for r in range(REPS)]
    # largest jobs first so that the two workers finish together
    jobs = sorted([j for j in jobs if j not in finished], key=lambda j: -dict(BASE, **CONDS[j[0]])["n"])
    stop_after = float(os.environ.get("STOP_AFTER", "inf")); t0 = time.time(); pool = Pool(int(os.environ.get("SIM_PROCS", "2")))
    print(f"extended positive control: {len(jobs)} jobs to do", flush=True)
    try:
        for i, (rows, key, dt) in enumerate(pool.imap_unordered(run, jobs), 1):
            done += rows; pickle.dump(done, open(OUTF, "wb")); el = time.time() - t0
            print(f"{i}/{len(jobs)} {key} {dt}s  elapsed {el/60:.1f} min  est. remaining {el/i*(len(jobs)-i)/60:.1f} min", flush=True)
            if el > stop_after: print("time budget reached; run again to continue", flush=True); break
    finally:
        pool.terminate(); pool.join()
    S = pd.DataFrame(done)
    if len(S) and len({(r["cond"], r["delta"], r["rep"]) for r in done}) == sum(len(DELTAS[c]) * REPS for c in CONDS):
        summ = summarize(S); print(summ.to_string())
        json.dump({"summary": summ.to_dict("records"), "reps": REPS, "Q": QS}, open(out("sim_control2.json"), "w"), indent=1)
