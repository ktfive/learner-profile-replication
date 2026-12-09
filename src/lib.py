import numpy as np, warnings
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.stats import rankdata, norm
warnings.filterwarnings("ignore")

KS = [2, 3, 4, 5, 6]

def cohort_mask(c, W, zeta):
    """learners still enrolled on day W (all learners if the data record no withdrawal dates),
    optionally without learners who had no activity in [0, W)"""
    m = np.asarray(c[W].get("enrolled", np.ones(len(c["ids"]), bool))).copy()
    if zeta == "exclude": m &= ~c[W]["inactive"]
    return m

def gauss_like(X, rng):
    """structureless reference 1: multivariate normal with the means and covariance of X"""
    mu = X.mean(0); C = np.cov(X, rowvar=False) + 1e-9 * np.eye(X.shape[1])
    return rng.multivariate_normal(mu, C, size=len(X), method="eigh")

def copula_like(X, rng):
    """structureless reference 2: Gaussian copula that keeps every marginal distribution of X
    (skewness, long tails, zeros) and its rank correlations, but has a single-peaked dependence structure"""
    n, d = X.shape
    Z = norm.ppf((rankdata(X, axis=0) - 0.5) / n)
    Cz = np.nan_to_num(np.corrcoef(Z, rowvar=False)); np.fill_diagonal(Cz, 1.0)
    G = rng.multivariate_normal(np.zeros(d), Cz + 1e-9 * np.eye(d), size=n, method="eigh")
    idx = np.minimum((norm.cdf(G) * n).astype(int), n - 1)
    return np.sort(X, axis=0)[idx, np.arange(d)]

def zparams(X):
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-9] = 1.0
    return mu, sd

def transform(X, tau, params=None):
    if tau == "rank":
        n = len(X)
        return np.column_stack([(rankdata(X[:, j]) - 0.5) / n for j in range(X.shape[1])])
    mu, sd = params if params is not None else zparams(X)
    return (X - mu) / sd

def _kmedoids(X, k, rng, iters=30):
    n = len(X)
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(X)
    # k-medoids++ init
    med = [rng.integers(n)]
    dmin = D[med[0]].copy()
    for _ in range(1, k):
        p = dmin ** 2; p = p / p.sum() if p.sum() > 0 else np.full(n, 1 / n)
        c = rng.choice(n, p=p); med.append(c); dmin = np.minimum(dmin, D[c])
    med = np.array(med)
    for _ in range(iters):
        lab = np.argmin(D[:, med], 1)
        new = med.copy()
        for j in range(k):
            idx = np.where(lab == j)[0]
            if len(idx) == 0: continue
            new[j] = idx[np.argmin(D[np.ix_(idx, idx)].sum(1))]
        if np.array_equal(new, med): break
        med = new
    lab = np.argmin(D[:, med], 1)
    return lab, X[med]

class Model:
    def __init__(self, algo, labels, centers=None, gmm=None):
        self.algo, self.labels, self.centers, self.gmm = algo, labels, centers, gmm
    def predict(self, Y):
        if self.gmm is not None: return self.gmm.predict(Y)
        d = ((Y[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
        return np.argmin(d, 1)

def fit(X, k, algo, seed=0):
    rng = np.random.default_rng(seed)
    if algo == "kmeans":
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        return Model(algo, km.labels_, km.cluster_centers_)
    if algo == "ward":
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        C = np.vstack([X[lab == j].mean(0) for j in range(k)])
        return Model(algo, lab, C)
    if algo == "gmm":
        g = GaussianMixture(n_components=k, covariance_type="diag", n_init=2, reg_covar=1e-3, random_state=seed, max_iter=200).fit(X)
        return Model(algo, g.predict(X), gmm=g)
    if algo == "kmedoids":
        lab, C = _kmedoids(X, k, rng)
        return Model(algo, lab, C)
    raise ValueError(algo)

def comembership_strength(lab_test, pred_test):
    """prediction strength: min over test clusters of share of within-cluster pairs co-assigned by predictor"""
    ps = []
    for j in np.unique(lab_test):
        idx = np.where(lab_test == j)[0]; n = len(idx)
        if n < 2: continue
        cnt = np.bincount(pred_test[idx])
        same = (cnt * (cnt - 1)).sum()
        ps.append(same / (n * (n - 1)))
    return min(ps) if ps else 0.0

def igp(pred_test, Xt):
    """in-group proportion per predicted profile using nearest neighbour in Xt"""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(Xt)
    nb = nn.kneighbors(Xt, return_distance=False)[:, 1]
    vals = []
    for j in np.unique(pred_test):
        idx = pred_test == j
        vals.append(np.mean(pred_test[nb[idx]] == j))
    return float(np.mean(vals)), float(np.min(vals))

def jaccard_boot(X, k, algo, base_labels, B, seed):
    rng = np.random.default_rng(seed); n = len(X)
    gam = np.zeros((B, k))
    for b in range(B):
        idx = rng.choice(n, n, replace=True); u = np.unique(idx)
        m = fit(X[idx], k, algo, seed=seed + b + 1)
        lab_b = np.full(n, -1)
        # labels of unique resampled points (first occurrence)
        first = {}
        for pos, i in enumerate(idx):
            if i not in first: first[i] = m.labels[pos]
        for i, l in first.items(): lab_b[i] = l
        for j in range(k):
            A = set(np.where((base_labels == j))[0]) & set(u)
            if not A: continue
            best = 0.0
            for jj in np.unique(lab_b[u]):
                Bs = set(np.where(lab_b == jj)[0])
                inter = len(A & Bs); uni = len(A | Bs)
                best = max(best, inter / uni if uni else 0)
            gam[b, j] = best
    return float(gam.mean())

def choose_k(entry, kappa):
    if kappa == "fixed4": return 4
    if kappa == "sil": return max(entry, key=lambda k: entry[k]["sil"])
    if kappa == "ps":
        ok = [k for k in sorted(entry) if entry[k]["ps"] >= 0.8]
        return max(ok) if ok else 2
    raise ValueError(kappa)

def jaccard_boot_fast(X, k, algo, base_labels, B, seed):
    """bootstrap stability: mean cluster-wise Jaccard (Hennig, 2007) and mean ARI on the resampled learners"""
    rng = np.random.default_rng(seed); n = len(X); vals = []; aris = []
    for b in range(B):
        idx = rng.choice(n, n, replace=True)
        m = fit(X[idx], k, algo, seed=seed + b + 1)
        u, first = np.unique(idx, return_index=True)
        lb = m.labels[first]; la = base_labels[u]
        kb = lb.max() + 1; ka = k
        M = np.zeros((ka, kb)); np.add.at(M, (la, lb), 1)
        sa = M.sum(1, keepdims=True); sb = M.sum(0, keepdims=True)
        J = M / np.maximum(sa + sb - M, 1)
        g = J.max(1)[sa[:, 0] > 0]
        vals.append(g.mean()); aris.append(adjusted_rand_score(la, lb))
    return float(np.mean(vals)), float(np.mean(aris))

def seed_stability(X, k, algo, R):
    labs = [fit(X, k, algo, seed=100 + r).labels for r in range(R)]
    a = [adjusted_rand_score(labs[i], labs[j]) for i in range(R) for j in range(i + 1, R)]
    return float(np.mean(a))
