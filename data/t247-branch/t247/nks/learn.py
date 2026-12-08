"""Learnability bounds for radius-r binary CA rules + empirical comparison: lookup/majority vs matched-size nets."""
import math
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from ca import evolve

warnings.filterwarnings('ignore', category=ConvergenceWarning)


def bounds(r, eps=0.01, delta=0.05):
    K = 2 ** (2 * r + 1)
    lnH = K * math.log(2)
    return dict(r=r, K=K, log2H=K,
                pac_eps_delta=(lnH + math.log(1 / delta)) / eps,  # realizable finite-class (Occam) bound
                coupon_mean=K * sum(1 / k for k in range(1, K + 1)),  # E[uniform draws to see all K neighbourhoods]
                cover_delta=math.log(K / delta) / -math.log(1 - 1 / K),  # P(any unseen) <= delta (union bound)
                eps=eps, delta=delta)


def bits(idx, r):
    d = 2 * r + 1
    return ((idx[:, None] >> np.arange(d - 1, -1, -1)[None]) & 1).astype(np.float64)


def nparams(method, r):
    d = 2 * r + 1
    if method == 'lookup':
        return 2 ** d
    if method == 'logreg':
        return d + 1
    if method in ('majority_class', 'persistence'):
        return 1
    h = int(method.split('_h')[1])
    return d * h + 2 * h + 1


def fit_predict(method, Xtr, ytr, Xall, seed):
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xall), ytr[0] if len(ytr) else 0, dtype=np.uint8)
    if method == 'logreg':
        m = LogisticRegression(C=100.0, max_iter=2000)
    else:
        m = MLPClassifier(hidden_layer_sizes=(int(method.split('_h')[1]),), activation='tanh', solver='lbfgs',
                          alpha=1e-4, max_iter=3000, random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict(Xall).astype(np.uint8)


def rollout_acc(true_tab, pred_tab, r, rng, W=128, T=100):
    init = rng.integers(0, 2, (1, W), dtype=np.uint8)
    a = evolve(true_tab[None], init, T, r)
    b = evolve(pred_tab[None].astype(np.uint8), init, T, r)
    return float((a[1:] == b[1:]).mean())


BASE = ['majority_class', 'persistence']


def compare(rules_tabs, r, ns, methods, seeds, rng_seed=0):
    """Training data: n iid uniform neighbourhoods -> true next bit (noise-free). Per method: per-cell accuracy over all
    K neighbourhoods (= accuracy under uniform inputs), exact-recovery rate, 100-step rollout agreement."""
    K = 2 ** (2 * r + 1)
    Xall = bits(np.arange(K), r)
    allm = methods + BASE
    res = {m: {n: dict(acc=[], exact=[], roll=[]) for n in ns} for m in allm}
    for s in seeds:
        rng = np.random.default_rng(rng_seed + 17 * s)
        for ti, tab in enumerate(rules_tabs):
            for n in ns:
                idx = rng.integers(0, K, n)
                y = tab[idx]
                for m in allm:
                    if m == 'lookup':
                        ones = np.bincount(idx, weights=y, minlength=K)
                        tot = np.bincount(idx, minlength=K)
                        pred = np.where(tot > 0, ones * 2 > tot, rng.integers(0, 2, K)).astype(np.uint8)
                    elif m == 'majority_class':
                        pred = np.full(K, int(y.mean() > 0.5), dtype=np.uint8)
                    elif m == 'persistence':
                        pred = ((np.arange(K) >> r) & 1).astype(np.uint8)  # next = current centre cell
                    else:
                        pred = fit_predict(m, bits(idx, r), y, Xall, s)
                    acc = float((pred == tab).mean())
                    res[m][n]['acc'].append(acc)
                    res[m][n]['exact'].append(float(acc == 1.0))
                    res[m][n]['roll'].append(rollout_acc(tab, pred, r, np.random.default_rng(9000 + ti)))
    return res
