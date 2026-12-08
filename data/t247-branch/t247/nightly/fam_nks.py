"""t247 NKS families for the t237 overnight engine. SIMULATION, not hardware. Self-contained numpy (Python 3.9 /
numpy 1.26 compatible), deterministic in (p, seed), < 1 s per call. Kernel contract as t237 engine/sims.py:
k(p, seed) -> dict(metric, baseline, hb, feats). Plug-in: KERNELS.update(fam_nks.KERNELS) and add SPECS to specs/."""
import math
import numpy as np


def _out(m, b, hb, **f):
    return dict(metric=float(m), baseline=float(b), hb=bool(hb), feats=f)


def _nidx(x, r):
    idx = np.zeros(x.shape, dtype=np.int64)
    for j in range(2 * r + 1):
        idx |= np.roll(x, r - j, axis=-1).astype(np.int64) << (2 * r - j)
    return idx


def _table(rule, r):
    return np.array([(int(rule) >> k) & 1 for k in range(2 ** (2 * r + 1))], dtype=np.uint8)


def k_ca_infer(p, s):
    """Exact ECA rule identification from n noisy (neighbourhood -> next) observations. method: majority vote per
    neighbourhood; baseline: naive first-seen table. mode 'uniform' = random probes, 'trajectory' = watch the rule run
    after a 64-step burn-in. metric = fraction of n_rules random rules recovered exactly (higher is better)."""
    r = np.random.default_rng(s)
    n = int(p.get('n', 256)); noise = float(p.get('noise', 0.05)); mode = p.get('mode', 'uniform')
    nr = int(p.get('n_rules', 16) * p.get('budget', 1)); W = 128
    okm = okb = 0
    for _ in range(nr):
        tab = _table(r.integers(0, 256), 1)
        if mode == 'uniform':
            idx = r.integers(0, 8, n)
        else:
            x = r.integers(0, 2, W).astype(np.uint8); rows = []
            for t in range(64 + n // W + 2):
                nx = tab[_nidx(x, 1)]
                if t >= 64:
                    rows.append(_nidx(x, 1))
                x = nx
            idx = r.permutation(np.concatenate(rows))[:n]
        y = (tab[idx] ^ (r.random(idx.size) < noise)).astype(np.int64)
        ones = np.bincount(idx, weights=y, minlength=8); tot = np.bincount(idx, minlength=8)
        okm += bool((tot > 0).all() and np.array_equal((ones * 2 > tot).astype(np.uint8), tab))
        u, first = np.unique(idx, return_index=True); fs = np.full(8, 2); fs[u] = y[first]
        okb += bool(np.array_equal(fs, tab))
    return _out(okm / nr, okb / nr, True, n=n, noise=noise, mode=mode)


def k_mdl_radius(p, s):
    """Pick the neighbourhood radius (0..3) of an unknown binary CA rule from n noisy one-step observations.
    method: two-part MDL (table bits + n*H2(error)); baseline: max-likelihood (min training error, ties -> smaller r).
    metric = fraction of rules whose radius is chosen correctly."""
    r = np.random.default_rng(s)
    rt = int(p.get('r_true', 2)); n = int(p.get('n', 256)); noise = float(p.get('noise', 0.05))
    nr = int(p.get('n_rules', 10) * p.get('budget', 1)); W = 128; rows = max(1, n // W)
    okm = okb = 0
    for _ in range(nr):
        tab = _table(r.integers(0, 2 ** (2 ** (2 * rt + 1)), dtype=np.int64), rt)
        x = r.integers(0, 2, (rows, W)).astype(np.uint8)
        y = (tab[_nidx(x, rt)] ^ (r.random((rows, W)) < noise)).ravel().astype(np.int64)
        Lm, errs = [], []
        for rr in range(4):
            K = 2 ** (2 * rr + 1); idx = _nidx(x, rr).ravel()
            o = np.bincount(idx, weights=y, minlength=K); tt = np.bincount(idx, minlength=K)
            e = np.minimum(o, tt - o).sum(); errs.append(e); q = e / y.size
            h = 0.0 if q <= 0 or q >= 1 else -(q * math.log2(q) + (1 - q) * math.log2(1 - q))
            Lm.append(K + y.size * h + math.log2(y.size + 1))
        okm += int(np.argmin(Lm)) == rt; okb += int(np.argmin(errs)) == rt
    return _out(okm / nr, okb / nr, True, r_true=rt, n=n, noise=noise)


KERNELS = {'t247_ca_infer': k_ca_infer, 't247_mdl_radius': k_mdl_radius}

SPECS = [
    {"id": "T247-NKS-01", "title": "Exact CA rule identification from noisy observations", "source": "t247/nks",
     "rank": 900, "star": False, "kernel": "t247_ca_infer", "params": {}, "feasible": True, "note": "",
     "grid": {"n": [32, 64, 128, 256, 1024], "noise": [0.0, 0.05, 0.1, 0.2, 0.3], "mode": ["uniform", "trajectory"]},
     "baseline": "naive first-seen lookup table", "label": "SIMULATION, not hardware"},
    {"id": "T247-NKS-02", "title": "MDL radius selection for unknown CA rules", "source": "t247/nks",
     "rank": 901, "star": False, "kernel": "t247_mdl_radius", "params": {}, "feasible": True, "note": "",
     "grid": {"r_true": [1, 2], "n": [64, 256, 1024, 4096], "noise": [0.0, 0.05, 0.1]},
     "baseline": "max-likelihood radius (min training error)", "label": "SIMULATION, not hardware"},
]

if __name__ == '__main__':
    import time
    for k, f in KERNELS.items():
        t = time.perf_counter(); o = f({}, 0); print(k, o, '%.3fs' % (time.perf_counter() - t))
    t = time.perf_counter(); print(k_ca_infer({'mode': 'trajectory', 'n': 1024}, 1), '%.3fs' % (time.perf_counter() - t))
