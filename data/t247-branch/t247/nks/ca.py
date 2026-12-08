"""Vectorized cellular automata (elementary, general radius-r, 5-neighbour totalistic) + Wolfram-class features.
All numpy, deterministic in seed. SIMULATION (computational experiment, no hardware)."""
import lzma
import numpy as np


def rule_tables(rules, r=1):
    """Wolfram numbering: new = (rule >> idx) & 1, idx = sum_j x[i-r+j] << (2r-j)."""
    K = 2 ** (2 * r + 1)
    rules = np.asarray(rules, dtype=object)
    return np.array([[(int(q) >> k) & 1 for k in range(K)] for q in rules], dtype=np.uint8)


def neigh_index(x, r=1):
    """x (..., W) uint8 ring -> neighbourhood index (..., W)."""
    idx = np.zeros(x.shape, dtype=np.int64)
    for j in range(2 * r + 1):
        idx |= np.roll(x, r - j, axis=-1).astype(np.int64) << (2 * r - j)
    return idx


def evolve(tables, init, T, r=1):
    """tables (R,K), init (R,W) -> spacetime (T+1,R,W)."""
    x = init.astype(np.uint8)
    out = np.empty((T + 1,) + x.shape, dtype=np.uint8)
    out[0] = x
    for t in range(T):
        x = np.take_along_axis(tables, neigh_index(x, r), axis=1)
        out[t + 1] = x
    return out


def evolve_totalistic(codes, init, T, r=2):
    codes = np.asarray(codes, dtype=np.int64)
    tab = ((codes[:, None] >> np.arange(2 * r + 2)[None]) & 1).astype(np.uint8)
    x = init.astype(np.uint8)
    out = np.empty((T + 1,) + x.shape, dtype=np.uint8)
    out[0] = x
    for t in range(T):
        s = sum(np.roll(x, k, axis=-1).astype(np.int64) for k in range(-r, r + 1))
        x = np.take_along_axis(tab, s, axis=1)
        out[t + 1] = x
    return out


def eca_equiv_min(rule):
    t = [(rule >> k) & 1 for k in range(8)]
    def num(tt): return sum(b << k for k, b in enumerate(tt))
    refl = [t[((k & 1) << 2) | (k & 2) | (k >> 2)] for k in range(8)]
    comp = [1 - t[7 - k] for k in range(8)]
    rc = [1 - refl[7 - k] for k in range(8)]
    return min(num(t), num(refl), num(comp), num(rc))


MINIMAL_ECA = sorted({eca_equiv_min(q) for q in range(256)})  # 88 inequivalent rules


# ----------------------------------------------------------------- features
def lzma_ratio(st):
    """compressed/raw size of a bit spacetime (packed). ~1 for iid fair bits, -> 0 for regular patterns."""
    raw = np.packbits(st.astype(np.uint8).ravel()).tobytes()
    return len(lzma.compress(raw, preset=6)) / max(1, len(raw))


def find_period(st, maxp=128):
    """smallest (p, shift) with last row == roll(row[-1-p], shift) for the last 8 rows; None if none."""
    T, W = st.shape
    for p in range(1, min(maxp, T - 9) + 1):
        a = st[-8:]
        b = st[-8 - p:T - p]
        for s in range(W):
            if np.array_equal(a, np.roll(b, s, axis=1)):
                return p, (s if s <= W // 2 else s - W)
    return None


def damage(tables, init, T, r=1):
    """single-bit perturbation at the centre: returns (front speed, final damage density, mean log-growth rate).
    front speed v = spread width/(2 r t) in light-cone units (1 = maximal); Lyapunov proxy."""
    R, W = init.shape
    pert = init.copy()
    pert[:, W // 2] ^= 1
    a = evolve(tables, init, T, r)
    b = evolve(tables, pert, T, r)
    d = a != b  # (T+1,R,W)
    cnt = d.sum(2)  # (T+1,R)
    pos = np.arange(W)
    width = np.where(d.any(2), (np.where(d, pos, -1).max(2) - np.where(d, pos, W).min(2) + 1), 0)
    v = width[-1] / (2 * r * T + 1)
    dens = cnt[-1] / W
    lam = np.log(np.maximum(cnt[-1], 1)) / T  # damage-count growth (0 if healed)
    return v, dens, lam


def features(tables, r=1, W=200, T=400, seeds=(0, 1, 2), maxp=128, totalistic_codes=None):
    """per-rule features averaged over random initial conditions (density 1/2)."""
    R = tables.shape[0] if totalistic_codes is None else len(totalistic_codes)
    F = dict(uniform=np.zeros(R), periodic=np.zeros(R), period=np.full(R, -1.0), lz=np.zeros(R), v=np.zeros(R),
             dens=np.zeros(R), lam=np.zeros(R), density=np.zeros(R))
    for sd in seeds:
        rng = np.random.default_rng(1000 + sd)
        init = rng.integers(0, 2, (R, W), dtype=np.uint8)
        if totalistic_codes is None:
            st = evolve(tables, init, T, r)
        else:
            st = evolve_totalistic(totalistic_codes, init, T, r)
        tail = st[T // 2:]
        for i in range(R):
            s = tail[:, i]
            u = (s[-1].min() == s[-1].max()) and np.array_equal(s[-1], s[-2])
            F['uniform'][i] += u
            pr = None if u else find_period(s, maxp)
            F['periodic'][i] += (pr is not None) or u
            if pr is not None:
                F['period'][i] = max(F['period'][i], pr[0])
            F['lz'][i] += lzma_ratio(s)
            F['density'][i] += s.mean()
        if totalistic_codes is None:
            v, dens, lam = damage(tables, init, (W - 1) // (2 * r) - 1, r)  # no wrap-around inside the light cone
        else:
            v, dens, lam = np.zeros(R), np.zeros(R), np.zeros(R)
        F['v'] += v; F['dens'] += dens; F['lam'] += lam
    n = len(seeds)
    for k in ('uniform', 'periodic', 'lz', 'v', 'dens', 'lam', 'density'):
        F[k] = F[k] / n
    return F


# classifier thresholds fixed a priori from the definitions (not fit to the reference list):
#   class 1: majority of runs reach a homogeneous fixed point
#   class 2: majority of runs reach a (possibly shifted) cycle within T steps
#   class 3 vs 4 (aperiodic): class 3 = near-incompressible spacetime (lzma ratio >= LZ3); otherwise class 4
#   (structured but aperiodic: compressible yet not cyclic). LZ3 = 0.7 was picked by looking at the reference rules,
#   so validation on them is IN-SAMPLE; run.py also reports a leave-one-out threshold fit. Damage-spreading speed
#   (Lyapunov proxy) is reported as a feature but not used in the decision (it did not separate 3 from 4 here).
LZ3 = 0.7


def classify(F, lz3=None):
    lz3 = LZ3 if lz3 is None else lz3
    R = len(F['lz'])
    c = np.zeros(R, dtype=int)
    for i in range(R):
        if F['uniform'][i] > 0.5:
            c[i] = 1
        elif F['periodic'][i] > 0.5:
            c[i] = 2
        elif F['lz'][i] >= lz3:
            c[i] = 3
        else:
            c[i] = 4
    return c


# Reference labels (Wolfram, A New Kind of Science ch.3/6 and Wolfram 1984 "Universality and complexity in CA"),
# as commonly cited. Class membership of some rules is debated (e.g. 54 is often called class 4 but sometimes
# class 2/"complex"; 18/146 class 3 with defect dynamics; 60/90/150 additive class 3). Used only for validation.
REFERENCE = {
    1: [0, 8, 32, 40, 128, 136, 160, 168],
    2: [4, 108, 170, 2, 24, 56, 184, 15, 51, 204, 1, 3, 5, 6, 7, 9, 11, 13, 19, 23],
    3: [30, 45, 18, 22, 90, 105, 150, 126, 146, 60, 86, 129],
    4: [110, 54, 124, 137, 193],
}
