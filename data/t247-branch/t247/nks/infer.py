"""Rule inference from observed (noisy) spacetime: majority-vote lookup table + MDL selection of the radius."""
import math
import numpy as np
from ca import neigh_index, evolve, rule_tables


def pairs_from_spacetime(st, r):
    """st (T+1,W) -> (idx (n,), next (n,)) for radius r."""
    return neigh_index(st[:-1], r).ravel(), st[1:].ravel()


def majority_table(idx, nxt, K, rng):
    ones = np.bincount(idx, weights=nxt, minlength=K)
    tot = np.bincount(idx, minlength=K)
    tab = (ones * 2 > tot).astype(np.uint8)
    tie = ones * 2 == tot
    tab[tie] = rng.integers(0, 2, int(tie.sum()))  # unseen or tied entries: coin flip
    return tab, tot


GRID = sorted({int(round(8 * 1.25 ** k)) for k in range(60)})


def samples_to_identify(rule, noise, rng, mode='uniform', max_n=20000, W=256, burn=64, first_seen=False):
    """smallest n on a 1.25x grid at which majority vote recovers the full ECA table, or None (not within max_n).
    mode 'uniform': iid uniform neighbourhoods (best case); 'trajectory': neighbourhoods from the rule's own evolution
    after a burn-in (what a passive observer of a running system sees). The observed next bit is flipped w.p. noise.
    Identified = every neighbourhood observed and the table equals the truth at n and at every larger grid point.
    first_seen=True is the naive baseline: the table keeps the first observed label per neighbourhood."""
    true = rule_tables([rule])[0]
    if mode == 'uniform':
        idx_all = rng.integers(0, 8, max_n)
    else:
        rows = max_n // W + 2
        st = evolve(true[None], rng.integers(0, 2, (1, W), dtype=np.uint8), burn + rows)[burn:, 0]
        idx_all, _ = pairs_from_spacetime(st, 1)
        idx_all = rng.permutation(idx_all)[:max_n]
    nxt_all = (true[idx_all] ^ (rng.random(idx_all.size) < noise)).astype(np.int64)
    grid = [n for n in GRID if n < idx_all.size] + [idx_all.size]
    ok = []
    for n in grid:
        if first_seen:
            tab = np.full(8, 2, dtype=np.int64)
            u, first = np.unique(idx_all[:n], return_index=True)
            tab[u] = nxt_all[first]  # earliest observation wins
            tot = (tab < 2).astype(int)
        else:
            tab, tot = majority_table(idx_all[:n], nxt_all[:n], 8, rng)
        ok.append(bool((tot > 0).all() and np.array_equal(tab, true)))
    # identified at n = first grid point after the LAST failure (stays identified for all larger n tested)
    if not ok[-1]:
        return None
    k = len(ok) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    return grid[k]


def mdl_radius(idx_by_r, nxt, rmax=3):
    """two-part MDL: L(model) = K_r bits (the table); L(data|model) = n*H2(err) + log2(n+1) (error rate coded).
    idx_by_r: dict r -> neighbourhood index array. Returns chosen r and the code lengths."""
    n = nxt.size
    L = {}
    for r in range(rmax + 1):
        K = 2 ** (2 * r + 1)
        ones = np.bincount(idx_by_r[r], weights=nxt, minlength=K)
        tot = np.bincount(idx_by_r[r], minlength=K)
        e = np.minimum(ones, tot - ones).sum() / n
        h = 0.0 if e <= 0 or e >= 1 else -(e * math.log2(e) + (1 - e) * math.log2(1 - e))
        L[r] = K + n * h + math.log2(n + 1)
    return min(L, key=L.get), L
