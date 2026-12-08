"""t247 PART 5 - NKS tooling. Deterministic; one proof line per experiment config. Run: python3.12 t247/nks/run.py
(a) explorer + Wolfram-class auto-classifier (ECA 256, 5-neighbour totalistic 64, 2-tag rewrite systems 196)
(b) rule inference from noisy data (majority vote vs first-seen baseline; MDL radius selection vs max-likelihood)
(c) learnability bounds (PAC / coupon / cover) vs lookup, logistic regression and matched-size MLPs.
Everything is SIMULATION (computational experiments) except explorer throughput (MEASURED wall clock on this PC)."""
import os
import sys
import time
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402  (sets BelowNormal priority)
import ca, infer, learn, rewrite  # noqa: E402

T0 = time.perf_counter()
OUT = dict(label='SIMULATION (computational) except explorer throughput = MEASURED', parts={})


def L(exp_id, params, metric, base, wall, label='SIMULATION', mname='', bname='', extra=None):
    common.log(exp_id, params, metric, base, wall, label, mname, bname, extra)


# ======================================================================= (a) explorer
t = time.perf_counter()
tabs = ca.rule_tables(range(256))
F = ca.features(tabs)
cls = ca.classify(F)
wall_a = time.perf_counter() - t
ref = {q: k for k, v in ca.REFERENCE.items() for q in v}
rr = sorted(ref)
y = np.array([ref[q] for q in rr]); p = cls[rr]
acc = float((y == p).mean())
maj = collections.Counter(y).most_common(1)[0]
base_acc = maj[1] / len(y)
conf = np.zeros((4, 4), int)
for a_, b_ in zip(y, p):
    conf[a_ - 1, b_ - 1] += 1
L('p5_eca_classify_insample', dict(W=200, T=400, seeds=3, lz3=ca.LZ3, ref=ca.REFERENCE), acc, base_acc, wall_a,
  mname='accuracy vs textbook class labels (in-sample threshold)', bname='majority-class (always class %d)' % maj[0],
  extra=dict(confusion=conf.tolist(), n_ref=len(y)))
# leave-one-out: re-pick lz3 on the other reference rules (grid), classify the held-out one
grid = np.round(np.arange(0.30, 1.0, 0.025), 3)
Fr = {k: v[rr] for k, v in F.items()}
loo = []
for i in range(len(rr)):
    m = np.ones(len(rr), bool); m[i] = False
    best = max(grid, key=lambda g: ((ca.classify({k: v[m] for k, v in Fr.items()}, g) == y[m]).mean(), -abs(g - 0.7)))
    loo.append(ca.classify({k: v[i:i + 1] for k, v in Fr.items()}, best)[0] == y[i])
loo_acc = float(np.mean(loo))
L('p5_eca_classify_loo', dict(grid=[float(grid[0]), float(grid[-1]), 0.025]), loo_acc, base_acc, 0.0,
  mname='accuracy, leave-one-out lzma threshold', bname='majority-class')
# alternative: damage-spreading speed (Lyapunov proxy) instead of compression for 3-vs-4
pv = np.where(Fr['uniform'] > .5, 1, np.where(Fr['periodic'] > .5, 2, np.where(Fr['v'] >= 0.5, 3, 4)))
v_acc = float((pv == y).mean())
L('p5_eca_classify_lyapunov', dict(v3=0.5), v_acc, base_acc, 0.0, mname='accuracy, damage-speed rule (in-sample)',
  bname='majority-class')
mins = ca.MINIMAL_ECA
dist88 = collections.Counter(int(cls[q]) for q in mins)
dist256 = collections.Counter(int(c) for c in cls)
# MEASURED throughput of the vectorized explorer vs a naive pure-python loop
t = time.perf_counter(); ca.evolve(tabs, np.random.default_rng(5).integers(0, 2, (256, 1024), dtype=np.uint8), 200)
vec_s = time.perf_counter() - t; vec_rate = 256 * 1024 * 200 / vec_s
t = time.perf_counter()
x = [int(b) for b in np.random.default_rng(5).integers(0, 2, 1024)]
tab30 = [(30 >> k) & 1 for k in range(8)]
for _ in range(50):
    x = [tab30[(x[i - 1] << 2) | (x[i] << 1) | x[(i + 1) % 1024]] for i in range(1024)]
py_s = time.perf_counter() - t; py_rate = 1024 * 50 / py_s
L('p5_explorer_throughput', dict(R=256, W=1024, T=200), vec_rate, py_rate, vec_s + py_s, label='MEASURED',
  mname='cell-updates/s numpy vectorized (all 256 rules at once)', bname='cell-updates/s pure-python loop')
# 5-neighbour totalistic (64 codes) vs random general radius-2 tables (64 sampled) - class census
t = time.perf_counter()
Ft = ca.features(None, r=2, totalistic_codes=list(range(64)))
ct = ca.classify(Ft)
rng = np.random.default_rng(77)
rand_r2 = [int(v) for v in rng.integers(0, 2 ** 32, 64, dtype=np.int64)]
Fg = ca.features(ca.rule_tables(rand_r2, r=2), r=2)
cg = ca.classify(Fg)
wall_t = time.perf_counter() - t
dist_tot = collections.Counter(int(c) for c in ct); dist_r2 = collections.Counter(int(c) for c in cg)
L('p5_totalistic_census', dict(r=2, codes=64), float((ct == 4).mean()), float((cg == 4).mean()), wall_t,
  mname='fraction class 4 among 64 totalistic k=2 r=2 codes', bname='fraction class 4 among 64 random r=2 tables',
  extra=dict(totalistic={k: dist_tot[k] for k in range(1, 5)}, random_r2={k: dist_r2[k] for k in range(1, 5)}))
# 2-tag rewrite systems: resolved behaviour within budget vs 10x smaller budget (naive)
t = time.perf_counter()
tag = rewrite.explore(max_steps=3000); tag_small = rewrite.explore(max_steps=300)
wall_tag = time.perf_counter() - t
kinds = collections.Counter(r_['kind'] for r_ in tag)
res_frac = 1 - kinds['open'] / len(tag)
res_small = 1 - collections.Counter(r_['kind'] for r_ in tag_small)['open'] / len(tag)
open_lz = [r_['lz'] for r_ in tag if r_['kind'] in ('open', 'grow')]
irregular = int(sum(z >= 0.9 for z in open_lz))
L('p5_tag_census', dict(family='2-tag over {0,1}, productions len 1..3', init='1011010011', steps=3000),
  res_frac, res_small, wall_tag, mname='fraction of 196 systems resolved (halt/cycle/blow-up) in 3000 steps',
  bname='same with 300 steps', extra=dict(kinds=dict(kinds), open_or_grow_irregular_lz_rel_ge_0p9=irregular))
OUT['parts']['a_explorer'] = dict(
    eca_class_distribution_256={k: dist256[k] for k in range(1, 5)},
    eca_class_distribution_88_minimal={k: dist88[k] for k in range(1, 5)},
    reference=ca.REFERENCE, validation=dict(acc_insample=acc, acc_loo=loo_acc, acc_damage_speed=v_acc,
                                            majority_baseline=base_acc, confusion_rows_true_cols_pred=conf.tolist(),
                                            misclassified={int(q): [int(ref[q]), int(cls[q])] for q in rr if ref[q] != cls[q]}),
    features={int(q): {k: round(float(F[k][q]), 4) for k in ('lz', 'v', 'dens', 'lam', 'period', 'density')} for q in range(256)},
    eca_class={int(q): int(cls[q]) for q in range(256)},
    throughput=dict(numpy_cell_updates_per_s=vec_rate, python_cell_updates_per_s=py_rate, label='MEASURED'),
    totalistic_r2={k: dist_tot[k] for k in range(1, 5)}, random_r2={k: dist_r2[k] for k in range(1, 5)},
    totalistic_class={c: int(ct[c]) for c in range(64)},
    tag=dict(kinds=dict(kinds), resolved_3000=res_frac, resolved_300=res_small, open_irregular=irregular))
print('(a) acc=%.3f loo=%.3f dmg=%.3f base=%.3f  dist88=%s  vec=%.2e py=%.2e  tag=%s  %.0fs' % (
    acc, loo_acc, v_acc, base_acc, dict(dist88), vec_rate, py_rate, dict(kinds), time.perf_counter() - T0), flush=True)

# ======================================================================= (b) inference
inf = {}
for mode in ('uniform', 'trajectory'):
    for noise in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3):
        t = time.perf_counter()
        ns, nb = [], []
        for s in range(3):
            for q in mins:
                ns.append(infer.samples_to_identify(q, noise, np.random.default_rng(10007 * s + q), mode))
                nb.append(infer.samples_to_identify(q, noise, np.random.default_rng(10007 * s + q), mode, first_seen=True))
        idr = float(np.mean([v is not None for v in ns])); idb = float(np.mean([v is not None for v in nb]))
        med = float(np.median([v for v in ns if v is not None])) if any(v is not None for v in ns) else None
        medb = float(np.median([v for v in nb if v is not None])) if any(v is not None for v in nb) else None
        inf['%s_%g' % (mode, noise)] = dict(mode=mode, noise=noise, id_rate=idr, id_rate_first_seen=idb, median_n=med,
                                           median_n_first_seen=medb, max_n=20000, n_rules=len(mins), seeds=3)
        L('p5_infer_%s_noise%g' % (mode, noise), dict(mode=mode, noise=noise, rules='88 minimal ECA', seeds=3, max_n=20000),
          idr, idb, time.perf_counter() - t, mname='exact-identification rate (majority vote, n<=20000)',
          bname='exact-identification rate (first-seen table)', extra=dict(median_n=med, median_n_first_seen=medb))
# which rules are NOT identifiable from their own long-run trajectories (noise 0)?
unid = [q for q in mins if infer.samples_to_identify(q, 0.0, np.random.default_rng(q), 'trajectory') is None]
inf['unidentifiable_from_trajectory_noise0'] = unid
inf['unidentifiable_by_class'] = dict(collections.Counter(int(cls[q]) for q in unid))
inf['class_counts_88'] = {k: dist88[k] for k in range(1, 5)}
# MDL radius selection vs max-likelihood (min training error) baseline
mdl = {}
for r_true in (1, 2):
    for n in (64, 256, 1024, 4096):
        for noise in (0.0, 0.05, 0.1):
            t = time.perf_counter(); okm = okb = 0; R_ = 40
            rng = np.random.default_rng(31 * r_true + n + int(1000 * noise))
            for j in range(R_):
                rule = int(rng.integers(0, 2 ** (2 ** (2 * r_true + 1)), dtype=np.int64))
                tab = ca.rule_tables([rule], r=r_true)
                W = 128; rows = max(1, n // W)
                init = rng.integers(0, 2, (rows, W), dtype=np.uint8)
                nxt = np.take_along_axis(np.repeat(tab, rows, 0), ca.neigh_index(init, r_true), 1)
                nxt = (nxt ^ (rng.random(nxt.shape) < noise)).ravel().astype(np.int64)
                idx_by_r = {r: ca.neigh_index(init, r).ravel() for r in range(4)}
                rsel, _ = infer.mdl_radius(idx_by_r, nxt)
                # baseline: max-likelihood = smallest training error (ties -> smaller r)
                errs = []
                for r in range(4):
                    K = 2 ** (2 * r + 1); o = np.bincount(idx_by_r[r], weights=nxt, minlength=K)
                    tt = np.bincount(idx_by_r[r], minlength=K); errs.append(np.minimum(o, tt - o).sum())
                rml = int(np.argmin(errs))
                okm += rsel == r_true; okb += rml == r_true
            mdl['r%d_n%d_noise%g' % (r_true, n, noise)] = dict(r_true=r_true, n=n, noise=noise, mdl_acc=okm / R_, ml_acc=okb / R_)
            L('p5_mdl_radius_r%d_n%d_noise%g' % (r_true, n, noise), dict(r_true=r_true, n=n, noise=noise, rules=R_, rmax=3),
              okm / R_, okb / R_, time.perf_counter() - t, mname='radius chosen correctly (two-part MDL)',
              bname='radius chosen correctly (max-likelihood / min training error)')
OUT['parts']['b_inference'] = dict(identification=inf, mdl_radius=mdl)
print('(b) done %.0fs unid=%d %s' % (time.perf_counter() - T0, len(unid), inf['unidentifiable_by_class']), flush=True)

# ======================================================================= (c) learnability
lrn = {}
cfgs = [(1, ca.rule_tables(mins), [4, 8, 16, 32, 64, 128, 256, 1024], ['lookup', 'logreg', 'mlp_h2', 'mlp_h8']),
        (2, ca.rule_tables([int(v) for v in np.random.default_rng(2024).integers(0, 2 ** 32, 30, dtype=np.int64)], r=2),
         [16, 32, 64, 128, 256, 512, 2048], ['lookup', 'logreg', 'mlp_h5', 'mlp_h16'])]
for r, rtabs, ns, methods in cfgs:
    t = time.perf_counter()
    res = learn.compare(rtabs, r, ns, methods, seeds=[0, 1])
    wall = time.perf_counter() - t
    b = learn.bounds(r)
    summ = {}
    for m in res:
        summ[m] = dict(params=learn.nparams(m, r), **{str(n): dict(acc=float(np.mean(res[m][n]['acc'])),
                                                                  exact=float(np.mean(res[m][n]['exact'])),
                                                                  rollout=float(np.mean(res[m][n]['roll']))) for n in ns})
    for m in methods:
        for n in ns:
            L('p5_learn_r%d_%s_n%d' % (r, m, n), dict(r=r, method=m, n=n, params=learn.nparams(m, r), rules=len(rtabs), seeds=2),
              summ[m][str(n)]['acc'], max(summ['majority_class'][str(n)]['acc'], summ['persistence'][str(n)]['acc']),
              wall / (len(methods) * len(ns)), mname='per-cell accuracy over all neighbourhoods (noise-free, iid uniform train)',
              bname='best of majority-class / persistence', extra=dict(exact=summ[m][str(n)]['exact'],
                                                                      rollout=summ[m][str(n)]['rollout']))
    lrn['r%d' % r] = dict(bounds=b, ns=ns, methods=methods, results=summ, n_rules=len(rtabs))
    print('(c) r=%d %.0fs' % (r, wall), {m: summ[m][str(ns[-1])]['acc'] for m in summ}, flush=True)
OUT['parts']['c_learnability'] = lrn
OUT['runtime_s'] = time.perf_counter() - T0
common.save_json('part5_nks.json', OUT)

# ======================================================================= chart (phone portrait)
import chart  # noqa: E402
chart.make(OUT)
print('done %.0fs' % (time.perf_counter() - T0))
