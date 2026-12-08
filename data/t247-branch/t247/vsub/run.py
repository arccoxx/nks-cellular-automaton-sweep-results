"""t247 Part 4: virtual clock/voltage-tunable subprocessor + outer controllers. SIMULATION ONLY (no real glitching,
no hardware voltage or clock control). Deterministic. Usage: python run.py   (writes results/part4_vsub.json,
charts/04_vsub.png, appends proof lines to common.PROOF)."""
import os, sys, time, json, statistics as st
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402  (sets BelowNormal priority)
import sim, controllers as C  # noqa: E402

LABEL = 'SIMULATION'
TRAIN_EPISODES, EP_LEN, EVAL_EVERY, Q_SEEDS = 2000, 2000, 50, (0, 1, 2)
TEST_SEEDS, TEST_LEN = (9001, 9002, 9003, 9004, 9005), 4000
SCEN = {  # name: (workload, ambient C, aging dVth)
    'S0_train_like': ('A_mixed', 25.0, 0.00),
    'S1_unseen_workload': ('B_bursty', 25.0, 0.00),
    'S2_hot_45C': ('A_mixed', 45.0, 0.00),
    'S3_aged_+40mV': ('A_mixed', 25.0, 0.04),
    'S4_all_shifts': ('B_bursty', 45.0, 0.04),
}
MISS_TARGET = 0.01


def ok(r):
    return r['miss_rate'] <= MISS_TARGET and r['sdc_per_cycle'] < 1e-12


def train_q(seed):
    """Train tabular Q on scenario S0 (workload A, 25 C, fresh die); greedy eval curve on 2 held-out S0 traces."""
    q = C.QLearn(seed); curve = []; evs = [(sim.make_trace('A_mixed', EP_LEN, 8000 + i), 8000 + i) for i in range(2)]
    for ep in range(TRAIN_EPISODES):
        q.learn = True; q.eps = max(0.02, 1 - ep / (0.5 * TRAIN_EPISODES)); q.alpha = 0.1 if ep < 0.5 * TRAIN_EPISODES else 0.03
        s = 100000 * (seed + 1) + ep
        C.run_episode(q, sim.make_trace('A_mixed', EP_LEN, s), s)
        if (ep + 1) % EVAL_EVERY == 0:
            q.learn = False
            rs = [C.run_episode(q, tr, es) for tr, es in evs]
            curve.append(dict(epochs=(ep + 1) * EP_LEN, nJ_per_op=st.mean(r['nJ_per_op'] for r in rs),
                              miss_rate=st.mean(r['miss_rate'] for r in rs), err=st.mean(r['err_per_cycle'] for r in rs),
                              sdc=max(r['sdc_per_cycle'] for r in rs)))
    return seed, q.Q, curve


def make_ctrl(name, qtab=None, seed=0):
    if name == 'nominal_fixed': return C.nominal()
    if name == 'race_to_idle_guard': return C.race_to_idle()
    if name == 'ondemand_guard': return C.OnDemand()
    if name.startswith('static_best_guard'): return C.Fixed(int(name.split('_f')[-1]), C.GUARD_V[int(name.split('_f')[-1])], name)
    if name == 'model_based': return C.ModelBased(seed)
    if name.startswith('qlearn'):
        q = C.QLearn(seed); q.Q = [row[:] for row in qtab]
        if name == 'qlearn_frozen': q.learn = False
        else: q.learn = True; q.eps = 0.02; q.alpha = 0.03
        return q
    raise KeyError(name)


def eval_job(args):
    name, scen, qtab, qseed = args
    wl, ta, ag = SCEN[scen]; out = []
    for ts in TEST_SEEDS:
        tr = sim.make_trace(wl, TEST_LEN, ts)
        if name == 'oracle_reference':
            r = C.run_episode(None, tr, ts, t_amb=ta, aging=ag, oracle=True)
        else:
            r = C.run_episode(make_ctrl(name, qtab, seed=ts + qseed), tr, ts, t_amb=ta, aging=ag)
        out.append(r)
    return name, scen, qseed, out


def mb_learning_curve(seed=7, n=40000, win=250):
    """Model-based controller learns online from the guardband start; windowed nJ/op over one long S0 run."""
    tr = sim.make_trace('A_mixed', n, seed); core = sim.Core(tr, seed); c = C.ModelBased(seed); o = dict(core.last)
    curve = []; e0 = d0 = m0 = a0 = 0.0
    for k in range(n):
        a = c.act(o); o = core.step(*a); c.observe(o, a)
        if (k + 1) % win == 0:
            curve.append(dict(epochs=k + 1, nJ_per_op=1e9 * (core.E - e0) / max((core.done - d0) * 1e6, 1),
                              miss_rate=(core.miss - m0) / max(core.arr - a0, 1e-9)))
            e0, d0, m0, a0 = core.E, core.done, core.miss, core.arr
    return curve


def main():
    t_all = time.perf_counter(); res = dict(label=LABEL, note='SIMULATION ONLY - virtual core, no hardware glitching',
                                           model=sim.__doc__, guard_table_V=[sim.V_LEVELS[v] for v in C.GUARD_V],
                                           f_levels_GHz=sim.F_LEVELS, scenarios=SCEN, miss_target=MISS_TARGET)
    # 1) static best guarded: offline sweep of fixed f (guardband V) on training traces (A, 25 C, fresh)
    t = time.perf_counter(); sweep = {}
    for fi in range(sim.NF):
        rs = [C.run_episode(C.Fixed(fi, C.GUARD_V[fi], 's'), sim.make_trace('A_mixed', TEST_LEN, 700 + s), 700 + s) for s in range(3)]
        sweep[fi] = dict(nJ_per_op=st.mean(r['nJ_per_op'] for r in rs), miss_rate=max(r['miss_rate'] for r in rs))
    feas = [fi for fi in sweep if sweep[fi]['miss_rate'] <= MISS_TARGET]
    best_f = min(feas, key=lambda fi: sweep[fi]['nJ_per_op']); res['static_sweep'] = sweep; res['static_best_f_GHz'] = sim.F_LEVELS[best_f]
    static_name = f'static_best_guard_f{best_f}'
    common.log('vsub_static_sweep', dict(train='A_mixed', seeds=[700, 701, 702], len=TEST_LEN), sweep[best_f]['nJ_per_op'],
               sweep[sim.NF - 1]['nJ_per_op'], time.perf_counter() - t, LABEL, 'nJ/op best fixed f (guard V)', 'nJ/op fixed 2.0GHz guard V',
               extra=dict(best_f_GHz=sim.F_LEVELS[best_f]))
    # 2) Q-learning training (3 seeds in parallel)
    t = time.perf_counter()
    with Pool(len(Q_SEEDS)) as pool:
        trained = pool.map(train_q, Q_SEEDS)
    qtabs = {s: Q for s, Q, _ in trained}; res['q_curves'] = {s: cv for s, _, cv in trained}; t_q = time.perf_counter() - t
    res['mb_curve'] = mb_learning_curve()
    # 3) evaluation grid
    names = ['nominal_fixed', static_name, 'ondemand_guard', 'race_to_idle_guard', 'model_based', 'oracle_reference']
    jobs = [(n, sc, None, 0) for n in names for sc in SCEN]
    jobs += [(n, sc, qtabs[s], s) for n in ('qlearn_frozen', 'qlearn_online') for sc in SCEN for s in Q_SEEDS]
    t = time.perf_counter()
    with Pool(min(12, os.cpu_count() or 4)) as pool:
        outs = pool.map(eval_job, jobs)
    t_eval = time.perf_counter() - t
    table = {}
    for name, sc, qs, rs in outs:
        table.setdefault(sc, {}).setdefault(name, []).extend(rs)
    summ = {}
    for sc in SCEN:
        summ[sc] = {}
        for name, rs in table[sc].items():
            summ[sc][name] = dict(nJ_per_op=st.mean(r['nJ_per_op'] for r in rs), nJ_sd=st.pstdev(r['nJ_per_op'] for r in rs),
                                  miss_rate=st.mean(r['miss_rate'] for r in rs), err_per_cycle=st.mean(r['err_per_cycle'] for r in rs),
                                  sdc_per_cycle=max(r['sdc_per_cycle'] for r in rs), ops_per_J=st.mean(r['ops_per_J'] for r in rs),
                                  feasible=all(ok(r) for r in rs), n_runs=len(rs))
        base = summ[sc]['nominal_fixed']['nJ_per_op']
        for name, m in summ[sc].items():
            m['saving_vs_nominal'] = 1 - m['nJ_per_op'] / base
            common.log(f'vsub_eval_{sc}_{name}', dict(scen=sc, ctrl=name, seeds=list(TEST_SEEDS), len=TEST_LEN,
                                                      train_episodes=TRAIN_EPISODES if name.startswith('q') else 0),
                       m['nJ_per_op'], base, t_eval / len(jobs), LABEL, 'energy per useful op (nJ)', 'nominal fixed 2.0GHz/1.10V nJ/op',
                       extra=dict(miss_rate=m['miss_rate'], err_per_cycle=m['err_per_cycle'], sdc_per_cycle=m['sdc_per_cycle'],
                                  feasible=m['feasible'], ops_per_J=m['ops_per_J']))
    res['eval'] = summ
    # 4) samples to beat each baseline (S0, greedy eval curve; must stay below for the rest of training)
    s0 = summ['S0_train_like']; beat = {}
    for b in ('nominal_fixed', 'ondemand_guard', 'race_to_idle_guard', static_name, 'oracle_reference'):
        bv = s0[b]['nJ_per_op']; per = []
        for s, cv in res['q_curves'].items():
            hit = None
            for i, pt in enumerate(cv):
                if all(p['nJ_per_op'] < bv and p['miss_rate'] <= MISS_TARGET and p['sdc'] < 1e-12 for p in cv[i:]):
                    hit = pt['epochs']; break
            per.append(hit)
        mbh = None
        for i, pt in enumerate(res['mb_curve']):
            if all(p['nJ_per_op'] < bv and p['miss_rate'] <= MISS_TARGET for p in res['mb_curve'][i:]):
                mbh = pt['epochs']; break
        beat[b] = dict(baseline_nJ=bv, qlearn_epochs_per_seed=per, model_based_epochs=mbh)
        common.log(f'vsub_samples_to_beat_{b}', dict(baseline=b, q_seeds=list(Q_SEEDS), eval_every=EVAL_EVERY * EP_LEN),
                   max([p for p in per if p is not None], default=None), bv, t_q, LABEL,
                   'Q-learning epochs until greedy policy stays below baseline (worst seed; None=never)', 'baseline nJ/op',
                   extra=dict(per_seed=per, model_based_epochs=mbh))
    res['samples_to_beat'] = beat
    res['runtime_s'] = dict(q_train=t_q, eval=t_eval, total=time.perf_counter() - t_all)
    common.save_json('part4_vsub.json', res)
    chart(res, static_name)
    print(json.dumps(dict(eval={sc: {n: (round(m['nJ_per_op'], 3), round(m['miss_rate'], 4), f"{m['err_per_cycle']:.1e}",
                                        f"{m['sdc_per_cycle']:.0e}", m['feasible']) for n, m in v.items()} for sc, v in summ.items()},
                          beat=beat, runtime=res['runtime_s']), indent=1, default=str))


def chart(res, static_name):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 16})
    fig = plt.figure(figsize=(7, 12.4), dpi=160)
    fig.text(0.04, 0.975, 'Virtual subprocessor: learned DVFS', fontsize=22, weight='bold', va='top')
    fig.text(0.04, 0.938, 'SIMULATION ONLY - no real glitching', fontsize=15, color='#b00020', weight='bold', va='top')
    lines = ['What it is: a simulated clock/voltage core +', 'an outer controller that learns (f, V) per epoch.',
             'Why it matters: worst-case guardbands waste', 'energy; error-aware control recovers it safely.',
             'What we can do now: run the model-based', 'tuner overnight; it needs no training set.']
    for i, l in enumerate(lines):
        fig.text(0.04, 0.905 - i * 0.028, l, fontsize=15, va='top', weight='bold' if l.startswith('Wh') else 'normal')
    ev = res['eval']; order = ['nominal_fixed', 'ondemand_guard', 'race_to_idle_guard', static_name, 'qlearn_frozen', 'qlearn_online',
                               'model_based', 'oracle_reference']
    lab = {'nominal_fixed': 'nominal (naive)', 'ondemand_guard': 'ondemand', 'race_to_idle_guard': 'race-to-idle',
           static_name: 'static best', 'qlearn_frozen': 'Q-learn frozen', 'qlearn_online': 'Q-learn online',
           'model_based': 'model-based', 'oracle_reference': 'oracle (ref)'}
    ax = fig.add_axes([0.40, 0.40, 0.55, 0.30])
    import numpy as np
    y = np.arange(len(order)); h = 0.38
    a0 = [ev['S0_train_like'][n]['nJ_per_op'] for n in order]; a1 = [ev['S4_all_shifts'][n]['nJ_per_op'] for n in order]
    ax.barh(y - h / 2, a0, h, color='#4c72b0', label='train-like')
    ax.barh(y + h / 2, a1, h, color='#dd8452', label='unseen: bursty+45C+aged')
    for i, n in enumerate(order):
        if not ev['S4_all_shifts'][n]['feasible']:
            ax.text(a1[i] + 0.03, y[i] + h / 2, 'misses!', va='center', fontsize=12, color='#b00020')
    ax.set_yticks(y); ax.set_yticklabels([lab[n] for n in order]); ax.invert_yaxis()
    ax.set_xlabel('energy per useful op (nJ), lower=better'); ax.set_xlim(0, 3.7); ax.legend(fontsize=12, loc='lower right')
    ax.set_title('Energy per op, 5 test seeds', loc='left', fontsize=16)
    ax2 = fig.add_axes([0.16, 0.06, 0.79, 0.24])
    cvs = list(res['q_curves'].values()); xs = [p['epochs'] / 1e6 for p in cvs[0]]
    m = [st.mean(cv[i]['nJ_per_op'] for cv in cvs) for i in range(len(xs))]
    ax2.plot(xs, m, color='#55a868', lw=3, label='Q-learning (greedy, 3 seeds)')
    mb = res['mb_curve']; ax2.plot([p['epochs'] / 1e6 for p in mb], [p['nJ_per_op'] for p in mb], color='#8172b2', lw=2.5, label='model-based (online)')
    for n, c, va in (('nominal_fixed', '#999999', 'bottom'), (static_name, '#c44e52', 'bottom'), ('oracle_reference', 'k', 'top')):
        ax2.axhline(ev['S0_train_like'][n]['nJ_per_op'], ls='--', color=c, lw=1.8)
        ax2.text(3e-4, ev['S0_train_like'][n]['nJ_per_op'], lab[n], ha='left', va=va, fontsize=12, color=c)
    ax2.set_xscale('log'); ax2.set_xlim(2e-4, 6); ax2.set_xlabel('training epochs (millions, log)'); ax2.set_ylabel('nJ / op')
    ax2.set_title('Can the controller learn? (train-like)', loc='left', fontsize=16); ax2.legend(fontsize=11, loc='center left')
    ax2.set_ylim(0.3, max(2.5, ev['S0_train_like']['nominal_fixed']['nJ_per_op'] * 1.1))
    os.makedirs(common.CHARTS, exist_ok=True); fig.savefig(os.path.join(common.CHARTS, '04_vsub.png')); plt.close(fig)


if __name__ == '__main__':
    main()
