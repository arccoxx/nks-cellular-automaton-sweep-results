"""t247 Part 3 -- natural computation. ALL RESULTS ARE SIMULATION (numpy, deterministic seeds, zero tokens).
Usage: python run.py   (logs to t247/proof.jsonl unless T247_PROOF is set; writes results/part3_natural.json and
charts/03_natural.png). Runtime ~1-3 min on the rig (BelowNormal priority via common)."""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import common  # noqa: E402
import natlib as L  # noqa: E402

LAB = 'SIMULATION'
T0 = time.perf_counter()
RES = dict(label=LAB, a_assoc_memory=[], b_association=[], c_clock=[])


def part_a():
    N, trials, mems = 100, 100, 5  # 5 independent memory draws x 100 probes each
    for P in (4, 8, 12, 14, 16, 20):
        for flip in (0.1, 0.2, 0.3):
            seed = 1000 + 10 * P + int(flip * 10)
            ov = {k: [] for k in ('osc', 'hopfield', 'nn', 'probe')}
            to = th = tn = 0.0
            for m in range(mems):
                r = np.random.default_rng(seed * 100 + m)
                xi, W = L.make_memory(N, P, r)
                tg, x = L.probes(xi, flip, trials, r)
                so, t1 = L.timed(L.osc_retrieve, W, x, np.random.default_rng(seed * 100 + m + 50))
                sh, t2 = L.timed(L.hopfield_retrieve, W, x, np.random.default_rng(seed * 100 + m + 70))
                sn, t3 = L.timed(L.nn_retrieve, xi, x)
                to += t1; th += t2; tn += t3
                for k, s_ in (('osc', so), ('hopfield', sh), ('nn', sn), ('probe', x)):
                    ov[k].append(L.overlap(xi, tg, s_))
            ov = {k: np.concatenate(v) for k, v in ov.items()}
            row = dict(N=N, P=P, load=P / N, flip=flip, seed=seed, memories=mems, probes_per_memory=trials,
                       **{f'overlap_{k}': float(v.mean()) for k, v in ov.items()},
                       **{f'perfect_{k}': float((v == 1).mean()) for k, v in ov.items()},
                       wall_osc=to, wall_hopfield=th, wall_nn=tn)
            RES['a_assoc_memory'].append(row)
            common.log(f'p3a_oscmem_P{P}_f{flip}', dict(N=N, P=P, flip=flip, trials=trials, memories=mems, seed=seed, K2=0.3, steps=400),
                       row['overlap_osc'], row['overlap_hopfield'], to + th + tn, LAB,
                       metric_name='mean |overlap| oscillator (Kuramoto+SHIL) retrieval',
                       baseline_name='mean |overlap| Hopfield async sign net (same Hebbian W)',
                       extra=dict(nn=row['overlap_nn'], probe_no_cleanup=row['overlap_probe']))


def part_b():
    C = 16
    for T in (2, 5, 10, 20, 50, 100, 200):
        a_s, a_c1, a_c20, wall = [], [], [], 0.0
        for sd in range(10):
            r = np.random.default_rng(2000 + 37 * T + sd)
            ts, ch, grp = L.spike_streams(T, r, C=C)
            w, t1 = L.timed(L.stdp_learn, ts, ch, C)
            wall += t1
            a_s.append(L.pair_auc(w, grp))
            a_c1.append(L.pair_auc(L.corr_learn(ts, ch, C, T, 1.0), grp))
            a_c20.append(L.pair_auc(L.corr_learn(ts, ch, C, T, 0.02), grp))
        row = dict(T_s=T, auc_stdp=float(np.mean(a_s)), auc_corr_1s=float(np.mean(a_c1)),
                   auc_corr_20ms=float(np.mean(a_c20)), sd_stdp=float(np.std(a_s)), seeds=10, events_per_s=float(len(ts) / T))
        RES['b_association'].append(row)
        common.log(f'p3b_assoc_T{T}', dict(C=C, G=4, T=T, tau=0.02, seeds=10, lam_g=2.0, p_join=0.6, lam_b=4.0),
                   row['auc_stdp'], row['auc_corr_1s'], wall, LAB,
                   metric_name='pair AUC (same-group detection), online pulse-coupled STDP-like Hebbian learner',
                   baseline_name='pair AUC, Pearson correlation matrix of 1 s binned counts (plain sensor-rate baseline)',
                   extra=dict(auc_corr_20ms_matched_bin=row['auc_corr_20ms']))
    # sample efficiency: seconds of data to reach AUC >= 0.95 (linear interp in log T)
    def t95(key):
        rows = RES['b_association']
        for a, b in zip(rows, rows[1:]):
            if a[key] < 0.95 <= b[key]:
                f = (0.95 - a[key]) / (b[key] - a[key] + 1e-12)
                return float(np.exp(np.log(a['T_s']) + f * (np.log(b['T_s']) - np.log(a['T_s']))))
            if a[key] >= 0.95:
                return float(a['T_s'])
        return None
    RES['b_T_to_auc95_s'] = {k: t95(k) for k in ('auc_stdp', 'auc_corr_1s', 'auc_corr_20ms')}


def part_c():
    T = 3000
    for snr in (-10, -5, 0, 5, 10, 20, 30):
        # tune PLL gain and moving-average length on a separate tuning seed (fair: KF/PF get the true model)
        phi, y = L.clock_sim(T, snr, np.random.default_rng(9000 + snr))
        Kp = min((0.02, 0.05, 0.1, 0.2, 0.4, 0.7), key=lambda k: L.crmse(L.est_pll(y, k), phi))
        M = min((1, 2, 4, 8, 16, 32), key=lambda m: L.crmse(L.est_ma(y, m), phi))
        acc = {k: [] for k in ('last', 'ma', 'kalman', 'pf', 'pll')}
        wall = {k: 0.0 for k in acc}
        for sd in range(3):
            seed = 3000 + 100 * sd + snr
            phi, y = L.clock_sim(T, snr, np.random.default_rng(seed))
            for k, f, a in (('last', L.est_last, (y,)), ('ma', L.est_ma, (y, M)), ('kalman', L.est_kalman, (y, snr)),
                            ('pf', L.est_pf, (y, snr, np.random.default_rng(seed + 1))), ('pll', L.est_pll, (y, Kp))):
                e, t = L.timed(f, *a)
                acc[k].append(L.crmse(e, phi)); wall[k] += t
        row = dict(snr_db=snr, T=T, seeds=3, pll_Kp=Kp, ma_M=M,
                   **{f'rmse_{k}': float(np.mean(v)) for k, v in acc.items()},
                   **{f'us_per_step_{k}': 1e6 * wall[k] / (3 * T) for k in acc})
        row['best_naive'] = min(row['rmse_last'], row['rmse_ma'])
        RES['c_clock'].append(row)
        for k, nm in (('kalman', '2-state Kalman (wrapped innovation)'), ('pf', 'particle filter 1000 particles, complex likelihood'),
                      ('pll', f'2nd-order PLL oscillator, Kp={Kp} (tuned)')):
            common.log(f'p3c_clock_{k}_snr{snr}', dict(T=T, snr_db=snr, seeds=3, method=k, Kp=Kp, M=M, q_phi=1e-4, q_w=1e-6, w0=0.05),
                       row[f'rmse_{k}'], row['best_naive'], wall[k], LAB,
                       metric_name=f'circular phase RMSE rad, {nm}',
                       baseline_name='best naive: min(last measurement, tuned moving average)',
                       extra=dict(us_per_step=row[f'us_per_step_{k}'], rmse_last=row['rmse_last'], rmse_ma=row['rmse_ma']))


def chart():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 17, 'axes.labelsize': 16, 'legend.fontsize': 13,
                         'xtick.labelsize': 14, 'ytick.labelsize': 14})
    fig = plt.figure(figsize=(7, 12.4), dpi=160)
    fig.text(0.5, 0.985, 'Natural computation  [SIMULATION]', ha='center', va='top', fontsize=20, weight='bold')
    txt = ('What it is: oscillators & Bayes filters\n  doing memory, learning, clock tracking.\n'
           'Why it matters: cheap timing/sensing\n  primitives for Pluto+/ESP32.\n'
           'What we can do now: PLL/Kalman clock\n  tracking; oscillators != free lunch.')
    fig.text(0.04, 0.955, txt, ha='left', va='top', fontsize=15, linespacing=1.25)
    gs = fig.add_gridspec(3, 1, top=0.78, bottom=0.05, hspace=0.62, left=0.17, right=0.96)
    a = [r for r in RES['a_assoc_memory'] if r['flip'] == 0.2]
    ax = fig.add_subplot(gs[0])
    load = [r['load'] for r in a]
    ax.plot(load, [r['overlap_osc'] for r in a], 'o-', lw=3, label='oscillators')
    ax.plot(load, [r['overlap_hopfield'] for r in a], 's--', lw=3, label='Hopfield')
    ax.plot(load, [r['overlap_nn'] for r in a], ':', lw=3, c='gray', label='nearest-nbr')
    ax.set_title('(a) memory recall, 20% bits flipped'); ax.set_xlabel('load P/N'); ax.set_ylabel('overlap')
    ax.legend(loc='lower left'); ax.grid(alpha=.3)
    b = RES['b_association']
    ax = fig.add_subplot(gs[1])
    T = [r['T_s'] for r in b]
    ax.semilogx(T, [r['auc_stdp'] for r in b], 'o-', lw=3, label='STDP-like Hebb')
    ax.semilogx(T, [r['auc_corr_1s'] for r in b], 's--', lw=3, label='corr, 1 s bins')
    ax.semilogx(T, [r['auc_corr_20ms'] for r in b], '^:', lw=3, label='corr, 20 ms bins')
    ax.set_title('(b) learn which sensors co-fire'); ax.set_xlabel('seconds of data'); ax.set_ylabel('pair AUC')
    ax.legend(loc='lower right'); ax.grid(alpha=.3)
    c = RES['c_clock']
    ax = fig.add_subplot(gs[2])
    s = [r['snr_db'] for r in c]
    for k, st, nm in (('kalman', 'o-', 'Kalman'), ('pf', 'D-', 'particle'), ('pll', 's-', 'PLL osc'), ('best_naive', 'x:', 'best naive')):
        ax.semilogy(s, [r[k] if k == 'best_naive' else r[f'rmse_{k}'] for r in c], st, lw=3, label=nm)
    ax.set_title('(c) clock phase tracking'); ax.set_xlabel('SNR per burst (dB)'); ax.set_ylabel('RMSE (rad)')
    ax.legend(loc='lower left', ncol=2); ax.grid(alpha=.3, which='both')
    os.makedirs(common.CHARTS, exist_ok=True)
    fig.savefig(os.path.join(common.CHARTS, '03_natural.png'))
    plt.close(fig)


if __name__ == '__main__':
    part_a(); part_b(); part_c()
    RES['runtime_s'] = time.perf_counter() - T0
    common.save_json('part3_natural.json', RES)
    chart()
    print(f'part3 done in {time.perf_counter() - T0:.1f} s')
