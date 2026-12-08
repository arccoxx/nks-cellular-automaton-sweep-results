"""t247 part 2: over-specified time-coprocessor state -- ablation + mutual information + 2-RX self-calibration.
EVERYTHING HERE IS SIMULATION (no Pluto+, no ESP32, no RF; receive-only analysis). Deterministic seeds. Zero tokens.
Run: python3.12 t247/theory/run.py   (set T247_PROOF to redirect the proof log)."""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'nightly'))
import numpy as np
import common
import fam_theory as F
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif

LBL = 'SIMULATION'
TRAIN, TEST = list(range(8)), list(range(100, 104))
T_EP, H = 6000, 60
t0 = time.perf_counter()


def term_of(name):
    return name.split('_')[0]


def build(seeds, thermal, faults, h=H):
    X, Y, P, Fm, Ft = [], [], [], [], []
    for s in seeds:
        sm = F.simulate(s, T_EP, thermal, faults, h); x, names = F.features(sm); y, f, p = F.targets(sm)
        X.append(x); Y.append(y); P.append(p); Fm.append(f); Ft.append(sm['ftype'][1:T_EP])
    return dict(X=np.vstack(X), y=np.concatenate(Y), p=np.concatenate(P), f=np.concatenate(Fm), ft=np.concatenate(Ft), names=names)


def cols(names, terms):
    return [i for i, n in enumerate(names) if term_of(n) in terms]


FSETS = {'full(7)': F.TERMS, 'reduced(t,f,phi)': F.REDUCED}
for k in F.TERMS:
    FSETS['-' + k] = tuple(t for t in F.TERMS if t != k)
for k in ('power', 'energy', 'information', 'uncertainty'):
    FSETS['reduced+' + k] = F.REDUCED + (k,)
FSETS['-power-energy'] = ('time', 'frequency', 'phase', 'information', 'uncertainty')
FSETS['-information-uncertainty'] = ('time', 'frequency', 'phase', 'power', 'energy')


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


res = dict(label=LBL, note='SIMULATION of a 2-RX receive-only Pluto+ + clock + ESP32 node; not hardware', H=H,
           train_seeds=TRAIN, test_seeds=TEST, epochs_per_run=T_EP, taskA={}, taskB={}, mi={}, selfcal={})

# ---------------- Task A: predict H-step time-error increment -------------------------------------------------------
for thermal in (1, 0):
    for faults in (0.0, 0.02):
        cond = f'thermal={thermal},faults={faults}'
        tr, te = build(TRAIN, thermal, faults), build(TEST, thermal, faults)
        pers = rmse(te['p'] - te['y']); meanp = rmse(te['y'] - tr['y'].mean())
        out = dict(persistence=pers, mean_predictor=meanp, sets={})
        for fs, terms in FSETS.items():
            c = cols(tr['names'], terms); out['sets'][fs] = {}
            for mname in ('ridge', 'hgb'):
                tt = time.perf_counter()
                if mname == 'ridge':
                    pr = F.ridge_fit(tr['X'][:, c], tr['y'] - tr['p'])(te['X'][:, c])
                else:
                    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0).fit(tr['X'][:, c], tr['y'] - tr['p'])
                    pr = m.predict(te['X'][:, c])
                e = rmse(pr + te['p'] - te['y']); w = time.perf_counter() - tt
                out['sets'][fs][mname] = e
                common.log(f't247.p2.A.{mname}.{fs}', dict(task='A_dx_H', H=H, cond=cond, model=mname, terms=list(terms),
                           train=TRAIN, test=TEST, T=T_EP), e, pers, w, LBL, metric_name='RMSE ns of H-step time-error increment',
                           baseline_name='persistence (measured frequency x H)', extra=dict(mean_predictor=meanp))
        res['taskA'][cond] = out
        print(cond, 'pers %.1f' % pers, {k: round(v['ridge'], 1) for k, v in out['sets'].items()}, flush=True)
        if faults == 0.0:
            # ---------------- mutual information (kNN, Kraskov-style via sklearn) ------------------------------------
            rng = np.random.default_rng(0); idx = rng.choice(len(tr['y']), 6000, replace=False)
            Xs = tr['X'][idx]; resid = (tr['y'] - tr['p'])[idx]
            red_c = cols(tr['names'], F.REDUCED)
            red_fit = F.ridge_fit(tr['X'][:, red_c], tr['y'] - tr['p'])
            red_res = resid - red_fit(Xs[:, red_c])
            mi_r = mutual_info_regression(Xs, resid, n_neighbors=5, random_state=0)
            mi_c = mutual_info_regression(Xs, red_res, n_neighbors=5, random_state=0)
            mi_raw = mutual_info_regression(Xs, tr['y'][idx], n_neighbors=5, random_state=0)
            mi_null = mutual_info_regression(Xs, rng.permutation(red_res), n_neighbors=5, random_state=0)  # bias floor
            agg = lambda v: {k: float(max(v[i] for i in cols(tr['names'], (k,)))) for k in F.TERMS}
            key = 'taskA' if thermal else 'taskA_control_no_thermal'
            res['mi'][key] = dict(units="nats (max over the term's features)", target_raw=agg(mi_raw),
                                  target_resid_vs_persistence=agg(mi_r), conditional_on_reduced_model=agg(mi_c),
                                  null_floor_permuted=agg(mi_null), per_feature=dict(zip(tr['names'], map(float, mi_c))))
            common.log('t247.p2.MI.' + key, dict(task='A_dx_H', cond=cond, n=6000, k=5), float(sum(agg(mi_c).values())),
                       float(sum(agg(mi_null).values())), 0.0, LBL,
                       metric_name='sum over 7 terms of MI(term; residual of reduced model) nats',
                       baseline_name='same sum with permuted residual (estimator bias floor)', extra=res['mi'][key])
            # ---------------- Task A2: error-bar quality -- predict log|residual| of the reduced model -------------
            def logabs(d, c): return np.log(np.abs(d['y'] - d['p'] - red_fit(d['X'][:, red_c])) + 1.0)
            ltr, lte = logabs(tr, red_c), logabs(te, red_c); base = rmse(lte - ltr.mean()); a2 = {}
            for fs in ('reduced(t,f,phi)', 'reduced+information', 'reduced+uncertainty', 'full(7)'):
                c = cols(tr['names'], FSETS[fs]); tt = time.perf_counter()
                m = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(tr['X'][:, c], ltr)
                e = rmse(m.predict(te['X'][:, c]) - lte); a2[fs] = e
                common.log(f't247.p2.A2.hgb.{fs}', dict(task='A2_logabs_resid', cond=cond, terms=list(FSETS[fs]), train=TRAIN, test=TEST),
                           e, base, time.perf_counter() - tt, LBL, metric_name='RMSE of predicted log(1+|residual ns|)',
                           baseline_name='constant (train mean)')
            res.setdefault('taskA2_errorbars', {})[cond] = dict(constant=base, sets=a2)
            # zero-training error-bar signal: rank correlation of each raw term with |residual| on test runs
            from scipy.stats import spearmanr
            ares = np.abs(te['y'] - te['p'] - red_fit(te['X'][:, red_c])); rho = {}
            for nmf in ('information', 'uncertainty', 'power', 'frequency'):
                rho[nmf] = float(spearmanr(te['X'][:, te['names'].index(nmf)], ares)[0])
                common.log(f't247.p2.A3.spearman.{nmf}', dict(task='A3_rank_error_size', cond=cond, term=nmf, test=TEST), rho[nmf], 0.0,
                           0.0, LBL, metric_name='Spearman rho(term value, |reduced-model residual|)', baseline_name='random ranking (rho=0)')
            res['taskA2_errorbars'][cond]['spearman_term_vs_abs_residual'] = rho
            print('A2', cond, round(base, 3), {k: round(v, 3) for k, v in a2.items()}, flush=True)

# ---------------- Task B: fault detection (thermal on, 2% faults) -------------------------------------------------
tr, te = build(TRAIN, 1, 0.02), build(TEST, 1, 0.02)
nm = tr['names']; iT, iF = nm.index('time_d'), nm.index('frequency')
heur = np.abs(te['X'][:, iT] - te['X'][:, iF])  # naive single-consistency check |dt - f|
heur_auc = float(roc_auc_score(te['f'], heur))
types = {1: 'time_spike', 2: 'phase_slip', 3: 'energy_stuck', 4: 'freq_glitch'}


def recall_at_fpr(score, f, ft, fpr=0.01):
    thr = np.quantile(score[f == 0], 1 - fpr)
    return {types[k]: float((score[ft == k] > thr).mean()) for k in types}


outB = dict(heuristic_auc=heur_auc, constant_auc=0.5, heuristic_recall_at_1pct_fpr=recall_at_fpr(heur, te['f'], te['ft']), sets={})
for fs, terms in FSETS.items():
    c = cols(nm, terms); outB['sets'][fs] = {}
    for mname in ('logreg', 'hgb'):
        tt = time.perf_counter()
        if mname == 'logreg':
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        else:
            m = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        m.fit(tr['X'][:, c], tr['f']); sc = m.predict_proba(te['X'][:, c])[:, 1]
        auc = float(roc_auc_score(te['f'], sc)); rec = recall_at_fpr(sc, te['f'], te['ft']); w = time.perf_counter() - tt
        outB['sets'][fs][mname] = dict(auc=auc, recall_at_1pct_fpr=rec)
        common.log(f't247.p2.B.{mname}.{fs}', dict(task='B_fault_detect', cond='thermal=1,faults=0.02', model=mname,
                   terms=list(terms), train=TRAIN, test=TEST, T=T_EP), auc, heur_auc, w, LBL, metric_name='ROC AUC fault-at-epoch',
                   baseline_name='naive |dtime - frequency| consistency score (constant predictor = 0.5)', extra=dict(recall_at_1pct_fpr=rec))
    print('B', fs, {k: round(v['auc'], 3) for k, v in outB['sets'][fs].items()}, flush=True)
res['taskB'] = outB
rng = np.random.default_rng(1); idx = rng.choice(len(tr['f']), 8000, replace=False)
mib = mutual_info_classif(tr['X'][idx], tr['f'][idx], n_neighbors=5, random_state=0)
res['mi']['taskB'] = {k: float(max(mib[i] for i in cols(nm, (k,)))) for k in F.TERMS}

# ---------------- Task C: 2-RX antenna-spacing self-calibration (receive-only) -----------------------------------
sc_out = {}
for K in (3, 5, 8, 16, 32):
    for pn in (0.05, 0.2, 0.5, 1.0):
        tt = time.perf_counter(); e = []
        for i in range(60):
            est, d = F.selfcal_spacing(K, pn, 7_000_000 + K * 10_000 + int(pn * 1000) * 100 + i); e.append(est - d)
        e = np.array(e); rm = rmse(e); fail = float((np.abs(e) > 0.05).mean()); med = float(np.median(np.abs(e)))
        base = 0.05  # nominal tape-measure spacing, sigma 0.05 wavelength (RMSE by construction)
        sc_out[f'K={K},pn={pn}'] = dict(rmse=rm, median_abs=med, ambiguity_fail_rate=fail, baseline_rmse=base)
        common.log('t247.p2.C.selfcal', dict(task='C_selfcal_spacing', K=K, phase_noise_rad=pn, trials=60), rm, base,
                   time.perf_counter() - tt, LBL, metric_name='RMSE of spacing estimate (wavelengths)',
                   baseline_name='nominal tape-measure spacing sigma 0.05 wavelength',
                   extra=dict(median_abs=med, ambiguity_fail_rate=fail))
res['selfcal'] = sc_out
res['wall_s'] = time.perf_counter() - t0
common.save_json('part2_theory.json', res)
print('wall_s', round(res['wall_s'], 1))

# ---------------- chart ----------------------------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 16})
fig = plt.figure(figsize=(7, 12.4), dpi=160)
fig.text(0.5, 0.985, 'Time coprocessor: which state terms matter?', ha='center', va='top', fontsize=19, weight='bold')
fig.text(0.5, 0.955, 'SIMULATION (not hardware)', ha='center', va='top', fontsize=15, color='#b00020', weight='bold')
ax1 = fig.add_axes([0.30, 0.66, 0.65, 0.25])
A1, A0 = res['taskA']['thermal=1,faults=0.0'], res['taskA']['thermal=0,faults=0.0']
bars = ['persistence', 'reduced(t,f,phi)', 'reduced+power', 'reduced+energy', 'full(7)']
v1 = [A1['persistence']] + [A1['sets'][b]['ridge'] for b in bars[1:]]
v0 = [A0['persistence']] + [A0['sets'][b]['ridge'] for b in bars[1:]]
yy = np.arange(len(bars))
ax1.barh(yy + 0.2, v1, 0.4, color='#d95f02', label='heat moves clock')
ax1.barh(yy - 0.2, v0, 0.4, color='#7570b3', label='control: no heat link')
ax1.set_yticks(yy); ax1.set_yticklabels(['naive', 'time+freq+phase', '+power', '+energy', 'all 7'], fontsize=14)
ax1.invert_yaxis(); ax1.set_xlabel('60-s time-error forecast RMSE (ns)'); ax1.set_xlim(0, 820); ax1.legend(fontsize=12, loc='lower right')
ax1.set_title('Forecast error (lower = better)', fontsize=16)
ax2 = fig.add_axes([0.30, 0.395, 0.65, 0.195])
ft = list(types.values()); B = res['taskB']['sets']
rr = [B['reduced(t,f,phi)']['hgb']['recall_at_1pct_fpr'][k] for k in ft]
rf = [B['full(7)']['hgb']['recall_at_1pct_fpr'][k] for k in ft]
yy = np.arange(len(ft))
ax2.barh(yy + 0.2, rf, 0.4, color='#1b9e77', label='all 7 terms')
ax2.barh(yy - 0.2, rr, 0.4, color='#999999', label='time+freq+phase')
ax2.set_yticks(yy); ax2.set_yticklabels(['time spike', 'phase slip', 'energy stuck', 'freq glitch'], fontsize=14)
ax2.invert_yaxis(); ax2.set_xlim(0, 1.55); ax2.set_xticks([0, .25, .5, .75, 1]); ax2.set_xlabel('faults caught at 1% false alarms'); ax2.legend(fontsize=12, loc='lower right')
ax2.set_title('Fault detection (higher = better)', fontsize=16)
ax3 = fig.add_axes([0.30, 0.165, 0.65, 0.14])
Ks = [3, 5, 8, 16, 32]
ax3.semilogy(Ks, [sc_out[f'K={k},pn=0.2']['rmse'] for k in Ks], 'o-', color='#e7298a', lw=3, label='self-cal, 0.2 rad noise')
ax3.axhline(0.05, color='k', ls='--', lw=2, label='tape measure')
ax3.set_xscale('log'); ax3.set_xticks(Ks); ax3.set_xticklabels([str(k) for k in Ks])
ax3.set_xlabel('# opportunistic sources'); ax3.set_ylabel('spacing err (λ)'); ax3.legend(fontsize=12)
ax3.set_title('2-RX antenna spacing self-cal', fontsize=16)
red, full = A1['sets']['reduced(t,f,phi)']['ridge'], A1['sets']['full(7)']['ridge']
txt = (f"What it is: a 7-term clock state; drop terms, measure.\n"
       f"Why it matters: power+energy cut forecast error {100 * (1 - full / red):.0f}%\n"
       f"(only if heat moves the clock); extra terms catch faults.\n"
       f"Do now: log power+energy with timestamps; self-cal\n"
       f"2-RX spacing from >=8 known transmitters (RX only).")
fig.text(0.03, 0.105, txt, ha='left', va='top', fontsize=14.5)
os.makedirs(common.CHARTS, exist_ok=True)
fig.savefig(os.path.join(common.CHARTS, '02_theory.png')); print('chart saved')
