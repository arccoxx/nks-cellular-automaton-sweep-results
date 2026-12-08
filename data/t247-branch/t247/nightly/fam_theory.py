"""t247 part 2 nightly family: over-specified time-coprocessor state (SIMULATION, not hardware).

Single source of truth for the state simulator used by t247/theory/run.py. numpy only, Python 3.9 / numpy 1.26 compatible.
Kernels follow the t237 contract: fn(p, seed) -> dict(metric, baseline, hb, feats).

State terms (7): time, frequency, phase, power, energy, information, uncertainty.
Physics: node electrical power heats the crystal (thermal RC), temperature moves frequency (k_T ppb/K), frequency
integrates into time error, carrier phase is time error modulo one carrier period. Reference-link SNR fades; it sets the
information rate and the measurement noise, and an onboard 2-state Kalman filter reports its posterior std (uncertainty).
Units: time ns, frequency ppb (= ns/s), phase rad, power W, energy J (cumulative counter), information bits, uncertainty ns.
"""
import numpy as np

TERMS = ('time', 'frequency', 'phase', 'power', 'energy', 'information', 'uncertainty')
REDUCED = ('time', 'frequency', 'phase')
LAM_NS = 1000.0  # carrier period in ns of the reference tone used for phase (1 MHz tone after down-conversion)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate(seed, T=6000, thermal=True, faults=0.0, H=60):
    """Return dict with per-epoch measured terms, truth, fault mask. Deterministic in (seed, args)."""
    r = np.random.default_rng(seed)
    kT = r.uniform(5, 15) if thermal else 0.0          # ppb / K
    tau = r.uniform(200, 500)                          # thermal time constant, s
    Rth = r.uniform(5, 10)                             # K / W
    y0 = r.uniform(-60, 60)                            # ppb static offset
    Tn = T + H + 1
    # workload power: Markov on/off with long dwell (Pluto+ capture bursts + ESP32 radio duty)
    P = np.empty(Tn); on = 0; lvl = 0.6
    for t in range(Tn):
        if r.random() < (1 / 250.0):
            on = 1 - on; lvl = r.uniform(1.5, 3.0) if on else r.uniform(0.4, 0.8)
        P[t] = lvl
    P = P + 0.03 * r.standard_normal(Tn)
    amb = 22 + 2 * np.sin(2 * np.pi * np.arange(Tn) / r.uniform(8000, 20000) + r.uniform(0, 6.28)) + np.cumsum(0.003 * r.standard_normal(Tn))
    Temp = np.empty(Tn); Temp[0] = amb[0] + Rth * P[0]
    for t in range(1, Tn):
        Temp[t] = Temp[t - 1] + (amb[t - 1] + Rth * P[t - 1] - Temp[t - 1]) / tau
    y = y0 + kT * (Temp - 30) + np.cumsum(0.02 * r.standard_normal(Tn))  # + frequency random walk
    x = np.cumsum(y) + 0.5 * r.standard_normal(Tn)                          # time error (ns), white PM
    # reference link SNR (dB): AR(1) fading + occlusion episodes
    s = np.empty(Tn); s[0] = 15
    for t in range(1, Tn):
        s[t] = 15 + 0.995 * (s[t - 1] - 15) + 0.6 * r.standard_normal()
    occl = np.convolve(r.random(Tn) < 0.002, np.ones(80), 'same') > 0
    s = s - 15 * occl
    snr = 10 ** (s / 10)
    sig_t = 20.0 / np.sqrt(snr / 30.0)       # timestamp noise ns (~20 ns at 15 dB)
    sig_f = 2.0 / np.sqrt(snr / 30.0)        # frequency-estimate noise ppb
    sig_p = 0.05 / np.sqrt(snr / 30.0)       # phase noise rad
    z_time = x + sig_t * r.standard_normal(Tn)
    z_freq = y + sig_f * r.standard_normal(Tn)
    slip = np.zeros(Tn)
    z_pow = P + 0.02 * r.standard_normal(Tn)
    # energy: cumulative coulomb-counter reading (J) = integral of power with its own gain error and read noise
    z_en = np.cumsum(P) * (1 + r.uniform(-0.02, 0.02)) + 0.05 * r.standard_normal(Tn)
    info = 0.5 * np.log2(1 + snr)
    z_info = info + 0.05 * r.standard_normal(Tn)
    # fault injection (each epoch faulty with prob `faults`, type uniform over 4)
    fmask = np.zeros(Tn, bool); ftype = np.zeros(Tn, int)
    if faults > 0:
        fe = np.where(r.random(Tn) < faults)[0]
        for t in fe:
            k = r.integers(4); fmask[t] = True; ftype[t] = k + 1
            if k == 0:   z_time[t] += r.choice([-1, 1]) * r.uniform(150, 600)        # timestamp spike
            elif k == 1: slip[t:] += r.choice([-1, 1]) * np.pi / 2                  # carrier cycle slip (persistent)
            elif k == 2: z_en[t] = z_en[t - 1] if t > 0 else z_en[t]               # energy counter stuck
            else:        z_freq[t] += r.choice([-1, 1]) * r.uniform(20, 60)         # frequency glitch / spoof
    z_ph = wrap(2 * np.pi * x / LAM_NS + slip + sig_p * r.standard_normal(Tn))
    # onboard 2-state KF on (z_time, z_freq) with SNR-driven R -> uncertainty term
    F = np.array([[1, 1], [0, 1.0]]); Q = np.diag([0.25, 4e-4]); m = np.array([z_time[0], z_freq[0]]); C = np.diag([1e4, 1e2])
    unc = np.empty(Tn)
    for t in range(Tn):
        if t:
            m = F @ m; C = F @ C @ F.T + Q
        Rm = np.diag([sig_t[t] ** 2, sig_f[t] ** 2])
        Kg = C @ np.linalg.inv(C + Rm); m = m + Kg @ (np.array([z_time[t], z_freq[t]]) - m); C = (np.eye(2) - Kg) @ C
        unc[t] = np.sqrt(C[0, 0])
    z_unc = unc
    return dict(x=x, y=y, Temp=Temp, z=dict(time=z_time, frequency=z_freq, phase=z_ph, power=z_pow, energy=z_en,
                information=z_info, uncertainty=z_unc), fmask=fmask, ftype=ftype, T=T, H=H)


def features(sim, terms=TERMS):
    """Per term group: value at t and first difference (phase: sin, cos, wrapped diff; time: diff only; energy: 1-s and
    300-s increments of the cumulative counter). Rows t=1..T-1. Every feature uses only that term's own measurements."""
    z = sim['z']; T = sim['T']; cols, names = [], []
    for k in terms:
        v = z[k][:T + 1]
        if k == 'phase':
            cols += [np.sin(v[1:T]), np.cos(v[1:T]), wrap(v[1:T] - v[0:T - 1])]; names += ['phase_sin', 'phase_cos', 'phase_d']
        elif k == 'time':
            cols += [v[1:T] - v[0:T - 1]]; names += ['time_d']  # absolute time error is a nuisance offset; only increments generalize
        elif k == 'energy':  # cumulative counter: 1-s increment (~ power) and trailing 300-s window (~ thermal state)
            t = np.arange(1, T)
            cols += [v[1:T] - v[0:T - 1], v[t] - v[np.maximum(t - 300, 0)]]; names += ['energy_d', 'energy_300']
        else:
            cols += [v[1:T], v[1:T] - v[0:T - 1]]; names += [k, k + '_d']
    return np.stack(cols, 1), names


def targets(sim):
    """A: horizon-H time-error increment minus persistence (z_freq*H) -> we predict the full increment; B: fault at t."""
    x = sim['x']; T = sim['T']; H = sim['H']; t = np.arange(1, T)
    dxH = x[t + H] - x[t]
    fault = sim['fmask'][1:T].astype(float)
    persist = sim['z']['frequency'][1:T] * H
    return dxH, fault, persist


def ridge_fit(X, y, lam=1e-2):
    mu = X.mean(0); sd = X.std(0) + 1e-12; Z = (X - mu) / sd; ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


def k_state_ablation(p, s):
    """Ridge (residual over persistence, trained on 3 runs) on all 7 terms vs naive persistence (z_freq*H) for the
    H-step time-error increment, tested on a 4th unseen run. feats.reduced = same model on time+frequency+phase."""
    T = int(p.get('T', 2000) * p.get('budget', 1)); H = int(p.get('H', 60)); th = bool(p.get('thermal', 1)); fr = p.get('faults', 0.0)
    trs = [simulate(s * 10 + i, T, th, fr, H) for i in range(3)]; te = simulate(s * 10 + 7, T, th, fr, H)
    ytr = np.concatenate([targets(t)[0] - targets(t)[2] for t in trs]); yte, _, pte = targets(te)
    def fit(terms):
        X = np.vstack([features(t, terms)[0] for t in trs]); f = ridge_fit(X, ytr)
        return rmse(f(features(te, terms)[0]) + pte - yte)
    full = fit(TERMS); red = fit(REDUCED)
    return dict(metric=full, baseline=rmse(pte - yte), hb=False, feats=dict(reduced=red, units='ns', thermal=float(th)))


def selfcal_spacing(K, phase_noise, seed, d_true=None, lam=1.0):
    """2-RX receive-only self-calibration: K opportunistic sources at known bearings; wrapped phase difference
    dpsi = 2*pi*d*sin(theta)/lam + psi0 + noise. Grid + refine over d of the circular coherence (psi0 profiled out)."""
    r = np.random.default_rng(seed)
    d = r.uniform(0.3, 1.5) if d_true is None else d_true  # in wavelengths (ambiguous beyond 0.5)
    psi0 = r.uniform(-np.pi, np.pi)
    th = r.uniform(-np.pi / 2.2, np.pi / 2.2, K)
    dpsi = wrap(2 * np.pi * d * np.sin(th) / lam + psi0 + phase_noise * r.standard_normal(K))
    grid = np.linspace(0.05, 2.0, 3901)
    coh = np.abs(np.exp(1j * (dpsi[None] - 2 * np.pi * grid[:, None] * np.sin(th)[None] / lam)).mean(1))
    g = grid[int(np.argmax(coh))]
    fine = np.linspace(g - 0.001, g + 0.001, 201)
    cf = np.abs(np.exp(1j * (dpsi[None] - 2 * np.pi * fine[:, None] * np.sin(th)[None] / lam)).mean(1))
    return float(fine[int(np.argmax(cf))]), float(d)


def k_selfcal(p, s):
    """Antenna-spacing self-calibration error (wavelengths, RMSE over trials) vs naive nominal tape-measure guess (d_nom
    = true +/- 0.05 lambda, and psi0 ignored). Lower is better."""
    K = int(p.get('K', 8)); pn = p.get('phase_noise', 0.2); n = int(20 * p.get('budget', 1)); r = np.random.default_rng(s)
    e, b = [], []
    for i in range(n):
        est, d = selfcal_spacing(K, pn, s * 1000 + i); e.append(est - d); b.append(0.05 * r.standard_normal())
    return dict(metric=rmse(np.array(e)), baseline=rmse(np.array(b)), hb=False, feats=dict(units='wavelengths', K=float(K)))


KERNELS = {'t247_state_ablation': k_state_ablation, 't247_selfcal': k_selfcal}
SPECS = [
    dict(id='T247-THY-01', title='Over-specified time state: 7-term ridge vs persistence (and vs reduced 3-term)', rank=50, star=False,
         kernel='t247_state_ablation', params={}, feasible=True, note='feats.reduced = time+frequency+phase model RMSE',
         grid=dict(thermal=[0, 1], faults=[0.0, 0.02], H=[10, 60, 300]),
         baseline='persistence: measured frequency x horizon', label='SIMULATION, not hardware'),
    dict(id='T247-THY-02', title='2-RX receive-only antenna spacing self-calibration from opportunistic sources', rank=60, star=False,
         kernel='t247_selfcal', params={}, feasible=True, note='no TX; sources at known bearings',
         grid=dict(K=[3, 5, 8, 16, 32], phase_noise=[0.05, 0.2, 0.5, 1.0]),
         baseline='nominal tape-measure spacing (sigma 0.05 wavelength)', label='SIMULATION, not hardware'),
]
