"""t247 Part 3 cheap nightly families for the t237 overnight engine. SIMULATION, numpy only, Python 3.9 / numpy 1.26 OK.
Contract (same as t237-engine/engine/sims.py): fn(p, seed) -> dict(metric, baseline, hb, feats). < 2 s per call."""
import numpy as np


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _out(m, b, hb, **f):
    return dict(metric=float(m), baseline=float(b), hb=bool(hb), feats=f)


def k_oscmem(p, s):
    """Oscillator associative memory (Kuramoto + 2nd-harmonic injection locking, Hebbian W) vs Hopfield async net on the
    same W. metric/baseline = mean |overlap| with the stored pattern (higher is better)."""
    r = np.random.default_rng(s); N = int(p.get('N', 64)); P = int(p.get('P', 6)); flip = float(p.get('flip', 0.2))
    B = int(p.get('trials', 64)); K2 = float(p.get('K2', 0.3)); steps = int(p.get('steps', 300))
    xi = r.choice([-1.0, 1.0], size=(P, N)); W = xi.T @ xi / N; np.fill_diagonal(W, 0)
    tg = r.integers(P, size=B); x = xi[tg].copy(); x[r.random((B, N)) < flip] *= -1
    th = np.where(x > 0, 0.0, np.pi) + 0.05 * r.standard_normal(x.shape)
    for _ in range(steps):
        c, sn = np.cos(th), np.sin(th)
        th = th + 0.1 * ((sn @ W) * c - (c @ W) * sn - K2 * np.sin(2 * th))
    so = np.where(np.cos(th) >= 0, 1.0, -1.0)
    sh = x.copy()
    for _ in range(8):
        for i in r.permutation(N):
            sh[:, i] = np.where(sh @ W[:, i] >= 0, 1.0, -1.0)
    ov = lambda z: float(np.mean(np.abs(np.sum(xi[tg] * z, 1)) / N))
    return _out(ov(so), ov(sh), True, load=P / N, probe=ov(x))


def k_clocktrack(p, s):
    """Clock phase tracking from noisy complex bursts (random-walk frequency). method: 2nd-order PLL (Kp, Ki=Kp^2/4)
    or 2-state Kalman; baseline: naive moving-average of last M bursts (circular mean). metric = phase RMSE rad (lower better)."""
    r = np.random.default_rng(s); T = int(p.get('T', 1500)); snr = float(p.get('snr_db', 5)); M = int(p.get('M', 8))
    qp, qw = float(p.get('q_phi', 1e-4)), float(p.get('q_w', 1e-6))
    w = p.get('w0', 0.05) + np.cumsum(np.sqrt(qw) * r.standard_normal(T))
    phi = np.cumsum(w) + np.cumsum(np.sqrt(qp) * r.standard_normal(T))
    y = np.exp(1j * phi) + 10 ** (-snr / 20) * (r.standard_normal(T) + 1j * r.standard_normal(T)) / np.sqrt(2)
    z = np.angle(y); est = np.empty(T)
    if p.get('method', 'pll') == 'kalman':
        R = max(0.5 * 10 ** (-snr / 10), 1e-6); x = np.array([z[0], 0.0]); Pm = np.diag([1.0, 0.01])
        F = np.array([[1.0, 1.0], [0.0, 1.0]]); Q = np.diag([qp, qw])
        for k in range(T):
            if k: x = F @ x; Pm = F @ Pm @ F.T + Q
            K = Pm[:, 0] / (Pm[0, 0] + R); x = x + K * _wrap(z[k] - x[0]); Pm = Pm - np.outer(K, Pm[0]); est[k] = x[0]
    else:
        Kp = float(p.get('Kp', 0.1)); Ki = Kp * Kp / 4; ph, f = z[0], 0.0
        for k in range(T):
            if k: ph += f
            e = _wrap(z[k] - ph); ph += Kp * e; f += Ki * e; est[k] = ph
    c = np.cumsum(np.r_[0, y]); ma = np.angle(c[1:] - c[np.maximum(np.arange(T) + 1 - M, 0)])
    rm = lambda e: float(np.sqrt(np.mean(_wrap(e[200:] - phi[200:]) ** 2)))
    return _out(rm(est), rm(ma), False, last=rm(z))


KERNELS = dict(t247_oscmem=k_oscmem, t247_clocktrack=k_clocktrack)

SPECS = [
    dict(id='T247-NAT-01', title='Oscillator associative memory vs Hopfield', source='t247/natural/run.py', rank=60, star=False,
         kernel='t247_oscmem', params={}, feasible=True, note='',
         grid=dict(P=[3, 6, 9, 12], flip=[0.1, 0.2, 0.3], K2=[0.1, 0.3, 0.6], steps=[150, 300]),
         baseline='Hopfield asynchronous sign network on the same Hebbian weights', label='SIMULATION, not hardware'),
    dict(id='T247-NAT-02', title='Clock phase tracking: PLL / Kalman vs moving average', source='t247/natural/run.py', rank=61,
         star=False, kernel='t247_clocktrack', params={}, feasible=True, note='',
         grid=dict(snr_db=[-5, 0, 5, 10, 20], method=['pll', 'kalman'], Kp=[0.05, 0.1, 0.2], M=[4, 8, 16], q_w=[1e-7, 1e-6, 1e-5]),
         baseline='naive circular moving average of the last M burst phasors', label='SIMULATION, not hardware'),
]
