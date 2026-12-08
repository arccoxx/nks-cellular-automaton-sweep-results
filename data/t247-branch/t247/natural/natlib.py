"""Part 3 natural-computation kernels (SIMULATION, numpy only, deterministic in seed).
(a) oscillator associative memory (Kuramoto + 2nd-harmonic injection locking) vs Hopfield vs nearest-neighbour
(b) spontaneous association learning: pulse-coupled eligibility-trace (STDP-like) Hebbian learner vs correlation matrix
(c) clock phase/frequency tracking: Kalman, particle filter, 2nd-order PLL (oscillator phase code) vs last / moving avg
"""
import time
import numpy as np


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- (a) associative memory
def make_memory(N, P, rng):
    xi = rng.choice([-1.0, 1.0], size=(P, N))
    W = xi.T @ xi / N
    np.fill_diagonal(W, 0.0)
    return xi, W


def probes(xi, flip, trials, rng):
    P, N = xi.shape
    tgt = rng.integers(P, size=trials)
    x = xi[tgt].copy()
    mask = rng.random((trials, N)) < flip
    x[mask] *= -1
    return tgt, x


def osc_retrieve(W, x, rng, K2=0.3, dt=0.1, steps=400, phase_noise=0.05):
    """Kuramoto phase oscillators coupled by the Hebbian matrix, with a 2nd-harmonic (sub-harmonic injection) term
    that binarises phases to {0, pi}. Initial phase encodes the probe. Readout sign(cos theta)."""
    th = np.where(x > 0, 0.0, np.pi) + phase_noise * rng.standard_normal(x.shape)
    for _ in range(steps):
        c, s = np.cos(th), np.sin(th)
        # sum_j W_ij sin(th_j - th_i) = sin_j cos_i ... vectorised via matmul
        drive = (s @ W) * c - (c @ W) * s
        th = th + dt * (drive - K2 * np.sin(2 * th))
    return np.sign(np.cos(th)) + (np.cos(th) == 0)


def hopfield_retrieve(W, x, rng, sweeps=10):
    s = x.copy()
    N = s.shape[1]
    for _ in range(sweeps):
        for i in rng.permutation(N):
            h = s @ W[:, i]
            s[:, i] = np.where(h >= 0, 1.0, -1.0)
    return s


def nn_retrieve(xi, x):
    return xi[np.argmax(x @ xi.T, axis=1)]


def overlap(xi, tgt, s):
    return np.abs(np.sum(xi[tgt] * s, axis=1)) / xi.shape[1]


# ---------------------------------------------------------------- (b) association learning
def spike_streams(T, rng, C=16, G=4, lam_g=2.0, p_join=0.6, jitter=0.005, lam_b=4.0):
    grp = np.repeat(np.arange(G), C // G)
    ts, ch = [], []
    for g in range(G):
        n = rng.poisson(lam_g * T)
        st = rng.uniform(0, T, n)
        for c in np.where(grp == g)[0]:
            m = rng.random(n) < p_join
            ts.append(st[m] + jitter * rng.standard_normal(m.sum()))
            ch.append(np.full(m.sum(), c))
    for c in range(C):
        n = rng.poisson(lam_b * T)
        ts.append(rng.uniform(0, T, n))
        ch.append(np.full(n, c))
    ts = np.concatenate(ts)
    ch = np.concatenate(ch)
    o = np.argsort(ts)
    return ts[o], ch[o].astype(int), grp


def stdp_learn(ts, ch, C, tau=0.02):
    """Online pulse-coupled Hebbian learner: each spike of i potentiates w_ij by the decayed eligibility trace of j
    (nearest-spike STDP, symmetric window). One pass, O(C) per event, no binning, no stored history."""
    w = np.zeros((C, C))
    last = np.full(C, -1e9)
    for t, i in zip(ts, ch):
        w[i] += np.exp(-(t - last) / tau)
        last[i] = t
    w = w + w.T
    np.fill_diagonal(w, 0)
    return w


def corr_learn(ts, ch, C, T, bin_s):
    nb = max(2, int(np.ceil(T / bin_s)))
    X = np.zeros((C, nb))
    np.add.at(X, (ch, np.minimum((ts / bin_s).astype(int), nb - 1)), 1)
    X = X - X.mean(1, keepdims=True)
    sd = np.sqrt((X ** 2).sum(1)) + 1e-12
    R = (X @ X.T) / np.outer(sd, sd)
    np.fill_diagonal(R, 0)
    return R


def pair_auc(S, grp):
    iu = np.triu_indices(len(grp), 1)
    s = S[iu]
    y = (grp[iu[0]] == grp[iu[1]]).astype(int)
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = sums[inv] / cnt[inv]
    npos, nneg = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ---------------------------------------------------------------- (c) clock tracking
def clock_sim(T, snr_db, rng, q_phi=1e-4, q_w=1e-6, w0=0.05):
    w = w0 + np.cumsum(np.sqrt(q_w) * rng.standard_normal(T))
    phi = np.cumsum(w) + np.cumsum(np.sqrt(q_phi) * rng.standard_normal(T))
    sig = 10 ** (-snr_db / 20)
    y = np.exp(1j * phi) + sig * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    return phi, y


def est_last(y):
    return np.angle(y)


def est_ma(y, M):
    c = np.cumsum(np.r_[0, y])
    out = np.empty(len(y), complex)
    for k in range(len(y)):
        a = max(0, k - M + 1)
        out[k] = c[k + 1] - c[a]
    return np.angle(out)


def est_kalman(y, snr_db, q_phi=1e-4, q_w=1e-6):
    z = np.angle(y)
    R = max(0.5 * 10 ** (-snr_db / 10), 1e-6)
    x = np.array([z[0], 0.0])
    Pm = np.diag([1.0, 0.01])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.diag([q_phi, q_w])
    out = np.empty(len(z))
    for k in range(len(z)):
        if k:
            x = F @ x
            Pm = F @ Pm @ F.T + Q
        S = Pm[0, 0] + R
        K = Pm[:, 0] / S
        x = x + K * wrap(z[k] - x[0])
        Pm = Pm - np.outer(K, Pm[0])
        out[k] = x[0]
    return out


def est_pf(y, snr_db, rng, Np=1000, q_phi=1e-4, q_w=1e-6):
    s2 = 10 ** (-snr_db / 10)
    ph = np.angle(y[0]) + 0.3 * rng.standard_normal(Np)
    w = 0.1 * rng.standard_normal(Np)
    lw = np.zeros(Np)
    out = np.empty(len(y))
    for k in range(len(y)):
        if k:
            w = w + np.sqrt(q_w) * rng.standard_normal(Np)
            ph = ph + w + np.sqrt(q_phi) * rng.standard_normal(Np)
        lw = lw - np.abs(y[k] - np.exp(1j * ph)) ** 2 / s2
        lw -= lw.max()
        p = np.exp(lw)
        p /= p.sum()
        out[k] = np.angle(np.sum(p * np.exp(1j * ph)))
        if 1.0 / np.sum(p ** 2) < Np / 2:
            u = (rng.random() + np.arange(Np)) / Np
            idx = np.minimum(np.searchsorted(np.cumsum(p), u), Np - 1)
            ph, w = ph[idx], w[idx]
            lw = np.zeros(Np)
    return out


def est_pll(y, Kp):
    """2nd-order digital PLL (a numerically controlled oscillator locked to the measurements). Ki = Kp^2/4."""
    z = np.angle(y)
    Ki = Kp * Kp / 4
    ph, w = z[0], 0.0
    out = np.empty(len(z))
    for k in range(len(z)):
        if k:
            ph = ph + w
        e = wrap(z[k] - ph)
        ph = ph + Kp * e
        w = w + Ki * e
        out[k] = ph
    return out


def crmse(est, phi, burn=200):
    return float(np.sqrt(np.mean(wrap(est[burn:] - phi[burn:]) ** 2)))


def timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t
