"""Classic DSP operators written as FIXED real matrices so they can run as a single int8 matmul (Edge TPU style).
Convention: a real input row-vector x (length N) maps to y = x @ W. Complex outputs are stacked [Re | Im].
Everything is deterministic. Reference implementations (fast algorithms, float64) are provided for each operator so the
matrix form can be checked and used as the throughput baseline."""
import numpy as np
from scipy import signal as sps

N = 256


def dft(n=N):
    k = np.arange(n)
    F = np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)  # unitary
    return np.hstack([F.real, F.imag])  # (n, 2n); x @ W -> [Re X | Im X]


def dft_ref(X):
    Y = np.fft.fft(X, axis=-1, norm='ortho'); return np.hstack([Y.real, Y.imag])


def stft(n=N, L=64, hop=32):
    win = np.hanning(L + 1)[:L]  # periodic Hann
    starts = list(range(0, n - L + 1, hop))
    k = np.arange(L)
    F = np.exp(-2j * np.pi * np.outer(k, k) / L) / np.sqrt(L)
    cols_r, cols_i = [], []
    for s in starts:
        M = np.zeros((n, L), complex); M[s:s + L] = win[:, None] * F
        cols_r.append(M.real); cols_i.append(M.imag)
    return np.hstack(cols_r + cols_i), dict(L=L, hop=hop, frames=len(starts))


def stft_ref(X, L=64, hop=32):
    win = np.hanning(L + 1)[:L]; n = X.shape[-1]; starts = range(0, n - L + 1, hop)
    fr = np.stack([np.fft.fft(X[:, s:s + L] * win, axis=-1, norm='ortho') for s in starts], 1)  # B,frames,L
    B = X.shape[0]; return np.hstack([fr.real.reshape(B, -1), fr.imag.reshape(B, -1)])


def haar_dwt(n=N, levels=None):
    """Orthonormal multi-level Haar DWT matrix (n x n), output ordered [approx_L, detail_L, ..., detail_1]."""
    levels = levels or int(np.log2(n))
    out = np.eye(n); cur = n; T = np.eye(n)
    for _ in range(levels):
        h = cur // 2; S = np.eye(n)
        A = np.zeros((cur, cur))
        for i in range(h):
            A[i, 2 * i] = A[i, 2 * i + 1] = 1 / np.sqrt(2)
            A[h + i, 2 * i] = 1 / np.sqrt(2); A[h + i, 2 * i + 1] = -1 / np.sqrt(2)
        S[:cur, :cur] = A; T = S @ T; cur = h
    return T.T  # x @ W == (T x^T)^T


def haar_ref(X):
    out = X.astype(float).copy(); cur = X.shape[-1]
    while cur > 1:
        a = (out[:, 0:cur:2] + out[:, 1:cur:2]) / np.sqrt(2); d = (out[:, 0:cur:2] - out[:, 1:cur:2]) / np.sqrt(2)
        out[:, :cur // 2] = a; out[:, cur // 2:cur] = d; cur //= 2
    return out


def morlet_bank(n=N, n_scales=8, w0=6.0):
    """Continuous-wavelet (Morlet) filter bank as circular convolution matrices, stacked [Re | Im] over scales:
    (n, 2*n_scales*n). This is a 'wavelet bank' in the CWT sense; the Haar DWT is the orthogonal counterpart."""
    t = np.arange(n) - n // 2; mats_r, mats_i = [], []
    for j in range(n_scales):
        s = 2.0 * 2 ** (j / 2)
        psi = np.exp(1j * w0 * t / s) * np.exp(-0.5 * (t / s) ** 2); psi -= psi.mean(); psi /= np.linalg.norm(psi)
        h = np.roll(psi[::-1].conj(), -(n // 2) + 1)  # correlation kernel, circular
        idx = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n  # C[i,k] = h[(k - i) mod n]
        C = h[idx]
        mats_r.append(C.real); mats_i.append(C.imag)
    return np.hstack(mats_r + mats_i)


def morlet_ref(X, n_scales=8, w0=6.0):
    n = X.shape[-1]; t = np.arange(n) - n // 2; outs_r, outs_i = [], []
    for j in range(n_scales):
        s = 2.0 * 2 ** (j / 2)
        psi = np.exp(1j * w0 * t / s) * np.exp(-0.5 * (t / s) ** 2); psi -= psi.mean(); psi /= np.linalg.norm(psi)
        h = np.roll(psi[::-1].conj(), -(n // 2) + 1)
        # y[k] = sum_i x[i] h[(k-i) mod n]  == circular convolution
        Y = np.fft.ifft(np.fft.fft(X, axis=-1) * np.fft.fft(h)[None], axis=-1)
        outs_r.append(Y.real); outs_i.append(Y.imag)
    return np.hstack(outs_r + outs_i)


def hilbert(n=N):
    """Circular discrete Hilbert transform matrix: x @ W = imag(analytic(x)) (same as scipy.signal.hilbert imag)."""
    h = np.zeros(n); h[0] = 1; h[1:n // 2] = 2; h[n // 2] = 1
    E = np.eye(n)
    return np.fft.ifft(np.fft.fft(E, axis=1) * h[None], axis=1).imag  # row i = response to impulse i


def hilbert_ref(X):
    return sps.hilbert(X, axis=-1).imag


def frft(n=N, a=0.5):
    """Discrete fractional Fourier transform (Candan-Kutay-Ozaktas, DFT-commuting eigenvectors), angle a*pi/2.
    Returns (n, 2n) stacked real matrix. a=1 reproduces the unitary DFT up to eigenvector sign conventions."""
    # Grunbaum/Candan tridiagonal-ish S matrix that commutes with DFT
    S = np.zeros((n, n))
    for k in range(n):
        S[k, k] = 2 * np.cos(2 * np.pi * k / n) - 4
        S[k, (k + 1) % n] = 1; S[k, (k - 1) % n] = 1
    # symmetric/antisymmetric decomposition (standard construction)
    P = np.zeros((n, n)); r = n // 2
    P[0, 0] = 1
    for k in range(1, r):
        P[k, k] = P[k, n - k] = 1 / np.sqrt(2); P[n - k, k] = 1 / np.sqrt(2); P[n - k, n - k] = -1 / np.sqrt(2)
    P[r, r] = 1  # n even
    CS = P @ S @ P.T
    Ev, Vev = np.linalg.eigh(CS[:r + 1, :r + 1]); Od, Vod = np.linalg.eigh(CS[r + 1:, r + 1:])
    Vev = Vev[:, ::-1]; Vod = Vod[:, ::-1]; Ev = Ev[::-1]; Od = Od[::-1]
    Ve = P.T @ np.vstack([Vev, np.zeros((n - r - 1, r + 1))]); Vo = P.T @ np.vstack([np.zeros((r + 1, n - r - 1)), Vod])
    # interleave: even orders 0,2,4,... ; odd orders 1,3,...
    V = np.zeros((n, n)); orders = np.zeros(n)
    ne, no = Ve.shape[1], Vo.shape[1]
    idx = 0
    for k in range(n):
        pass
    cols, ords = [], []
    for k in range(ne):
        cols.append(Ve[:, k]); ords.append(2 * k)
    for k in range(no):
        cols.append(Vo[:, k]); ords.append(2 * k + 1)
    ords = np.array(ords)
    if n % 4 == 0:  # standard fix: the highest even order is n (not n-2) for n even
        ords[ne - 1] = n
    V = np.stack(cols, 1)
    D = np.exp(-1j * np.pi / 2 * a * ords)
    Fa = (V * D[None]) @ V.T  # column-vector convention: X_a = Fa x
    W = Fa.T  # row convention
    return np.hstack([W.real, W.imag])


def chirp_bank(n=N, n_templates=16, seed=7):
    """Matched-filter bank: K linear-chirp templates (different rates and start freqs), unit norm; y = x @ W gives the
    zero-lag correlation of x with each template, for Re and Im (I/Q-style quadrature), (n, 2K)."""
    r = np.random.default_rng(seed); t = np.arange(n) / n
    rates = np.linspace(-0.4, 0.4, n_templates); f0 = r.uniform(0.05, 0.25, n_templates)
    T = np.exp(2j * np.pi * (f0[None] * n * t[:, None] + 0.5 * rates[None] * n * t[:, None] ** 2))
    T /= np.linalg.norm(T, axis=0, keepdims=True)
    return np.hstack([T.real, T.imag]), dict(rates=rates.tolist(), f0=f0.tolist(), T=T)


def test_signals(B, n=N, seed=0, snr_db=10.0, band=(0.01, 0.45)):
    """Representative RF-like baseband test signals (real): sum of 1-3 tones, 0-2 linear chirps, a transient burst,
    plus white noise; each row scaled to peak |x| = 1 (the int8 input range)."""
    r = np.random.default_rng(seed); t = np.arange(n)
    X = np.zeros((B, n))
    for b in range(B):
        for _ in range(r.integers(1, 4)):
            X[b] += r.uniform(0.2, 1) * np.cos(2 * np.pi * r.uniform(*band) * t + r.uniform(0, 2 * np.pi))
        for _ in range(r.integers(0, 3)):
            lo, hi = band; f0 = r.uniform(lo, lo + 0.6 * (hi - lo)); k = r.uniform(0, 0.4 * (hi - lo)) / n * r.choice([-1, 1]) if band != (0.01, 0.45) else r.uniform(-0.3, 0.3) / n
            if band == (0.01, 0.45): f0 = r.uniform(0.02, 0.3)
            elif k < 0: f0 = hi - (f0 - lo)
            X[b] += r.uniform(0.2, 1) * np.cos(2 * np.pi * (f0 * t + 0.5 * k * t ** 2))
        if r.random() < 0.5:
            c = r.integers(20, n - 20); w = r.uniform(3, 15)
            X[b] += r.uniform(0.5, 2) * np.exp(-0.5 * ((t - c) / w) ** 2) * np.cos(2 * np.pi * r.uniform(*((0.05, 0.4) if band == (0.01, 0.45) else band)) * t)
        p = np.mean(X[b] ** 2); X[b] += np.sqrt(p * 10 ** (-snr_db / 10)) * r.standard_normal(n)
        X[b] /= np.max(np.abs(X[b]))
    return X


def snr_db(ref, est):
    e = np.sum((ref - est) ** 2); s = np.sum(ref ** 2)
    return float(10 * np.log10(s / max(e, 1e-300)))
