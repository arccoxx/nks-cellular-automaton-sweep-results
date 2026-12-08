"""t247 nightly family: int8 DSP-as-matmul quantization (numpy only, Python 3.9 / numpy 1.26 compatible, < 1 s/call).
SIMULATION of the int8 arithmetic in numpy (no TFLite, no TPU). metric = output SNR (dB) of per-channel weight
quantization + calibrated per-tensor output requantization; baseline = naive per-tensor symmetric int8 everywhere.
Contract: fn(p, seed) -> dict(metric, baseline, hb, feats) as in t237-engine/engine/sims.py."""
import numpy as np


def _op(name, n):
    k = np.arange(n)
    if name == 'dft':
        F = np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n); return np.hstack([F.real, F.imag])
    if name == 'hilbert':
        h = np.zeros(n); h[0] = 1; h[1:n // 2] = 2; h[n // 2] = 1
        return np.fft.ifft(np.fft.fft(np.eye(n), axis=1) * h[None], axis=1).imag
    if name == 'dct':
        C = np.cos(np.pi * (k[:, None] + 0.5) * k[None] / n) * np.sqrt(2.0 / n); C[:, 0] /= np.sqrt(2); return C
    raise ValueError(name)


def _sig(r, B, n, snr_db):
    t = np.arange(n); X = np.zeros((B, n))
    for b in range(B):
        for _ in range(r.integers(1, 4)):
            X[b] += r.uniform(0.2, 1) * np.cos(2 * np.pi * r.uniform(0.01, 0.45) * t + r.uniform(0, 6.28))
        X[b] += np.sqrt(np.mean(X[b] ** 2) * 10 ** (-snr_db / 10)) * r.standard_normal(n); X[b] /= np.abs(X[b]).max()
    return X


def _snr(a, b):
    return float(10 * np.log10(np.sum(a ** 2) / max(np.sum((a - b) ** 2), 1e-300)))


def k_int8dsp(p, s):
    r = np.random.default_rng(s); n = int(p.get('n', 128)); bits = int(p.get('bits', 8)); op = p.get('op', 'dft')
    W = _op(op, n); qmax = 2 ** (bits - 1) - 1
    Xc = _sig(r, 128, n, p.get('snr_db', 10)); X = _sig(r, 256, n, p.get('snr_db', 10)); Y = X @ W
    Xq = np.round(X * qmax) / qmax
    # naive: per-tensor weights, output scale = max |calibration output|
    sw = np.abs(W).max() / qmax; acc = Xq @ (np.round(W / sw) * sw); so = np.abs(Xc @ W).max() / qmax
    naive = np.clip(np.round(acc / so), -qmax, qmax) * so
    # better: per-channel weights, output scale = percentile-clipped calibration range
    swc = np.maximum(np.abs(W).max(0, keepdims=True), 1e-12) / qmax; accc = Xq @ (np.round(W / swc) * swc)
    soc = np.percentile(np.abs(Xc @ W), float(p.get('pct', 99.99))) / qmax
    better = np.clip(np.round(accc / soc), -qmax, qmax) * soc
    return dict(metric=_snr(Y, better), baseline=_snr(Y, naive), hb=True, feats=dict(units='dB', op=op, n=n, bits=bits))


KERNELS = {'t247_int8dsp': k_int8dsp}
SPECS = [dict(id='T247-DSP-01', title='int8 DSP-as-matmul quantization SNR (per-channel + clipped output vs naive)',
              source='t247/dsp/run.py', rank=60, star=False, kernel='t247_int8dsp', params={}, feasible=True, note='numpy-only int8 emulation',
              grid=dict(op=['dft', 'hilbert', 'dct'], n=[64, 128, 256], bits=[6, 8], pct=[99.0, 99.9, 99.99, 100.0], snr_db=[0, 10, 30]),
              baseline='naive per-tensor symmetric int8 (weights and output, max-abs calibration)', label='SIMULATION, not hardware')]
