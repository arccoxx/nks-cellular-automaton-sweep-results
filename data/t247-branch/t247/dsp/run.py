"""Part 1 - TPU-as-DSP. Builds classic DSP operators as fixed int8 matrices (TFLite full-integer, Edge-TPU-style 1x1 conv
== batched matmul), measures int8 SNR vs float64, CPU throughput vs the fast float64 algorithm, and bounds the Coral
crossover. Run with the t247 venv (TensorFlow CPU):  C:\\src\\t247-venv\\Scripts\\python.exe t247/dsp/run.py
Labels: SNR + CPU throughput = MEASURED (on this PC). Coral / RTX 5080 = NOT MEASURED (reasons logged). Crossover
model = SIMULATION (analytic bound from published interface limits)."""
import os, sys, json, time, platform, warnings
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')  # CPU only; TF on native Windows has no CUDA anyway
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
import numpy as np
import common
import operators as O

MODELS = os.path.join(H, 'models'); os.makedirs(MODELS, exist_ok=True)
N = O.N; K_CODEC = 64; CODEC_BAND = (0.18, 0.32)  # codec signal class: band-limited (not low-pass) RF-like bursts
QUICK = os.environ.get('T247_QUICK') == '1'
BATCHES = [1, 16, 256] if QUICK else [1, 4, 16, 64, 256, 1024]


def build_ops():
    Xtr = O.test_signals(4096, seed=100, band=CODEC_BAND, snr_db=20)  # codec training set (disjoint seed, structured class)
    C = np.cov(Xtr.T); ev, V = np.linalg.eigh(C); E = V[:, ::-1][:, :K_CODEC]  # PCA / KLT codec
    Wstft, sm = O.stft(); Wmf, mf = O.chirp_bank()
    ops = {
        'dft256': (O.dft(), O.dft_ref, 'unitary DFT, N=256, out [Re|Im]'),
        'stft64x32': (Wstft, O.stft_ref, f'STFT Hann L=64 hop=32, {sm["frames"]} frames'),
        'haar_dwt': (O.haar_dwt(), O.haar_ref, 'orthonormal 8-level Haar DWT'),
        'morlet6': (O.morlet_bank(n_scales=6), lambda X: O.morlet_ref(X, n_scales=6), 'Morlet CWT bank, 6 scales, circular'),
        'hilbert': (O.hilbert(), O.hilbert_ref, 'circular Hilbert transform (imag of analytic signal)'),
        'frft_a0.5': (O.frft(a=0.5), None, 'discrete fractional Fourier transform, a=0.5 (Candan)'),
        'matched16': (Wmf, None, '16 linear-chirp matched filters, quadrature'),
        'codec_enc64': (E, None, 'learned (PCA/KLT) codec encoder 256->64'),
        'codec_dec64': (E.T, None, 'learned codec decoder 64->256'),
    }
    return ops, E, mf


def tflite_int8(W, B, rep_X, name):
    """Edge-TPU-friendly graph: input (1,B,1,Cin) int8 -> 1x1 Conv2D (no bias) -> (1,B,1,Cout) int8."""
    import tensorflow as tf
    Cin, Cout = W.shape
    i = tf.keras.Input((B, 1, Cin), batch_size=1); d = tf.keras.layers.Conv2D(Cout, 1, use_bias=False)
    m = tf.keras.Model(i, d(i)); d.set_weights([W.astype(np.float32).reshape(1, 1, Cin, Cout)])
    def rep():
        for j in range(0, len(rep_X) - B + 1, B) if len(rep_X) >= B else [0]:
            xb = rep_X[j:j + B] if len(rep_X) >= B else np.resize(rep_X, (B, Cin))
            yield [xb.reshape(1, B, 1, Cin).astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(m); c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    blob = c.convert(); path = os.path.join(MODELS, f'{name}_b{B}.tflite'); open(path, 'wb').write(blob)
    return path


class Lite:
    def __init__(self, path, threads):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(model_path=path, num_threads=threads); self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]; self.o = self.it.get_output_details()[0]
        self.si, self.zi = self.i['quantization']; self.so, self.zo = self.o['quantization']
        self.B = self.i['shape'][1]; self.C = self.i['shape'][3]

    def q(self, X):
        return np.clip(np.round(X / self.si + self.zi), -128, 127).astype(np.int8).reshape(1, self.B, 1, self.C)

    def run_q(self, xq):
        self.it.set_tensor(self.i['index'], xq); self.it.invoke(); return self.it.get_tensor(self.o['index'])

    def __call__(self, X):  # float in, float out (dequantized)
        outs = []
        for j in range(0, len(X), self.B):
            y = self.run_q(self.q(X[j:j + self.B])).reshape(self.B, -1).astype(np.float64)
            outs.append((y - self.zo) * self.so)
        return np.vstack(outs)[:len(X)]


def naive_int8(W, X, Ycal, Xcal=None):
    """Naive baseline: symmetric per-tensor int8 weights (max-abs), input scale 1/127, int32 accumulate, output
    requantized to int8 with symmetric max-abs of calibration outputs; input scale = max-abs of calibration inputs. No per-channel scales, no zero points."""
    sw = np.abs(W).max() / 127; Wq = np.round(W / sw).astype(np.int32)
    sx = (np.abs(Xcal).max() if Xcal is not None else 1.0) / 127; Xq = np.clip(np.round(X / sx), -127, 127).astype(np.int32)
    acc = (Xq @ Wq).astype(np.float64) * sw * sx
    so = np.abs(Ycal).max() / 127
    return np.clip(np.round(acc / so), -127, 127) * so, (Xq @ Wq).astype(np.float64) * sw * sx


def timeit(fn, min_t=0.15, reps=5):
    fn(); ts = []
    for _ in range(reps):
        n = 0; t0 = time.perf_counter()
        while True:
            fn(); n += 1; dt = time.perf_counter() - t0
            if dt >= min_t: break
        ts.append(dt / n)
    return float(np.median(ts))


def main():
    t_all = time.perf_counter()
    ops, E, mf = build_ops()
    Xrep = O.test_signals(512, seed=1); Xte = O.test_signals(512, seed=2)
    hw = dict(cpu=platform.processor(), cores=os.cpu_count(), python=platform.python_version(), numpy=np.__version__)
    try:
        import tensorflow as tf; hw['tensorflow'] = tf.__version__
    except Exception as e:
        hw['tensorflow'] = repr(e)
    res = dict(label_snr='MEASURED', hw=hw, ops={}, throughput={}, notes=[])

    # ---------------- 1. int8 accuracy ----------------
    B0 = 16
    for name, (W, ref, desc) in ops.items():
        Xin_rep, Xin_te = Xrep, Xte
        if name.startswith('codec'):  # codec ops are evaluated on their own signal class
            Xin_rep = O.test_signals(512, seed=1, band=CODEC_BAND, snr_db=20); Xin_te = O.test_signals(512, seed=2, band=CODEC_BAND, snr_db=20)
        if name == 'codec_dec64':  # decoder input = encoder coefficients
            Xin_rep, Xin_te = Xin_rep @ E, Xin_te @ E
        t = time.perf_counter()
        Yf = Xin_te @ W
        exact_ok = None
        if ref is not None:
            exact_ok = O.snr_db(ref(Xin_te), Yf)  # matrix form vs fast algorithm (float64): proves the matrix is the op
        p0 = tflite_int8(W, B0, Xin_rep, name + '_defcal'); Yq0 = Lite(p0, 1)(Xin_te); snr_q0 = O.snr_db(Yf, Yq0); os.remove(p0)
        # sign-symmetric calibration: a linear operator is odd, f(-x) = -f(x), so calibrate on [X; -X] (free fix for
        # the asymmetric min/max range that otherwise clips unseen outputs)
        p = tflite_int8(W, B0, np.vstack([Xin_rep, -Xin_rep]), name); lite = Lite(p, 1)
        Yq = lite(Xin_te); snr_q = O.snr_db(Yf, Yq)
        Yn, Yacc = naive_int8(W, Xin_te, Xin_rep @ W, Xin_rep); snr_n = O.snr_db(Yf, Yn); snr_acc = O.snr_db(Yf, Yacc)
        Y16 = (np.round(Xin_te * 32767) / 32767) @ (np.round(W / np.abs(W).max() * 32767) / 32767 * np.abs(W).max())
        snr_16 = O.snr_db(Yf, Y16)
        wall = time.perf_counter() - t
        params = dict(op=name, N=W.shape[0], M=W.shape[1], batch=B0, calib='seed1x512', test='seed2x512', quant='tflite_full_int8_per_channel')
        common.log(f'p1.snr.{name}', params, snr_q, snr_n, wall, 'MEASURED', 'int8 TFLite (sign-symmetric calibration) output SNR vs float64 (dB)',
                   'naive per-tensor symmetric int8 SNR (dB)', extra=dict(matrix_vs_fastalg_db=exact_ok, tflite_default_calib_db=snr_q0, int8_acc32_no_outq_db=snr_acc, int16_db=snr_16))
        res['ops'][name] = dict(desc=desc, shape=list(W.shape), weights_bytes_int8=int(W.size), tflite_bytes=os.path.getsize(p),
                                matrix_vs_fastalg_db=exact_ok, snr_tflite_int8_db=snr_q, snr_tflite_int8_defaultcal_db=snr_q0, snr_naive_int8_db=snr_n,
                                snr_int8_acc32_no_outq_db=snr_acc, snr_int16_db=snr_16)
        print(f'{name:12s} W{W.shape} tflite_int8_symcal={snr_q:6.2f} defcal={snr_q0:6.2f} dB naive={snr_n:6.2f} acc32={snr_acc:6.2f} int16={snr_16:6.1f} matrix==alg {exact_ok}', flush=True)

    # ---------------- 2. task-level metrics ----------------
    # 2a codec reconstruction (end to end, vs original signal)
    t = time.perf_counter()
    enc = Lite(os.path.join(MODELS, f'codec_enc64_b{B0}.tflite'), 1); dec = Lite(os.path.join(MODELS, f'codec_dec64_b{B0}.tflite'), 1)
    Xc = O.test_signals(512, seed=2, band=CODEC_BAND, snr_db=20); Xc_tr = O.test_signals(4096, seed=100, band=CODEC_BAND, snr_db=20)
    rec_f = Xc @ E @ E.T; rec_q = dec(enc(Xc))
    F = np.fft.rfft(Xc, axis=1); Ft = np.zeros_like(F); Ft[:, :K_CODEC // 2] = F[:, :K_CODEC // 2]; rec_lp = np.fft.irfft(Ft, n=N, axis=1)
    # strong fixed baseline: the K/2 DFT bins with the most training energy (fixed mask, chosen on the training set)
    mask = np.argsort(-np.mean(np.abs(np.fft.rfft(Xc_tr, axis=1)) ** 2, 0))[:K_CODEC // 2]
    Fm = np.zeros_like(F); Fm[:, mask] = F[:, mask]; rec_mask = np.fft.irfft(Fm, n=N, axis=1)
    keep = np.arange(0, N, N // K_CODEC); rec_dec = np.stack([np.interp(np.arange(N), keep, x[keep]) for x in Xc])
    # sparse top-K Fourier (adaptive, NOT a fixed matrix) - reference for a nonlinear codec at the same coefficient count
    Fk = F.copy(); idx = np.argsort(-np.abs(Fk), axis=1)[:, K_CODEC // 2:]; np.put_along_axis(Fk, idx, 0, axis=1); rec_top = np.fft.irfft(Fk, n=N, axis=1)
    Xte_c = Xc
    cod = dict(k=K_CODEC, ratio=N / K_CODEC, band=CODEC_BAND, snr_pca_float64_db=O.snr_db(Xc, rec_f), snr_pca_int8_db=O.snr_db(Xc, rec_q),
               snr_dft_lowpass_db=O.snr_db(Xc, rec_lp), snr_dft_bestfixedmask_db=O.snr_db(Xc, rec_mask), snr_decimate_interp_db=O.snr_db(Xc, rec_dec),
               snr_topk_fourier_adaptive_db=O.snr_db(Xc, rec_top))
    common.log('p1.codec.k64', dict(k=K_CODEC, N=N, train='seed100x4096', test='seed2x512'), cod['snr_pca_int8_db'], cod['snr_dft_lowpass_db'],
               time.perf_counter() - t, 'MEASURED', 'int8 learned codec reconstruction SNR (dB)', 'fixed DFT low-pass truncation, same k (dB)', extra=cod)
    res['codec'] = cod; print('codec', json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in cod.items()}), flush=True)

    # 2b matched-filter detection: which of 16 chirps is present (random phase, delay 0, AWGN)
    t = time.perf_counter(); r = np.random.default_rng(5); T = mf['T']; Kt = T.shape[1]; nt = 2048
    det = {}
    mfl = Lite(os.path.join(MODELS, f'matched16_b{B0}.tflite'), 1); W = ops['matched16'][0]
    for snr in (-15, -10, -5, 0):
        lab = r.integers(0, Kt, nt); ph = r.uniform(0, 2 * np.pi, nt)
        S = np.real(T[:, lab].T * np.exp(1j * ph)[:, None]); S /= np.linalg.norm(S, axis=1, keepdims=True)
        noise = r.standard_normal((nt, N)) / np.sqrt(N) * 10 ** (-snr / 20)
        X = S + noise; X /= np.abs(X).max(1, keepdims=True)
        def acc_of(Y): return float(np.mean(np.argmax(Y[:, :Kt] ** 2 + Y[:, Kt:] ** 2, 1) == lab))
        a_f, a_q = acc_of(X @ W), acc_of(mfl(X))
        Yn, _ = naive_int8(W, X, Xrep @ W); a_n = acc_of(Yn)
        det[snr] = dict(float64=a_f, tflite_int8=a_q, naive_int8=a_n, chance=1 / Kt)
        common.log(f'p1.matched.snr{snr}', dict(snr_db=snr, n=nt, K=Kt), a_q, a_f, time.perf_counter() - t, 'MEASURED',
                   'int8 matched-filter bank detection accuracy', 'float64 matched filter accuracy (same signals)', extra=det[snr])
    res['matched_detection'] = det; print('matched', det, flush=True)

    # ---------------- 3. CPU throughput (MEASURED) ----------------
    threads_all = os.cpu_count()
    for name, (W, ref, desc) in ops.items():
        if name.startswith('codec_dec'): continue
        Xb_all = O.test_signals(max(BATCHES), seed=3)
        res['throughput'][name] = {}
        Wc = W[:, :W.shape[1] // 2] + 1j * W[:, W.shape[1] // 2:] if name in ('frft_a0.5',) else None
        W32 = W.astype(np.float32)
        for B in BATCHES:
            X = Xb_all[:B]; X32 = X.astype(np.float32); t = time.perf_counter()
            if ref is not None:
                base_fn, base_name = (lambda: ref(X)), 'fast float64 algorithm (numpy/scipy FFT)'
            elif Wc is not None:
                base_fn, base_name = (lambda: X @ Wc), 'float64 complex matmul (no fast FrFT in numpy)'
            else:
                base_fn, base_name = (lambda: X @ W), 'float64 matmul'
            tb = timeit(base_fn); tm32 = timeit(lambda: X32 @ W32)
            p = tflite_int8(W, B, np.vstack([Xrep, -Xrep]), f'{name}'); l1 = Lite(p, 1); lN = Lite(p, threads_all); xq = l1.q(X)
            t1 = timeit(lambda: l1.run_q(xq)); tN = timeit(lambda: lN.run_q(xq))
            row = dict(B=B, baseline=base_name, base_sps=B / tb, np_f32_matmul_sps=B / tm32, tflite_int8_1t_sps=B / t1, tflite_int8_allt_sps=B / tN,
                       msamples_per_s_int8_allt=B * N / tN / 1e6)
            res['throughput'][name][B] = row
            common.log(f'p1.tput.{name}.b{B}', dict(op=name, B=B, threads=threads_all, shape=list(W.shape)), row['tflite_int8_allt_sps'], row['base_sps'],
                       time.perf_counter() - t, 'MEASURED', 'TFLite int8 CPU signals/s (all threads, invoke only)', base_name + ' signals/s', extra=row)
            print(f'tput {name:12s} B={B:5d} base={row["base_sps"]:10.0f} f32mm={row["np_f32_matmul_sps"]:10.0f} int8_1t={row["tflite_int8_1t_sps"]:10.0f} int8_all={row["tflite_int8_allt_sps"]:10.0f} sig/s', flush=True)
        for f in os.listdir(MODELS):  # keep only the B=16 reference models in the repo
            if f.startswith(name) and not f.endswith(f'_b{B0}.tflite'): os.remove(os.path.join(MODELS, f))

    # ---------------- 4. Coral / GPU status + crossover bound (SIMULATION) ----------------
    coral = dict(attached=False, reason='No Edge TPU USB device (VID 1A6E / 18D1:9302) enumerated on this PC (Get-PnpDevice, 2026-10-10)',
                 compiler='edgetpu_compiler is Linux-only; WSL is not installed on this PC, so models were NOT compiled for Edge TPU',
                 runtime='pycoral/tflite_runtime wheels exist only for Python <=3.9 on Windows; not installed', throughput='NOT MEASURED')
    gpu = dict(throughput='NOT MEASURED', reason='gpuq daemon DOWN (gpuq status, 2026-10-10); task rules forbid GPU work outside gpuq')
    common.log('p1.coral.tput', dict(device='coral_usb', clock='std'), None, None, 0, 'NOT MEASURED', 'Coral signals/s', 'CPU signals/s', extra=coral)
    common.log('p1.gpu.tput', dict(device='rtx5080'), None, None, 0, 'NOT MEASURED', 'RTX 5080 signals/s', 'CPU signals/s', extra=gpu)
    # Interface bound: every signal must cross USB2 as int8 in + int8 out. USB2 high-speed signalling = 480 Mbit/s = 60 MB/s
    # is a hard ceiling (real bulk throughput is lower). Peak Edge TPU compute per Coral datasheet = 4 TOPS (2 ops/MAC).
    # If CPU int8 already exceeds the ceiling at its best batch, no batch size lets USB2 Coral win for that operator.
    bound = {}
    for name, rows in res['throughput'].items():
        Nin, M = ops[name][0].shape; bytes_per = Nin + M; macs = Nin * M
        usb_ceiling = 60e6 / bytes_per; compute_ceiling = 4e12 / (2 * macs)
        cpu_best = max(max(r['tflite_int8_allt_sps'], r['tflite_int8_1t_sps']) for r in rows.values()); base_best = max(r['base_sps'] for r in rows.values())
        bound[name] = dict(bytes_per_signal=bytes_per, coral_usb2_ceiling_sps=usb_ceiling, coral_compute_ceiling_sps=compute_ceiling,
                           coral_ceiling_sps=min(usb_ceiling, compute_ceiling), cpu_int8_best_sps=cpu_best, cpu_fastalg_best_sps=base_best,
                           coral_can_beat_cpu_int8=bool(min(usb_ceiling, compute_ceiling) > cpu_best),
                           coral_can_beat_cpu_fastalg=bool(min(usb_ceiling, compute_ceiling) > base_best))
        common.log(f'p1.crossover_bound.{name}', dict(op=name, usb2_Bps=60e6, tops=4e12), bound[name]['coral_ceiling_sps'], cpu_best, 0, 'SIMULATION',
                   'Coral USB2 upper-bound signals/s (analytic, not measured)', 'measured CPU int8 best signals/s', extra=bound[name])
    res['coral'] = coral; res['gpu'] = gpu; res['coral_bound'] = bound; res['wall_s'] = time.perf_counter() - t_all
    common.save_json('part1_dsp.json', res); print('done', round(res['wall_s'], 1), 's')


if __name__ == '__main__':
    main()
