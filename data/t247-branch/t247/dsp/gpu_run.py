"""Part 1 GPU lane - the section 1 DSP operators as fixed matrices on the RTX 5080 (fp32 / fp16 / int8), batch 1..1024,
device-resident and end-to-end (host numpy in/out), vs the section 1 CPU numbers in proof.jsonl. Claims G1-G6 were
pre-registered in t247/dsp/GPU_CLAIMS.md before the first run. ALL GPU work goes through gpuq:
  set PYTHONPATH=C:\\src\\research-engine\\infra\\gpu-scheduling
  python3.12 -m gpuq submit --vram 3G --priority 0 --checkpointable --agent claude-code --project t247 --tag t247/dsp-gpu
      --name t247-dsp-gpu --cwd C:\\src\\pluto-t247 --wait -- python3.12 t247/dsp/gpu_run.py
Then, CPU only (no CUDA):  python3.12 t247/dsp/gpu_run.py --log   (proof rows + claim verdicts)
                           python3.12 t247/dsp/gpu_chart.py
Preemptible: checks gpuq's should_checkpoint() after every cell, saves results/part1_gpu.partial.json and resumes."""
import os, sys, json, time, math, hashlib, platform
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
import numpy as np
import common
import operators as O
_cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
import run as R  # same operator matrices as section 1 (run.py hides CUDA on import; undone below)
if _cvd is None: os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else: os.environ['CUDA_VISIBLE_DEVICES'] = _cvd

BATCHES = [1, 4, 16, 64, 256, 1024]
TPUT_OPS = ['dft256', 'stft64x32', 'haar_dwt', 'morlet6', 'hilbert', 'frft_a0.5', 'matched16', 'codec_enc64']
PRECS = ['fp32', 'fp16', 'int8']
REPS, MIN_T, WARM_T = 21, 0.02, 0.2
OUT = os.path.join(common.RESULTS, 'part1_gpu.json'); PART = os.path.join(common.RESULTS, 'part1_gpu.partial.json')


def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v); r = np.random.default_rng(seed)
    med = np.median(v[r.integers(0, len(v), (n, len(v)))], 1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def accuracy_inputs(name, E):
    """Exactly the section 1 accuracy inputs (calibration X_rep, test X_te) for this operator."""
    Xrep = O.test_signals(512, seed=1); Xte = O.test_signals(512, seed=2)
    if name.startswith('codec'):
        Xrep = O.test_signals(512, seed=1, band=R.CODEC_BAND, snr_db=20); Xte = O.test_signals(512, seed=2, band=R.CODEC_BAND, snr_db=20)
    if name == 'codec_dec64':
        Xrep, Xte = Xrep @ E, Xte @ E
    return Xrep, Xte


def gpu_main():
    import torch
    from gpuq import runtime
    runtime.apply_limits(); runtime.start_reporter()
    assert torch.cuda.is_available(), 'CUDA not available'
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device('cuda'); sync = torch.cuda.synchronize
    ops, E, _ = R.build_ops()
    res = json.load(open(PART)) if os.path.exists(PART) else dict(cells={}, snr={}, resumed=0)
    if res['cells']: res['resumed'] += 1
    res['env'] = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                      capability=list(torch.cuda.get_device_capability(0)), python=platform.python_version(), numpy=np.__version__,
                      gpuq_job=os.environ.get('GPUQ_JOB_ID'), gpuq_budget_bytes=runtime.budget())

    def save():
        json.dump(res, open(PART + '.tmp', 'w'), indent=1); os.replace(PART + '.tmp', PART)

    def maybe_yield():
        if runtime.should_checkpoint():
            save(); print('preempted: checkpoint saved', flush=True); runtime.preempted(); sys.exit(0)

    def lane(name, prec):
        """Returns (prep_host(X float64) -> host array in lane dtype, dev_fn(x_dev) -> y_dev, decode(y_host) -> float64)."""
        W = np.ascontiguousarray(ops[name][0])  # codec E = V[:, ::-1] has negative strides
        if prec == 'fp32':
            Wd = torch.tensor(W, dtype=torch.float32, device=dev)
            return (lambda X: X.astype(np.float32)), (lambda x: x @ Wd), (lambda y: y.astype(np.float64))
        if prec == 'fp16':
            Wd = torch.tensor(W, dtype=torch.float16, device=dev)
            return (lambda X: X.astype(np.float16)), (lambda x: x @ Wd), (lambda y: y.astype(np.float64))
        if prec == 'int8':  # section 1 naive per-tensor symmetric scheme, int32 accumulator out (no output requant)
            Xcal = accuracy_inputs(name, E)[0]
            sw = np.abs(W).max() / 127; sx = np.abs(Xcal).max() / 127
            Wd = torch.tensor(np.round(W / sw), dtype=torch.int8, device=dev)
            def f(x):
                B = x.shape[0]
                if B < 32:  # torch._int_mm needs > 16 rows; pad (cost counted)
                    xp = torch.zeros((32, x.shape[1]), dtype=torch.int8, device=dev); xp[:B] = x
                    return torch._int_mm(xp, Wd)[:B]
                return torch._int_mm(x, Wd)
            return (lambda X: np.clip(np.round(X / sx), -127, 127).astype(np.int8)), f, (lambda y: y.astype(np.float64) * sw * sx)
        if prec == 'cufft':  # GPU fast algorithm reference (dft256 only), out [Re|Im] like the matrix form
            def f(x):
                Y = torch.fft.fft(x, dim=-1, norm='ortho'); return torch.cat([Y.real, Y.imag], -1)
            return (lambda X: X.astype(np.float32)), f, (lambda y: y.astype(np.float64))
        raise ValueError(prec)

    def time_cell(fn, device_side):
        t0 = time.perf_counter(); n = 0
        while n < 20 or time.perf_counter() - t0 < WARM_T:  # warmup + calibration
            fn(); n += 1
            if device_side and n % 50 == 0: sync()
        sync(); per = (time.perf_counter() - t0) / n
        k = max(20, int(math.ceil(MIN_T / max(per, 1e-9))))
        ts = []
        for _ in range(REPS):
            if device_side:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(k): fn()
                b.record(); b.synchronize(); ts.append(a.elapsed_time(b) / 1e3 / k)
            else:
                t = time.perf_counter()
                for _ in range(k): fn()
                ts.append((time.perf_counter() - t) / k)
        return ts, k

    # int8 kernel self-test (shape/layout requirements differ across torch builds)
    _p, _f, _d = lane('dft256', 'int8'); _f(torch.zeros((4, 256), dtype=torch.int8, device=dev)); sync()

    # ---------------- correctness (SNR vs float64 matrix product, 512 held-out signals) ----------------
    for name in TPUT_OPS:
        W = ops[name][0]; _, Xte = accuracy_inputs(name, E); Yf = Xte @ W
        for prec in PRECS + (['cufft'] if name == 'dft256' else []):
            key = f'{name}|{prec}'
            if key in res['snr']: continue
            prep, f, dec = lane(name, prec)
            y = dec(f(torch.from_numpy(prep(Xte)).to(dev)).cpu().numpy())
            res['snr'][key] = O.snr_db(Yf, y)
            print(f'snr {name:12s} {prec:5s} {res["snr"][key]:7.2f} dB', flush=True)
        save(); maybe_yield()

    # ---------------- throughput ----------------
    Xall = O.test_signals(max(BATCHES), seed=3)  # same signals as section 1 throughput
    for name in TPUT_OPS:
        for prec in PRECS + (['cufft'] if name == 'dft256' else []):
            prep, f, dec = lane(name, prec)
            for B in BATCHES:
                for regime in ('device', 'e2e'):
                    key = f'{name}|{prec}|{regime}|{B}'
                    if key in res['cells']: continue
                    Xh = np.ascontiguousarray(prep(Xall[:B]))
                    if regime == 'device':
                        xd = torch.from_numpy(Xh).to(dev); fn = lambda: f(xd)
                    else:
                        fn = lambda: f(torch.from_numpy(Xh).to(dev)).cpu().numpy()
                    t = time.perf_counter(); ts, k = time_cell(fn, regime == 'device')
                    sps = [B / x for x in ts]; lo, hi = boot_ci(sps)
                    res['cells'][key] = dict(op=name, prec=prec, regime=regime, B=B, calls_per_rep=k, reps=REPS,
                                             sps_median=float(np.median(sps)), ci95=[lo, hi], s_per_call_median=float(np.median(ts)),
                                             wall_s=time.perf_counter() - t)
                    print(f'tput {name:12s} {prec:5s} {regime:6s} B={B:5d} {np.median(sps):12.0f} sig/s [{lo:.0f}, {hi:.0f}]', flush=True)
                    maybe_yield()
            save()
    res['peak_reserved_bytes'] = int(torch.cuda.max_memory_reserved(0))
    save(); os.replace(PART, OUT); print('done', OUT)


def cpu_check():
    """Same-session sanity re-measure of the CPU numpy baselines (CPU only, never touches CUDA)."""
    ops, _, _ = R.build_ops(); Xall = O.test_signals(max(BATCHES), seed=3); out = {}
    for name in TPUT_OPS:
        W, ref, _ = ops[name]; W32 = W.astype(np.float32)
        Wc = W[:, :W.shape[1] // 2] + 1j * W[:, W.shape[1] // 2:] if name == 'frft_a0.5' else None
        for B in BATCHES:
            X = Xall[:B]; X32 = X.astype(np.float32)
            base = (lambda: ref(X)) if ref is not None else (lambda: X @ Wc) if Wc is not None else (lambda: X @ W)
            out[f'{name}|{B}'] = dict(base_sps=B / R.timeit(base), np_f32_matmul_sps=B / R.timeit(lambda: X32 @ W32))
        print('cpu_check', name, flush=True)
    return out


def proof_rows():
    rows = {}
    for line in open(common.PROOF, encoding='utf-8'):
        r = json.loads(line)
        if r['exp_id'].startswith('p1.tput.'): rows[r['exp_id']] = r
    return rows


def chained_log(*a, extra=None, **k):
    """common.log plus extra.prev_sha256 = sha256 of the previous proof line (tamper-evident chain for these rows)."""
    with open(common.PROOF, 'rb') as fh:
        last = fh.read().rstrip(b'\r\n').split(b'\n')[-1]
    extra = dict(extra or {}); extra['prev_sha256'] = hashlib.sha256(last.rstrip(b'\r')).hexdigest()
    return common.log(*a, extra=extra, **k)


def log_main():
    res = json.load(open(OUT)); cpu = proof_rows(); res['cpu_check'] = cpu_check()
    acc32 = {k: v['snr_int8_acc32_no_outq_db'] for k, v in json.load(open(os.path.join(common.RESULTS, 'part1_dsp.json')))['ops'].items()}
    C = res['cells']; strict, naive = {}, {}
    for name in TPUT_OPS:
        for B in BATCHES:
            e = cpu[f'p1.tput.{name}.b{B}']['extra']
            strict[name, B] = max(e['base_sps'], e['np_f32_matmul_sps'], e['tflite_int8_1t_sps'], e['tflite_int8_allt_sps']); naive[name, B] = e['base_sps']

    def best(name, regime, B, precs=PRECS):  # best GPU matrix precision (median), with its CI
        c = max((C[f'{name}|{p}|{regime}|{B}'] for p in precs), key=lambda c: c['sps_median']); return c

    env = res['env']
    chained_log('p1.gpu.env', dict(device=env['device']), None, None, 0, 'MEASURED', 'GPU lane environment', '', extra=env)
    for name in TPUT_OPS:
        for prec in PRECS + (['cufft'] if name == 'dft256' else []):
            s = res['snr'][f'{name}|{prec}']
            chained_log(f'p1.gpu.snr.{name}.{prec}', dict(op=name, prec=prec, test='seed2x512'), s, acc32[name] if prec == 'int8' else None, 0,
                        'MEASURED', f'RTX 5080 {prec} output SNR vs float64 matrix product (dB)', 'CPU naive int8 int32-accumulator SNR (dB)' if prec == 'int8' else '')
    for key, c in C.items():
        n, B = c['op'], c['B']
        sp = c['sps_median'] / strict[n, B]
        chained_log(f'p1.gpu.tput.{n}.{c["prec"]}.{c["regime"]}.b{B}', dict(op=n, prec=c['prec'], regime=c['regime'], B=B, reps=c['reps']),
                    c['sps_median'], strict[n, B], c['wall_s'], 'MEASURED', f'RTX 5080 {c["prec"]} {c["regime"]} signals/s (median of {c["reps"]})',
                    'best CPU signals/s at same B (section 1 proof rows)',
                    extra=dict(ci95=c['ci95'], calls_per_rep=c['calls_per_rep'], speedup_vs_strict_cpu=sp, speedup_vs_naive_fastalg=c['sps_median'] / naive[n, B],
                               naive_fastalg_sps=naive[n, B], cpu_check_same_session=res['cpu_check'][f'{n}|{B}']))

    # ---------------- verdicts, exactly as pre-registered ----------------
    V = {}
    b = best('dft256', 'device', 1024); V['G1'] = dict(obs=b['sps_median'], ci=b['ci95'], prec=b['prec'], thr=5 * strict['dft256', 1024],
        verdict='WIN' if b['ci95'][0] >= 5 * strict['dft256', 1024] else 'FALSIFIED' if b['ci95'][1] < strict['dft256', 1024] else 'INCONCLUSIVE')
    b = best('dft256', 'device', 1); c1 = cpu['p1.tput.dft256.b1']['extra']['tflite_int8_1t_sps']
    V['G2'] = dict(obs=b['sps_median'], ci=b['ci95'], prec=b['prec'], thr=c1,
        verdict='CONFIRMED' if b['ci95'][1] < c1 else 'FALSIFIED' if b['ci95'][0] > c1 else 'INCONCLUSIVE')
    b = best('dft256', 'e2e', 1024); s = strict['dft256', 1024]
    V['G3'] = dict(obs=b['sps_median'], ci=b['ci95'], prec=b['prec'], thr=[0.5 * s, 2 * s],
        verdict='CONFIRMED' if 0.5 * s <= b['sps_median'] <= 2 * s else 'FALSIFIED (decisive GPU win)' if b['sps_median'] > 2 * s else 'FALSIFIED (decisive loss)')
    wins = {n: best(n, 'device', 1024)['ci95'][0] > strict[n, 1024] for n in TPUT_OPS}; nw = sum(wins.values())
    V['G4'] = dict(obs=nw, per_op=wins, thr=7, verdict='CONFIRMED' if nw >= 7 else 'FALSIFIED' if nw <= 5 else 'INCONCLUSIVE')
    xo = next((B for B in BATCHES if best('dft256', 'e2e', B)['sps_median'] > strict['dft256', B]), None)
    V['G5'] = dict(obs=xo, thr=[16, 256], verdict='CONFIRMED' if xo in (None, 16, 64, 256) else 'FALSIFIED' if xo <= 4 else 'INCONCLUSIVE')
    S = res['snr']
    g6 = {n: dict(fp32=S[f'{n}|fp32'] >= 100, fp16=S[f'{n}|fp16'] >= 50, int8=abs(S[f'{n}|int8'] - acc32[n]) <= 0.05) for n in TPUT_OPS}
    V['G6'] = dict(obs=g6, verdict='CONFIRMED' if all(all(v.values()) for v in g6.values()) else 'FALSIFIED')
    for g, v in V.items():
        obs = v['obs'] if isinstance(v['obs'], (int, float)) else None
        thr = v.get('thr') if isinstance(v.get('thr'), (int, float)) else None
        chained_log(f'p1.gpu.claim.{g}', dict(claim=g, prereg='t247/dsp/GPU_CLAIMS.md'), obs, thr, 0, 'MEASURED', f'{g} observed (see GPU_CLAIMS.md)', f'{g} threshold', extra=v)
        print(g, v['verdict'], json.dumps({k: v[k] for k in v if k not in ('per_op',)}, default=str)[:300])
    res['verdicts'] = V; res['strict_cpu'] = {f'{n}|{B}': s for (n, B), s in strict.items()}; res['naive_cpu'] = {f'{n}|{B}': s for (n, B), s in naive.items()}
    common.save_json('part1_gpu.json', res)
    # replace the section 1 NOT MEASURED marker with a pointer (append-only: new row, old row stays)
    chained_log('p1.gpu.tput', dict(device='rtx5080', lane='gpu_run'), best('dft256', 'device', 1024)['sps_median'], strict['dft256', 1024], 0, 'MEASURED',
                'RTX 5080 DFT-256 best signals/s, device-resident, B=1024', 'best CPU signals/s, B=1024',
                extra=dict(supersedes='p1.gpu.tput NOT MEASURED row of 2026-10-10', results='t247/results/part1_gpu.json'))


if __name__ == '__main__':
    log_main() if '--log' in sys.argv else gpu_main()
