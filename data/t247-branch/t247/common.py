"""t247 shared helpers: deterministic seeds, proof logging, BelowNormal CPU priority. Zero LLM tokens, $0."""
import hashlib, json, os, sys, time, ctypes

ROOT = os.path.dirname(os.path.abspath(__file__))
PROOF = os.environ.get('T247_PROOF') or os.path.join(ROOT, 'proof.jsonl')
RESULTS = os.path.join(ROOT, 'results')
CHARTS = os.path.join(ROOT, 'charts')


def below_normal():
    """Drop this process to BelowNormal priority so heavy CPU work does not slow other jobs on the rig."""
    if sys.platform == 'win32':
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    else:
        try:
            os.nice(10)
        except Exception:
            pass


below_normal()


def params_hash(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _f(x):
    try:
        x = float(x)
        return x if x == x and abs(x) != float('inf') else None
    except Exception:
        return None


def log(exp_id, params, metric, baseline_metric, wall_s, label, metric_name='', baseline_name='', extra=None, proof=PROOF):
    """Append one proof line. label must be 'MEASURED' or 'SIMULATION' (or 'NOT MEASURED')."""
    assert label in ('MEASURED', 'SIMULATION', 'NOT MEASURED'), label
    rec = dict(ts=time.strftime('%Y-%m-%dT%H:%M:%S%z'), exp_id=exp_id, params_hash=params_hash(params),
               metric=_f(metric), baseline_metric=_f(baseline_metric), wall_s=round(float(wall_s), 6), tokens=0,
               label=label, metric_name=metric_name, baseline_name=baseline_name, params=params)
    if extra:
        rec['extra'] = extra
    seen = _seen(proof)
    if label == 'SIMULATION' and _key(rec) in seen and not os.environ.get('T247_LOG_ALL'):
        # a deterministic rerun reproduced an existing row exactly: append only on change (work/VALUE.md: a rerun returns 0;
        # 10/13 21:09 the portal nks lane re-appended 110 identical rows). The caller still gets the row (rec['unchanged']).
        rec['unchanged'] = True
        # still provable: one small append-only row per reproduction (worth 0 value, but "re-ran and reproduced" is evidence)
        with open(os.path.join(os.path.dirname(proof), 'reproductions.jsonl'), 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(ts=rec['ts'], exp_id=exp_id, params_hash=rec['params_hash'], metric=rec['metric'])) + '\n')
        return rec
    with open(proof, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, default=str) + '\n')
    seen.add(_key(rec))
    return rec


_SEEN = {}


def _key(r):
    return (r.get('exp_id'), r.get('params_hash'), r.get('metric'), r.get('baseline_metric'))


def _seen(proof):
    """Keys of rows already in `proof` (read once per process)."""
    if proof not in _SEEN:
        keys = set()
        try:
            with open(proof, encoding='utf-8') as fh:
                for line in fh:
                    try:
                        keys.add(_key(json.loads(line)))
                    except ValueError:
                        continue
        except FileNotFoundError:
            pass
        _SEEN[proof] = keys
    return _SEEN[proof]


def save_json(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, name)
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1, default=str)
    return p


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


if __name__ == '__main__' and sys.argv[1:] == ['--selftest']:
    import tempfile
    pf = os.path.join(tempfile.mkdtemp(), 'proof.jsonl')
    a1 = log('x', {'n': 1}, 0.5, 0.25, 0.1, 'SIMULATION', proof=pf)
    a2 = log('x', {'n': 1}, 0.5, 0.25, 0.2, 'SIMULATION', proof=pf)            # identical rerun: not appended
    a3 = log('x', {'n': 1}, 0.6, 0.25, 0.1, 'SIMULATION', proof=pf)            # changed metric: appended
    a4 = log('t', {'n': 1}, 9.0, 1.0, 0.1, 'MEASURED', proof=pf)
    a5 = log('t', {'n': 1}, 9.0, 1.0, 0.1, 'MEASURED', proof=pf)               # MEASURED always appends
    _SEEN.clear()
    a6 = log('x', {'n': 1}, 0.5, 0.25, 0.3, 'SIMULATION', proof=pf)            # fresh process reads the file
    rows = open(pf, encoding='utf-8').read().splitlines()
    assert len(rows) == 4 and a2.get('unchanged') and a6.get('unchanged') and not a3.get('unchanged'), rows
    rep = [json.loads(x) for x in open(os.path.join(os.path.dirname(pf), 'reproductions.jsonl'), encoding='utf-8')]
    assert [(r['exp_id'], r['metric']) for r in rep] == [('x', 0.5), ('x', 0.5)], rep
    print('selftest ok')
