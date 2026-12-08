"""Regenerate every t247 result + proof line from scratch, sequentially (deterministic seeds; BelowNormal priority).
Part 1 needs TensorFlow (CPU): pass --py-tf <python with tensorflow>, default C:\\src\\t247-venv\\Scripts\\python.exe.
Usage:  python t247/run_all.py [--fresh] [--py-tf PATH]
--fresh moves an existing proof.jsonl aside (proof.jsonl.prev) before running."""
import os, sys, subprocess, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import common

PY_TF = sys.argv[sys.argv.index('--py-tf') + 1] if '--py-tf' in sys.argv else r'C:\src\t247-venv\Scripts\python.exe'
STEPS = [('dsp/run.py', PY_TF), ('dsp/chart.py', PY_TF), ('theory/run.py', sys.executable), ('natural/run.py', sys.executable),
         ('vsub/run.py', sys.executable), ('nks/run.py', sys.executable)]

if __name__ == '__main__':
    if '--fresh' in sys.argv and os.path.exists(common.PROOF):
        os.replace(common.PROOF, common.PROOF + '.prev')
    env = dict(os.environ); env.pop('T247_PROOF', None); env.pop('T247_QUICK', None); env['CUDA_VISIBLE_DEVICES'] = ''
    for script, py in STEPS:
        t = time.perf_counter(); p = subprocess.run([py, os.path.join(H, script)], env=env, capture_output=True, text=True)
        print(f'{script:18s} rc={p.returncode} {time.perf_counter() - t:7.1f}s', flush=True)
        if p.returncode:
            print(p.stdout[-2000:], p.stderr[-3000:])
