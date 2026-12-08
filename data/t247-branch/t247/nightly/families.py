"""t247 cheap families for the t237 overnight engine (numpy only, Python 3.9 / numpy 1.26 compatible, zero tokens).

How they plug in (on the t237-engine branch, NOT edited from here):
  1. In t237-engine/engine/sims.py, after the KERNELS dict:
         import sys; sys.path.insert(0, '<repo>/t247/nightly')
         from families import KERNELS as T247_KERNELS; KERNELS.update(T247_KERNELS)
  2. Export the specs once:  python t247/nightly/families.py --write-specs <repo>/t237-engine/specs
     (writes T247-*.json in the engine's spec format; run_engine.py globs specs/*.json and keeps feasible ones).
  3. The nightly Task Scheduler job then samples them like any other spec. Every kernel returns
     dict(metric, baseline, hb, feats) and is labelled 'SIMULATION, not hardware'.
Self-test:  python t247/nightly/families.py --selftest   (runs every kernel once at default params, prints wall time)."""
import os, sys, json, time, importlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)

KERNELS, SPECS = {}, []
for mod in ('fam_dsp', 'fam_theory', 'fam_natural', 'fam_vsub', 'fam_nks'):
    try:
        m = importlib.import_module(mod)
    except ImportError as e:  # a family file may be absent on a partial checkout
        print(f'[t247 families] skip {mod}: {e}', file=sys.stderr); continue
    KERNELS.update(m.KERNELS); SPECS.extend(m.SPECS)

if __name__ == '__main__':
    if '--write-specs' in sys.argv:
        d = sys.argv[sys.argv.index('--write-specs') + 1]; os.makedirs(d, exist_ok=True)
        for s in SPECS:
            json.dump(s, open(os.path.join(d, s['id'] + '.json'), 'w'), indent=1)
        print(f'wrote {len(SPECS)} specs to {d}')
    if '--selftest' in sys.argv:
        for s in SPECS:
            t = time.perf_counter(); r = KERNELS[s['kernel']](dict(s.get('params', {})), 0)
            print(f"{s['id']:14s} {s['kernel']:20s} metric={r['metric']:.4g} baseline={r['baseline']:.4g} hb={r['hb']} {time.perf_counter() - t:.3f}s")
