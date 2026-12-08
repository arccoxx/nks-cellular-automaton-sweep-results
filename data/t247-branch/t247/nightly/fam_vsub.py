"""t247 nightly family: virtual subprocessor DVFS (SIMULATION, not hardware). Plugs into the t237 engine as
KERNELS (fn(p, seed) -> dict(metric, baseline, hb, feats)) + SPECS (t237 spec JSON format). Pure python/math,
Python 3.9 compatible, < 1 s per call. metric = model-based online tuner nJ/op, baseline = naive baseline nJ/op."""
import os, sys
_H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_H), 'vsub'))
import sim  # noqa: E402
import controllers as C  # noqa: E402


def k_dvfs(p, s):
    """Model-based (online error-boundary table) DVFS controller vs a naive baseline on one virtual-core scenario.
    metric/baseline: energy per useful op (nJ), lower is better. A run that misses > 1% deadlines or has any
    expected silent corruption > 1e-12/cycle is reported with feats.feasible = 0."""
    n = int(p.get('epochs', 2000) * p.get('budget', 1))
    tr = sim.make_trace(p.get('workload', 'A_mixed'), n, s)
    kw = dict(t_amb=float(p.get('t_amb', 25.0)), aging=float(p.get('aging', 0.0)))
    m = C.run_episode(C.ModelBased(s, probe=float(p.get('probe', 0.1)), commit=int(p.get('commit', 3)),
                                   margin=int(p.get('margin', 0))), tr, s, **kw)
    b = p.get('baseline', 'nominal')
    bc = C.nominal() if b == 'nominal' else (C.OnDemand() if b == 'ondemand' else C.Fixed(3, C.GUARD_V[3], 'static_1GHz'))
    r = C.run_episode(bc, tr, s, **kw)
    feas = float(m['miss_rate'] <= 0.01 and m['sdc_per_cycle'] < 1e-12)
    return dict(metric=float(m['nJ_per_op']), baseline=float(r['nJ_per_op']), hb=False,
                feats=dict(miss=float(m['miss_rate']), err=float(m['err_per_cycle']), feasible=feas,
                           base_miss=float(r['miss_rate']), units='nJ/op'))


KERNELS = {'t247_dvfs': k_dvfs}

SPECS = [
    {"id": "T247-VSUB-01", "title": "Virtual core: model-based DVFS vs nominal fixed clock", "source": "t247/vsub/README.md",
     "rank": 247, "star": False, "kernel": "t247_dvfs", "params": {"baseline": "nominal"}, "feasible": True, "note": "",
     "grid": {"workload": ["A_mixed", "B_bursty"], "t_amb": [25, 45], "aging": [0.0, 0.04], "probe": [0.05, 0.1, 0.2],
              "commit": [2, 3, 5], "margin": [0, 1]},
     "baseline": "fixed nominal 2.0 GHz / 1.10 V", "label": "SIMULATION, not hardware", "prior_sim_result": "t247/results/part4_vsub.json"},
    {"id": "T247-VSUB-02", "title": "Virtual core: model-based DVFS vs ondemand governor with worst-case guardband",
     "source": "t247/vsub/README.md", "rank": 247, "star": False, "kernel": "t247_dvfs", "params": {"baseline": "ondemand"},
     "feasible": True, "note": "",
     "grid": {"workload": ["A_mixed", "B_bursty"], "t_amb": [25, 35, 45], "aging": [0.0, 0.02, 0.04], "probe": [0.1], "margin": [0, 1]},
     "baseline": "Linux-ondemand-like governor, V from worst-case guardband table", "label": "SIMULATION, not hardware",
     "prior_sim_result": "t247/results/part4_vsub.json"},
]
