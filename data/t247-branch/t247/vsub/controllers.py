"""Outer controllers that pick (f, V) each epoch for the virtual core. SIMULATION ONLY.
Every controller sees only what a real governor could: last-epoch phase counters, queue backlog, die temperature,
utilization and the Razor error-flag count. Only the Oracle reads the true model (reference upper bound)."""
import math, random
import sim
from sim import F_LEVELS, V_LEVELS, NF, NV

# worst-case corner table (Tj = 105 C, aging = +50 mV Vth, 30 mV droop): the classic static guardband
CORNER_T, CORNER_AGING, CORNER_DROOP = 105.0, 0.05, 0.03


def _guard_v(fi):
    f = F_LEVELS[fi]
    for vi, V in enumerate(V_LEVELS):
        pe, ps = sim.err_rates(f, V - CORNER_DROOP, CORNER_T, CORNER_AGING)
        if pe < 1e-9 and ps < 1e-12:
            return vi
    return NV - 1


GUARD_V = [_guard_v(i) for i in range(NF)]


class Fixed:
    def __init__(self, fi, vi, name):
        self.fi, self.vi, self.name = fi, vi, name

    def act(self, o):
        return self.fi, self.vi

    def observe(self, o, a):
        pass


def nominal():
    return Fixed(NF - 1, NV - 1, 'nominal_fixed')


def race_to_idle():
    return Fixed(NF - 1, GUARD_V[NF - 1], 'race_to_idle_guard')


class OnDemand:
    """Linux-ondemand-like: util > 0.8 -> jump to max f; util < 0.3 -> one step down. V from guardband table."""
    name = 'ondemand_guard'

    def __init__(self):
        self.fi = NF - 1

    def act(self, o):
        u = o.get('util', 1.0)
        if u > 0.8 or o.get('backlog', 0) > 1.0:
            self.fi = NF - 1
        elif u < 0.3:
            self.fi = max(0, self.fi - 1)
        return self.fi, GUARD_V[self.fi]

    def observe(self, o, a):
        pass


def qstate(o):
    ph = o.get('phase', 0)
    b = o.get('backlog', 0.0); bb = 0 if b < 1e-6 else (1 if b < 0.5 else (2 if b < 1.5 else 3))
    t = o.get('Tj', 40.0); tb = 0 if t < 50 else (1 if t < 70 else 2)
    ne = o.get('nerr', 0); cy = max(o.get('cycles', 1.0), 1.0); er = ne / cy
    eb = 0 if ne == 0 else (1 if er < 1e-5 else (2 if er < 1e-3 else 3))
    return ((ph * 4 + bb) * 3 + tb) * 4 + eb


NSTATE, NACT = 3 * 4 * 3 * 4, NF * NV


def reward(o, lam_miss=8.0, lam_sdc=200.0):
    return -o['E'] / 1e-3 - lam_miss * o['missed'] - lam_sdc * o['sdc']


class QLearn:
    """Tabular Q-learning over the full 9x11 (f, V) grid; 144 states. Optimistic-free zero init, eps-greedy."""
    name = 'qlearn'

    def __init__(self, seed, alpha=0.1, gamma=0.9, eps=1.0):
        self.Q = [[0.0] * NACT for _ in range(NSTATE)]
        self.r = random.Random(seed); self.alpha, self.gamma, self.eps = alpha, gamma, eps
        self.learn = True; self.s = None

    def act(self, o):
        s = qstate(o); self.s = s
        if self.learn and self.r.random() < self.eps:
            a = self.r.randrange(NACT)
        else:
            q = self.Q[s]; m = max(q); a = q.index(m)
        self.a = a
        return a // NV, a % NV

    def observe(self, o, a):
        if not self.learn:
            return
        s2 = qstate(o); rwd = reward(o)
        q = self.Q[self.s]; q[self.a] += self.alpha * (rwd + self.gamma * max(self.Q[s2]) - q[self.a])


class ModelBased:
    """Learns the timing-error boundary online as a table V_safe[f][T-bin] (the error curve's 'knee', nonparametric),
    from Razor flags only: starts at the guardband table, probes one V step lower with prob `probe`, commits a lower
    V after `commit` clean probes, and steps back up on any flag at the committed V (tracks aging / temperature drift).
    Then each epoch picks the (f, V_safe + margin) that minimises predicted power subject to a throughput forecast.
    Knows the power-model *form* (datasheet / power sensor), NOT the delay/error model."""
    name = 'model_based'
    TB = (50, 70, 90)

    def __init__(self, seed, probe=0.1, commit=3, margin=0):
        self.r = random.Random(seed); self.probe, self.commit, self.margin = probe, commit, margin
        self.vs = [[GUARD_V[fi]] * 4 for fi in range(NF)]; self.ok = [[0] * 4 for _ in range(NF)]
        self.ewma = 0.5; self.probing = False

    def tb(self, T):
        return sum(T >= x for x in self.TB)

    def act(self, o):
        T = o.get('Tj', 40.0); ph = o.get('phase', 0); b = o.get('backlog', 0.0); t = self.tb(T)
        self.ewma = 0.8 * self.ewma + 0.2 * o.get('arrived', 0.5)
        need = self.ewma + b / max(1, sim.DEADLINE - 2)
        best = None
        for fi, f in enumerate(F_LEVELS):
            rate = f if ph != 1 else 1 / (1 / f + sim.M_STALL)
            if rate < need and fi < NF - 1:
                continue
            vi = min(NV - 1, self.vs[fi][t] + self.margin); V = V_LEVELS[vi]; u = min(1.0, need / rate)
            P = u * (sim.CEFF[ph] * V * V * f + sim.leak(V, T)) + (1 - u) * sim.IDLE_FRAC * sim.leak(V, T)
            if best is None or P < best[0]:
                best = (P, fi, vi)
        _, fi, vi = best
        self.probing = self.vs[fi][t] > 0 and self.r.random() < self.probe
        if self.probing:
            vi = self.vs[fi][t] - 1
        self.t = t
        return fi, vi

    def observe(self, o, a):
        fi, vi = a; t = self.t
        if o.get('cycles', 0) < 1:
            return
        flag = o['nerr'] > 0
        if self.probing:
            if flag:
                self.ok[fi][t] = -2 * self.commit          # back off probing this cell for a while
            else:
                self.ok[fi][t] += 1
                if self.ok[fi][t] >= self.commit:
                    self.vs[fi][t] = max(0, self.vs[fi][t] - 1); self.ok[fi][t] = 0
        elif flag and vi <= self.vs[fi][t] + self.margin:
            self.vs[fi][t] = min(NV - 1, self.vs[fi][t] + 1); self.ok[fi][t] = -2 * self.commit


class Oracle:
    """Reads the TRUE error model and current phase (not available to a real governor). Reference only."""
    name = 'oracle_reference'

    def __init__(self, core):
        self.core = core

    def act(self, o):
        c = self.core; ph, a = c.tr[c.k]; T = c.Tj
        b = o.get('backlog', 0.0) + a
        due = sum(x[0] for x in c.q if x[1] <= c.k + 1) + (a if sim.DEADLINE <= 1 else 0)
        need = max(due, b / max(1, sim.DEADLINE - 1))
        best = None
        for fi, f in enumerate(F_LEVELS):
            for vi, V in enumerate(V_LEVELS):
                pe, ps = sim.err_rates(f, V - 0.03, T, c.aging)
                if pe > 1e-9 or ps > 1e-12:
                    continue
                cap = sim.capacity(f, ph, pe)
                if cap < need and fi < NF - 1:
                    continue
                u = min(1.0, b / cap) if cap > 0 else 1.0
                P = u * (sim.CEFF[ph] * V * V * f + sim.leak(V, T)) + (1 - u) * sim.IDLE_FRAC * sim.leak(V, T)
                if best is None or P < best[0]:
                    best = (P, fi, vi)
                break   # lowest safe V for this f is the cheapest
        return (best[1], best[2]) if best else (NF - 1, NV - 1)

    def observe(self, o, a):
        pass


def run_episode(ctrl, trace, seed, t_amb=25.0, aging=0.0, oracle=False):
    core = sim.Core(trace, seed, t_amb=t_amb, aging=aging)
    if oracle:
        ctrl = Oracle(core)
    o = dict(core.last)
    for _ in range(len(trace)):
        a = ctrl.act(o); o = core.step(*a); ctrl.observe(o, a)
    return core.summary()
