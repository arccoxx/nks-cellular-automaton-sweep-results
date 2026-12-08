"""Virtual clock/voltage-tunable core + workloads. SIMULATION ONLY: nothing here touches real hardware,
voltage regulators, clocks or glitch injectors. Deterministic in (seed). Pure python + math for speed.

Model (per epoch, dt = 1 ms):
  critical-path delay  d = K * V / (V - Vth)^ALPHA * (1 + KT*(Tj - 25)),  Vth = VTH0 + aging + droop noise
  timing error / cycle p_err = Phi((d - P) / (SIG*d)),   P = 1/f        (Razor-detected, replay cost R cycles)
  silent error / cycle p_sdc = Phi((d - (1+W)*P) / (SIG*d))             (beyond Razor shadow-latch window W)
  throughput compute   = f / (1 + R*p_err)       memory-bound = 1 / (1/f + M) / (1 + R*p_err)
  power active         = Ceff(phase) * V^2 * f + leak(V, Tj),  leak = L0 * V * exp(KV*(V-1)) * exp(KL*(Tj-25))
  power idle (gated)   = IDLE_FRAC * leak
  thermal RC           Tj <- Tj + dt/tau * (Tamb + Rth*P - Tj)
  queue: arrivals carry a deadline of D epochs; expired work is counted as a deadline miss.
"""
import math, random

F_LEVELS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]          # GHz
V_LEVELS = [round(0.60 + 0.05 * i, 2) for i in range(11)]          # 0.60 .. 1.10 V
NF, NV = len(F_LEVELS), len(V_LEVELS)
VTH0, ALPHA, KT, SIG, W, R_REPLAY, M_STALL = 0.30, 1.3, 0.0015, 0.04, 0.30, 10.0, 0.8
L0, KV, KL, IDLE_FRAC, RTH, TAU, DT = 0.40, 3.0, 0.025, 0.10, 15.0, 50.0, 1.0   # W, 1/V, 1/K, -, K/W, ms, ms
CEFF = {0: 1.0, 1: 0.6, 2: 0.3}                                     # nF: compute, memory, idle phase
DEADLINE = 5
# K chosen so that a fresh die at 25 C and V = 1.0 V has delay 1/3.0 ns
K_DELAY = (1 / 3.0) / (1.0 / (1.0 - VTH0) ** ALPHA)


def phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def delay(V, Tj, aging):
    vth = VTH0 + aging
    if V - vth <= 0.02:
        return 1e9
    return K_DELAY * V / (V - vth) ** ALPHA * (1 + KT * (Tj - 25))


def err_rates(f, V, Tj, aging):
    d = delay(V, Tj, aging); P = 1.0 / f
    return phi((d - P) / (SIG * d)), phi((d - (1 + W) * P) / (SIG * d))


def leak(V, Tj):
    return L0 * V * math.exp(KV * (V - 1.0)) * math.exp(KL * (min(Tj, 125) - 25))


def capacity(f, phase, p_err):
    """useful Mops per epoch (dt = 1 ms) at frequency f GHz."""
    if p_err > 0.2:   # replay storm: core livelocks, no forward progress
        return 0.0
    rate = f if phase != 1 else 1.0 / (1.0 / f + M_STALL)     # Gops/s
    return rate / (1 + R_REPLAY * p_err) * DT          # Gops/s * 1 ms = Mops per epoch


WORKLOADS = {
    # name: (stay prob, phase probs [compute, memory, idle], compute demand Mops/epoch, memory demand, burst sd)
    'A_mixed': (0.95, [0.45, 0.35, 0.20], 1.0, 0.45, 0.15),
    'B_bursty': (0.80, [0.40, 0.20, 0.40], 1.35, 0.55, 0.35),   # unseen at training time
}


def make_trace(name, n, seed):
    stay, pp, dc, dm, sd = WORKLOADS[name]
    r = random.Random(seed * 7919 + 13); ph = 0; tr = []
    for _ in range(n):
        if r.random() > stay:
            u = r.random(); ph = 0 if u < pp[0] else (1 if u < pp[0] + pp[1] else 2)
        base = dc if ph == 0 else (dm if ph == 1 else 0.0)
        a = max(0.0, base * (1 + sd * r.gauss(0, 1))) if base else 0.0
        tr.append((ph, a))
    return tr


class Core:
    def __init__(self, trace, seed, t_amb=25.0, aging=0.0, droop_sd=0.01):
        self.tr, self.t_amb, self.aging, self.droop_sd = trace, t_amb, aging, droop_sd
        self.r = random.Random(seed * 104729 + 7)
        self.Tj = t_amb + 10; self.k = 0; self.q = []
        self.E = self.done = self.arr = self.miss = self.errs = self.sdc = self.cyc = 0.0
        self.last = dict(phase=0, backlog=0.0, Tj=self.Tj, p_err=0.0, util=0.0, arrived=0.0)

    def step(self, fi, vi):
        f, V = F_LEVELS[fi], V_LEVELS[vi]
        ph, a = self.tr[self.k]
        if a > 0:
            self.q.append([a, self.k + DEADLINE]); self.arr += a
        Veff = V - abs(self.r.gauss(0, self.droop_sd))           # supply droop only lowers V
        p_err, p_sdc = err_rates(f, Veff, self.Tj, self.aging)
        cap = capacity(f, ph, p_err)
        backlog = sum(x[0] for x in self.q)
        work = min(cap, backlog); u = work / cap if cap > 0 else (1.0 if backlog > 0 else 0.0)
        rem = work
        while rem > 1e-12 and self.q:
            t = min(rem, self.q[0][0]); self.q[0][0] -= t; rem -= t
            if self.q[0][0] <= 1e-12:
                self.q.pop(0)
        missed = 0.0
        while self.q and self.q[0][1] <= self.k:
            missed += self.q.pop(0)[0]
        Pact = CEFF[ph] * V * V * f + leak(V, self.Tj)
        P = u * Pact + (1 - u) * IDLE_FRAC * leak(V, self.Tj)
        E = P * DT * 1e-3                                           # J
        cycles = u * f * 1e6 * DT                                   # cycles in the epoch
        lam = p_err * cycles                                        # Razor flags (observable counter)
        if lam < 1e-9:
            nerr = 0
        elif lam > 50:
            nerr = max(0, int(round(lam + math.sqrt(lam) * self.r.gauss(0, 1))))
        else:
            nerr, t = 0, self.r.expovariate(1.0)
            while t < lam:
                nerr += 1; t += self.r.expovariate(1.0)
        self.Tj += DT / TAU * (self.t_amb + RTH * P - self.Tj)
        self.E += E; self.done += work; self.miss += missed; self.errs += p_err * cycles; self.sdc += p_sdc * cycles
        self.cyc += cycles; self.k += 1
        self.last = dict(phase=ph, backlog=sum(x[0] for x in self.q), Tj=self.Tj, p_err=p_err, util=u, arrived=a,
                         E=E, missed=missed, work=work, cap=cap, nerr=nerr, cycles=cycles,
                         sdc=p_sdc * cycles)
        return self.last

    def summary(self):
        return dict(nJ_per_op=1e9 * self.E / max(self.done * 1e6, 1.0), miss_rate=self.miss / max(self.arr, 1e-9),
                    err_per_cycle=self.errs / max(self.cyc, 1.0), sdc_per_cycle=self.sdc / max(self.cyc, 1.0),
                    ops_per_J=self.done * 1e6 / max(self.E, 1e-12), energy_J=self.E, done_Mops=self.done)
