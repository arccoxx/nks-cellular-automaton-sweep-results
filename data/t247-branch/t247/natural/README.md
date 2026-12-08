# t247 Part 3 - Natural computation (ALL SIMULATION)

Run: `python3.12 t247/natural/run.py` (~20 s on the rig, BelowNormal priority, deterministic seeds, zero tokens).
Writes `t247/results/part3_natural.json`, `t247/charts/03_natural.png`, and one proof line per config in `t247/proof.jsonl`
(or `$T247_PROOF`). Kernels live in `natlib.py`; cheap nightly versions are in `t247/nightly/fam_natural.py`.

## (a) Oscillator swarm as associative memory
N=100 Kuramoto phase oscillators coupled by the Hebbian matrix W, plus a 2nd-harmonic injection-locking term
(`-K2 sin 2theta`, K2=0.3) that pushes phases to {0, pi}. The probe sets the initial phases. Readout is sign(cos theta).
**Baseline:** a Hopfield asynchronous sign network on the same W (10 sweeps). Upper bound: nearest stored pattern.
Naive floor: the probe with no cleanup. 5 memory draws x 100 probes per cell.

| load P/N | flip | oscillator overlap | Hopfield overlap | nearest-nbr | probe (no cleanup) |
|---|---|---|---|---|---|
| 0.04 | 0.2 | 0.995 | 0.999 | 1.000 | 0.599 |
| 0.08 | 0.2 | 0.992 | 0.996 | 1.000 | 0.596 |
| 0.12 | 0.2 | 0.879 | 0.925 | 1.000 | 0.607 |
| 0.14 | 0.2 | 0.735 | 0.827 | 1.000 | 0.597 |
| 0.20 | 0.2 | 0.480 | 0.599 | 1.000 | 0.604 |
| 0.12 | 0.3 | 0.674 | 0.716 | 0.991 | 0.405 |

**Result:** the oscillators do retrieve memories. They are **never better than Hopfield in any of the 18 cells**.
Up to load 0.08 the gap is <= 0.03. Above that it widens to 0.035-0.13 overlap. The oscillators are also about 20x slower in numpy (0.4-0.6 s vs 0.02-0.03 s per 500 probes).
At high load both are far below nearest-neighbour, which is trivially optimal when the patterns are stored explicitly.
The only case for the oscillators is analog hardware, where the dynamics are free. In a digital simulation they lose.

## (b) Spontaneous association learning (which sensors co-vary)
16 event channels in 4 hidden groups. Each group source fires as Poisson at 2 Hz, each member joins a source event with
p=0.6 (5 ms jitter), and every channel adds 4 Hz of background spikes. **Method:** an online pulse-coupled Hebbian learner.
Each spike of i adds the exponentially decayed trace of every other channel (tau=20 ms, STDP-like, one pass, no binning,
O(C) memory). **Baseline:** a Pearson correlation matrix of counts in 1 s bins, i.e. a plain sensor-rate log. We also
ran a stronger baseline: correlation with matched 20 ms bins. Metric: same-group pair AUC, 10 seeds per duration.

| seconds of data | Hebbian/STDP AUC | corr 1 s bins (baseline) | corr 20 ms bins |
|---|---|---|---|
| 2 | 0.677 | 0.549 | 0.730 |
| 10 | 0.855 | 0.583 | 0.881 |
| 20 | 0.949 | 0.645 | 0.971 |
| 50 | 0.993 | 0.765 | 0.999 |
| 200 | 1.000 | 0.919 | 1.000 |

Data needed to reach AUC 0.95: Hebbian **20.6 s**, corr 20 ms **17.0 s**, corr 1 s **never within 200 s**.
**Result:** the gain comes from the coincidence timescale, not from being "natural". A correlation matrix at the right
bin width is slightly *more* sample-efficient. The Hebbian learner's advantages are that it is online, uses no bins,
and needs O(C) state, which suits the ESP32.

## (c) Bayesian integration vs oscillator phase code: clock tracking
True phase follows a 2-state random walk (frequency random walk q_w=1e-6, phase noise q_phi=1e-4, w0=0.05 rad/burst).
Each burst gives one complex sample at the stated SNR, T=3000 bursts, 3 seeds, RMSE after 200 bursts of burn-in.
Methods: a 2-state Kalman filter (wrapped innovation), a 1000-particle filter (full complex likelihood), and a 2nd-order PLL,
which is a numerically controlled oscillator (Kp tuned on a separate seed, Ki=Kp^2/4). **Baselines:** the last measurement
and a circular moving average with M tuned on a separate seed. The table shows the better of the two.

| SNR dB | best naive | Kalman | particle | PLL oscillator |
|---|---|---|---|---|
| -10 | 0.967 | 0.690 | **0.385** | 0.717 |
| -5 | 0.591 | 0.307 | **0.235** | 0.304 |
| 0 | 0.320 | 0.201 | **0.162** | 0.198 |
| 5 | 0.194 | 0.124 | **0.115** | 0.129 |
| 10 | 0.164 | 0.072 | 0.071 | 0.074 |
| 20 | 0.071 | 0.032 | 0.032 | 0.032 |
| 30 | 0.022 | 0.014 | 0.014 | 0.014 |

Cost (numpy, per burst): PLL ~0.6 us, Kalman ~10 us, particle filter ~100 us.
**Result:** all three beat the naive baselines at every SNR (1.35x to 2.5x lower RMSE). The PLL matches Kalman within
about 5% at every SNR for about 15x less compute, because a tuned 2nd-order PLL is essentially the steady-state Kalman
filter. The particle filter is the only method that clearly wins, and only at <= 0 dB (where it is 1.2x to 1.8x better
than Kalman) because it uses the full non-Gaussian likelihood. Its cost is about 150x the PLL.

## Honest caveats
- All results are SIMULATION with synthetic generative models chosen by us, not Pluto+ captures.
- The PLL and moving-average hyperparameters were tuned on a held-out seed. The KF and PF were given the true noise model,
  which favours them.
- The oscillator memory used one coupling recipe (Hebbian + SHIL, K2=0.3, Euler dt=0.1). Other couplings (e.g.
  pseudo-inverse) could change (a). We did not sweep them here; the nightly family T247-NAT-01 sweeps K2 and steps.
- Wall times are from single-threaded numpy on the rig and are not a hardware-oscillator cost model.
