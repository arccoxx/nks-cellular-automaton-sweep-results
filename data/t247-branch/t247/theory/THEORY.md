# t247 part 2 — the time coprocessor (theory + ablation)

Labels: every number in this file is **SIMULATION** (a model of a 2-RX receive-only Pluto+, its clock and an ESP32
node). No hardware was in the loop. Nothing transmits. Code: `t247/theory/run.py` (experiments) and
`t247/nightly/fam_theory.py` (the simulator and two nightly kernels). Results: `t247/results/part2_theory.json`,
one proof line per configuration in `t247/proof.jsonl` (`exp_id` prefix `t247.p2.`). Chart: `t247/charts/02_theory.png`.
Deterministic: training runs use seeds 0–7, test runs seeds 100–103 (each run draws its own physical parameters), the
model seeds are fixed, and the whole script takes about 50 s on one core.

## 1. What a time coprocessor is, in general

A time coprocessor keeps one estimate of "now" and the quantities that make it up, and answers questions about it. It
holds an **over-specified state**: more terms than a minimal clock model needs:

| term | symbol | minimal role | why keep it anyway |
|---|---|---|---|
| time error | x (ns) | the thing we want | timestamps, ordering |
| frequency | y (ppb = ns/s) | dx/dt | holdover, forecasting |
| phase | φ (rad) | 2π·x/λ mod 2π (fine time, ambiguous) | sub-ns resolution, coherent combining |
| power | P (W) | — | heat changes y (crystal tempco); workload marker |
| energy | E (J) | ∫P dt (redundant with P) | independent counter, gives a thermal-state proxy, can be checked against P |
| information | I (bits/epoch) | ½·log2(1+SNR) of the reference | how much each measurement is worth |
| uncertainty | σ (ns) | filter posterior std (redundant with I's history) | error bars, gating, scheduling |

General uses:
- **Clock discipline and holdover.** Steer a local oscillator to a reference. When the reference drops out, forecast
  x and y from the state, including heat.
- **Timestamping.** Put a calibrated time and an error bar on every sample, packet or experiment.
- **TDOA / ToF / ranging.** Differences of timestamps across receivers. Phase gives fine resolution and time resolves
  the integer-cycle ambiguity.
- **Coherent integration.** Integrating longer than the coherence time requires predicting phase. Frequency and
  heat drive that prediction.
- **Scheduling.** Run work when the predicted uncertainty is small. Budget energy per bit of information gained.
- **Causal ordering.** Order events by a time estimate with an error bar. Order them only when the error bars do not
  overlap (Lamport-style partial order plus physical time).
- **Anomaly and fault detection.** Several measurements of one physical state must agree:
  x_{t+1} − x_t ≈ y_t, Δφ ≈ 2π·y·Δt/λ, ΔE ≈ P·Δt. A disagreement marks a fault (spike, cycle slip, stuck counter,
  spoofed reference).

## 2. Our stack (SIMULATION / analysis only)

**Pluto+ with 2 RX channels, receive only (TX never enabled).** The two channels share one LO. The phase difference
between channels for a far-field source at bearing θ is

    Δψ = 2π·d·sinθ/λ + ψ0 + n      (mod 2π)

Here d is the antenna spacing, ψ0 is the unknown inter-channel phase offset (cables, front end; it drifts with
temperature) and n is noise and multipath. **Self-calibrated spacing.** Use K sources whose bearings are known from
their own receive-only data: FM/TV towers at surveyed positions, ADS-B aircraft that broadcast their own GPS positions
at 1090 MHz, or fixed beacons. The estimator profiles ψ0 out:

    d̂ = argmax_d | Σ_k exp(j(Δψ_k − 2π d sinθ_k/λ)) |,    ψ̂0 = arg Σ_k exp(j(Δψ_k − 2π d̂ sinθ_k/λ))

This is a 1-D periodogram in d. Its CRLB is var(d̂) ≈ (λ/2π)²·σ_n² / Σ_k (sinθ_k − mean sinθ)². Ambiguity: when d > λ/2,
side peaks appear at d ± λ/Δ(sinθ). They are rejected only when the bearings are spread well and K is large enough.
That is exactly what the experiment shows (Section 5, Task C). Once d is known, the AoA of unknown sources follows from
arcsin((Δψ − ψ̂0)·λ/(2πd)), which is unambiguous only for d ≤ λ/2.

**ESP32 as a low-power timestamp and sensor node.** The ESP32 has a 40 MHz crystal (typically ±10–20 ppm, with a
tempco) and a much worse RC slow clock in deep sleep (percent-level error). Its time error follows the same x/y/P/E
model. Its own radio load and duty cycle heat the board, so P and E carry information about y. That is the coupling
our simulator models. GPS-less, receive-only discipline: passively timestamp beacons that are already on the air.
Examples are Wi-Fi AP beacons carrying a µs TSF in promiscuous receive mode, or the Pluto+'s timestamps of a common
broadcast. Then run the same Kalman filter. Not built here; this part is analysis only.

**The t237 overnight engine as the consumer.** The engine schedules experiments by expected information per second
(t237 THEORY §1). A time coprocessor gives it three things: (i) trustworthy `wall_s` and timestamps on proof lines;
(ii) information and uncertainty terms, so a run can be scheduled when its measurement is worth most; (iii) energy
per experiment, so the objective can become EIG per joule. The two kernels in `t247/nightly/fam_theory.py`
(`t247_state_ablation`, `t247_selfcal`) plug into the engine's `KERNELS` dict. Each takes under 0.1 s per call.

## 3. The over-specified state model

State s_t = (x, y, φ, P, E, I, σ), hidden drivers (temperature Θ, ambient Θa, reference SNR), epoch Δt = 1 s:

    Θ_{t+1} = Θ_t + (Θa_t + R_th·P_t − Θ_t)/τ_th                    (thermal RC; R_th 5–10 K/W, τ 200–500 s)
    y_t     = y0 + k_T·(Θ_t − 30) + w_y,t,   w_y random walk         (k_T 5–15 ppb/K; 0 in the control)
    x_{t+1} = x_t + y_t·Δt + w_x                                     (ns)
    φ_t     = 2π·x_t/λ (mod 2π),  λ = 1000 ns                        (reference tone)
    E_t     = Σ_{u≤t} P_u·Δt·(1+g)                                   (cumulative counter, gain error g)
    I_t     = ½·log2(1 + SNR_t),  SNR = AR(1) fading − 15 dB occlusions
    σ_t     = sqrt(P_xx) of a 2-state KF on (z_time, z_freq) with R_t ∝ 1/SNR_t

Observations: z_time = x + n(σ ∝ SNR^-½); z_freq = y + n; z_φ = φ + slip + n; z_P = P + n; z_E = E + n.
Faults (2% of epochs when on): timestamp spike (150–600 ns), persistent carrier cycle slip (±π/2), stuck energy
counter, frequency glitch/spoof (20–60 ppb).

**Redundant in principle:** x is determined by y and φ (x_t − x_{t−1} = y·Δt; φ = 2πx/λ). E is determined by P (E = ∫P).
σ is determined by the history of I. **Why redundancy can still help:** (a) noise averaging, since independent sensors
of the same quantity can be combined; (b) a summary statistic, since E over the last 300 s is a thermal-state proxy
that a memoryless model cannot get from P_t alone; (c) consistency checks, since a fault in one sensor breaks an
identity the others still satisfy; (d) heteroscedastic error bars, since I and σ say when the other terms are noisy.

Features per term use **only that term's own measurements**: value and first difference. Phase uses sin, cos and the
wrapped difference. Time uses the difference only, because absolute offset is a nuisance. Energy uses its 1-s and
300-s increments. Task A target: x_{t+60} − x_t, the 60-s time-error increment. Models: ridge (closed form) and
HistGradientBoosting (200 iterations). Both predict the residual over persistence.

## 4. Experiments (all SIMULATION)

- **A** forecast of the 60-s time-error increment. Thermal coupling on, or off (control); faults 0% or 2%. Feature
  sets: all 7, the reduced model (time + frequency + phase), each leave-one-out, the reduced model plus each extra
  term, and two pairs (−power−energy, −information−uncertainty). Naive baselines: persistence (measured frequency × H)
  and the mean predictor.
- **MI**: kNN mutual information (k = 5, sklearn's Kraskov-type estimator, 6000 samples) of each term with the target,
  with the residual over persistence, and with the residual of the reduced model (the *conditional/incremental*
  contribution). A permuted-target **null floor** is reported for each.
- **A2/A3** error bars: can the extra terms predict how big the reduced model's error will be? A2 is a learned HGB on
  log|residual| (baseline: constant). A3 is the zero-training Spearman ρ between a raw term and |residual| (baseline ρ = 0).
- **B** fault detection at each epoch: logistic regression and HGB; ROC AUC and recall at a 1% false-alarm rate per
  fault type. Naive baselines: constant (AUC 0.5) and the single consistency score |Δz_time − z_freq|.
- **C** 2-RX spacing self-calibration: K ∈ {3, 5, 8, 16, 32} sources and phase noise ∈ {0.05, 0.2, 0.5, 1.0} rad,
  60 trials each, true d uniform in 0.3–1.5 λ, ψ0 unknown. Naive baseline: a nominal tape-measured spacing,
  σ = 0.05 λ.

## 5. Results (SIMULATION; ridge unless noted; test runs never seen in training)

**Task A: 60-s forecast RMSE (ns)**

| condition | mean pred. | persistence | reduced (t,f,φ) | all 7 | −power | −energy | −power−energy | −info−unc | −time | −freq | −phase |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heat→clock, no faults | 3819 | 539.3 | 431.1 | **357.9** | 358.7 | 367.1 | 431.5 | 357.7 | 357.9 | 483.9 | 358.6 |
| heat→clock, 2% faults | 3819 | 570.1 | 448.1 | **378.7** | 383.5 | 386.6 | 448.5 | 378.4 | 378.7 | 519.3 | 381.6 |
| control, no faults | 2044 | 443.4 | **301.4** | 301.5 | 301.5 | 301.5 | 301.5 | 301.4 | 301.5 | 443.1 | 302.3 |
| control, 2% faults | 2044 | 479.3 | **324.0** | 324.1 | 324.1 | 324.1 | 324.0 | 324.0 | 324.1 | 479.0 | 327.1 |

- When heat moves the clock, the 7-term model beats the reduced model by **17.0%** (431.1 → 357.9 ns) and beats
  persistence by 33.6%. In the control, where there is no physical coupling, the gain is **0.0%**. The extra terms
  carry no spurious signal.
- **Leave-one-out understates redundant groups.** Dropping power alone costs 0.2%, and dropping energy alone costs
  2.6%, but dropping both costs 20.6%. Information and uncertainty contribute nothing to the mean forecast.
- With **HGB** the picture is weaker and model-dependent. With heat coupling the reduced model scores 470 and all 7
  terms score 483 (worse). Reduced + power scores 418 (−11%). Reduced + energy scores 518, because it extrapolates
  badly across runs with different physical constants. HGB never beats ridge here. Most of the gain is a linear
  thermal-lag correction.

**MI (nats; conditional = MI with the residual of the reduced model; permuted null floor ≤ 0.02)**

| term | time | freq | phase | power | energy | info | unc |
|---|---|---|---|---|---|---|---|
| heat→clock, conditional | 0.068 | 0.109 | 0.069 | **0.337** | **0.322** | 0.127 | 0.100 |
| control, conditional | 0.152 | 0.403 | 0.142 | 0.032 | 0.046 | 0.330 | 0.220 |
| fault label (classif) | 0.004 | 0.007 | 0.007 | 0.000 | 0.025 | 0.000 | 0.000 |

- MI ranks power and energy first exactly when the coupling exists, and close to the floor when it does not. That
  agrees with the ablation. MI cannot see that power and energy are redundant with each other: each scores about
  0.33, but together they give one 17% gain.
- Information and uncertainty have clear MI with the residual (0.10–0.33 nats, well above the floor) but zero
  ablation value for the mean. Their dependence is in the **size** of the error, not its sign. **A3** shows it with
  zero training: in the control, Spearman ρ(uncertainty, |residual|) = **+0.50** and ρ(information, |residual|) =
  **−0.53** (baseline 0). With heat coupling these fall to +0.14 and −0.16, because the filter's σ does not know
  about heat. **A2** learned error bars with HGB are not reliable. With heat coupling, all 7 terms score 0.965 against
  1.060 for the constant baseline (−9%). In the control every learned model is worse than the constant (best 1.30
  vs 1.23).
- Single-epoch MI with the fault label is tiny (≤ 0.025 nats). Faults are rare (2%), and detecting them needs
  combinations of terms, which per-term MI cannot measure.

**Task B: fault detection (heat→clock, 2% faults)**

| feature set | HGB AUC | logreg AUC | recall@1%FPR: spike / slip / stuck-E / f-glitch (HGB) |
|---|---|---|---|
| naive consistency | 0.650 | — | 0.26 / 0.03 / 0.03 / 0.00 |
| reduced (t,f,φ) | 0.833 | 0.539 | 0.53 / 0.76 / 0.01 / 0.52 |
| all 7 | **0.987** | 0.648 | 0.77 / 0.86 / 1.00 / 0.78 |
| −time / −freq / −phase | 0.874 / 0.842 / 0.859 | | |
| −energy / −power / −info−unc | 0.825 / 0.986 / 0.983 | | |

- The terms that are redundant for forecasting (time given φ and y) are **not** redundant for fault detection.
  Dropping time costs 0.11 AUC, although it costs 0 ns of forecast error. Redundancy buys consistency checks.
- Caveat (honest): most of the AUC gain from 0.833 to 0.987 comes from the energy counter catching **its own** stuck
  faults: ΔE = 0 is anomalous on its own, and power adds nothing (−power: 0.986). A true cross-sensor energy check
  (a subtle gain fault) was not tested. Logistic regression cannot use the consistency structure (AUC ≤ 0.65); the
  checks are nonlinear (|a − b|).

**Task C: 2-RX spacing self-calibration (RMSE in wavelengths; baseline tape measure 0.05 λ)**

| K \ phase noise | 0.05 rad | 0.2 rad | 0.5 rad | 1.0 rad |
|---|---|---|---|---|
| 3 | 0.110 (10% ambig.) | 0.370 (32%) | 0.478 (72%) | 0.701 (88%) |
| 5 | 0.007 | 0.023 (2%) | 0.250 (50%) | 0.541 (77%) |
| 8 | 0.005 | **0.019** (2%) | 0.089 (30%) | 0.441 (67%) |
| 16 | 0.004 | 0.012 | 0.037 (13%) | 0.103 (30%) |
| 32 | 0.002 | 0.009 | 0.019 | 0.046 (25%) |

- With 8 or more sources at ≤ 0.2 rad phase noise, self-calibration beats the tape measure by 2.6–25×. With 3 sources
  it is worse than the tape measure, because integer ambiguity dominates (a wrong peak in 10–88% of trials). ADS-B
  gives dozens of bearings per hour, receive-only, so K ≥ 16 is realistic. That claim is analysis only, not tested.

## 6. Does the non-reductionist model enable more engineering than a reduced one?

**Yes, but only in specific, measurable ways, and not for free (SIMULATION):**
1. **Forecasting/holdover.** +17% (ridge) only when a physical coupling exists (heat → frequency). The gain is 0% in
   the control, and HGB does not reliably capture it. Here the extra terms help only through physical coupling, not
   through extra bookkeeping.
2. **Fault detection.** AUC 0.833 → 0.987. Terms that are mathematically redundant (x vs ∫y vs φ) each carry about
   0.11–0.15 AUC of consistency-check value, while carrying 0 ns of forecast value. That is the clearest case for
   over-specification.
3. **Error bars.** The uncertainty term ranks error size with ρ = 0.50 and needs no training. It degrades to 0.14
   when an unmodelled driver (heat) dominates. Learned error bars did not generalise across runs.
4. **Method caveat.** Leave-one-out ablation and per-term MI each mislead alone. LOO hides redundant pairs (power,
   energy). MI hides redundancy and cannot see multi-term consistency checks. Report group ablations next to both.

Not done: hardware validation on the Pluto+ or ESP32; subtle cross-sensor faults; non-thermal couplings such as
supply voltage or vibration; multi-node TDOA.
