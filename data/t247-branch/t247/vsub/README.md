# t247 Part 4: virtual subprocessor + learned DVFS controller (SIMULATION ONLY)

Everything here is a **simulation**. No real core is glitched. No real voltage, clock or regulator is touched.
Reproduce with `python3.12 t247/vsub/run.py`. It is deterministic and takes about 36 s on 16 cores at BelowNormal priority.
Outputs: `t247/results/part4_vsub.json`, `t247/charts/04_vsub.png`, plus proof lines in `t247/proof.jsonl` (label `SIMULATION`).

## Model (`sim.py`)
One epoch is 1 ms. The knobs are f in {0.4 … 2.0} GHz (9 levels) and V in {0.60 … 1.10} V (11 levels).

| piece | equation / value |
|---|---|
| critical-path delay | d = K·V/(V − Vth)^1.3 · (1 + 0.0015·(Tj − 25)), with Vth = 0.30 V + aging and supply droop of |N(0, 10 mV)| |
| Razor-detected timing error / cycle | p_err = Φ((d − 1/f)/(0.04·d)). Each error is replayed at a cost of 10 cycles. If p_err > 0.2 the core livelocks |
| silent error (SDC) / cycle | p_sdc = Φ((d − 1.3/f)/(0.04·d)): the delay is past the Razor shadow-latch window |
| throughput | compute phase: f/(1 + 10·p_err). Memory phase: 1/(1/f + 0.8 ns)/(1 + 10·p_err) |
| power | active: Ceff(phase)·V²·f + leak. Idle: clock/power-gated, 0.1·leak. leak = 0.4·V·e^{3(V−1)}·e^{0.025(Tj−25)} W |
| thermal | RC model: Tj ← Tj + (dt/50 ms)·(Tamb + 15 K/W·P − Tj) |
| workload | Markov phases (compute / memory / idle). Each job has a deadline of 5 epochs, and expired work counts as a miss. A = mixed (training). B = bursty, higher demand (unseen) |
| guardband table | the lowest V that is safe at the worst corner (Tj 105 °C, aging +50 mV, droop 30 mV): 0.60…1.05 V across the f levels |

The controllers see only counters a real governor could read: last-epoch phase, backlog, Tj, utilisation and the Razor flag count. The oracle is the exception.

## Controllers
- **nominal_fixed** (naive baseline): 2.0 GHz at 1.10 V all the time.
- **static_best_guard**: one fixed f chosen by an offline sweep on training traces, with V from the guardband table. The sweep picked 1.0 GHz at 0.65 V.
- **ondemand_guard**: like Linux ondemand (jumps to max f when util > 0.8, steps down when util < 0.3), with V from the guardband table.
- **race_to_idle_guard**: max f with guardband V, then power-gates when idle.
- **qlearn**: tabular Q-learning over the full 99-action (f, V) grid with 144 states. Trained for 4 M epochs on S0 with 3 seeds. Evaluated two ways: frozen (greedy), and online (keeps learning with ε = 0.02).
- **model_based**: learns the error-curve knee online as a table V_safe[f][T-bin]. It starts from the guardband, probes one step lower with p = 0.1, commits after 3 clean probes, and steps back up on any flag at the committed V. It then picks the (f, V_safe) that minimises predicted power for an EWMA throughput forecast. It knows the form of the power model but not the delay or error model.
- **oracle_reference**: reads the true error model and the current phase. This is not available to a real governor. It is a safe heuristic reference, not a strict bound.

## Results (5 test seeds × 4000 epochs per cell; lower nJ/op is better; "ok" = miss ≤ 1% and SDC < 1e-12/cycle)

| scenario | nominal (baseline) | static best | ondemand | race-to-idle | Q frozen | Q online | model-based | oracle |
|---|---|---|---|---|---|---|---|---|
| S0 train-like | 2.235 | 0.565 | 1.837 | 1.911 | **0.486** | 0.500 (SDC!) | **0.501** | 0.481 |
| S1 unseen workload B | 2.062 | 0.504 (miss 7.3%) | 1.656 | 1.768 | 0.498 (miss 5.8%) | 0.570 (miss) | **0.677** | 0.540 |
| S2 hot 45 °C ambient | 3.084 | 0.657 | 2.347 | 2.468 | 0.641 (miss 24%) | 1.319 (SDC) | **0.589** | 0.568 |
| S3 aged +40 mV | 2.235 | 0.565 | 1.837 | 1.911 | 0.746 (miss 24%) | 0.522 (SDC) | **0.532** | 0.544 |
| S4 all shifts | 2.799 | 0.588 (miss 7.3%) | 2.075 | 2.256 | 0.864 (miss 44%) | 1.367 (SDC) | **0.959** | 0.788 |

All values are nJ per useful op. Model-based is feasible in every scenario, with 0 deadline misses and SDC ≤ 8e-19 per cycle. It saves 66–81% energy against nominal and 54–75% against ondemand.

**How many samples to beat the baselines** (S0). The test is strict: the greedy eval must stay below the baseline for the rest of training, with misses ≤ 1% and SDC < 1e-12.
- **Q-learning**: it beats nominal, ondemand, race-to-idle and static-best only after 2.8–3.7 M epochs, depending on seed. That is about 47–62 simulated minutes of 1 ms epochs.
- **Model-based**: it beats all four baselines within the first 250-epoch window. It starts from the guardband table, so it is never worse than ondemand-guard.

## Answer: can the controller learn useful schedules?
**Yes, in simulation.** The useful result comes from the model-based tuner, not from generic RL.

- **In-distribution, Q-learning works.** Q-learning finds schedules that match the oracle (0.486 vs 0.481 nJ/op). It does this by running about 4e-4 Razor errors per cycle just past the knee, which is "better-than-worst-case" operation.
- **Q-learning needs millions of epochs and fails under shift.** Frozen, it misses 6–44% of deadlines on an unseen workload, temperature or aging. Online, its ε-exploration picks random low-V/high-f points and produces silent corruption at up to 2e-2 per cycle. On a real core, naive RL exploration is unsafe.
- **The model-based tuner adapts quickly and stays safe.** It only ever probes one step below a known-good V, and it learns from Razor flags before SDC becomes possible. It adapts in hundreds of epochs, stays feasible under every shift, and saves 66–81% against nominal. Under shift it costs up to 25% more energy than the oracle (S1 +25%, S4 +22%) because of probing and forecast lag. It roughly matches the oracle on S2 and beats it on S3.
- **Static-best looks strong on its training workload but is brittle.** It misses 7.3% of deadlines once demand changes.

## Caveats (honest)
- **The constants are illustrative, not fitted to any real silicon.** This covers the delay law, the 4% jitter, the Razor window, the replay cost and the leakage constants. The absolute nJ/op values mean nothing. Only the relative ordering under this model is the result.
- **Razor is assumed to flag every error inside its window**, and SDC is assumed to be exactly the beyond-window tail. Real detection coverage is lower.
- **The guardband-based baselines are only as wasteful as the corner we chose.** A tighter corner would shrink the savings.
- **The oracle is a heuristic reference, not a true optimum.** It requires p_err < 1e-9, so error-exploiting Q can match or beat it.
- **The Q-learning state space is coarse** (144 states), with no function approximation. A safe-RL variant (for example, constrained exploration around V_safe) was not tried.

## Nightly plug-in
`t247/nightly/fam_vsub.py` exposes `KERNELS = {'t247_dvfs': k_dvfs}` and two specs, `T247-VSUB-01` and `T247-VSUB-02`. Each call takes about 0.02 s and runs model-based against the naive baseline on one scenario.
