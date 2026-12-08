# t253 CORAL-NKS — every Coral/TPU experiment Aidan asked for, read through A New Kind of Science

> Built 2026-10-10 ~13:55 ET. **Source honesty:** the transcript was not readable by this executor (no ReadTranscript). The t224/t229/t238/t239/t243/t245 instructions are listed from the parent's dispatch summary (paraphrase, not verbatim). The t247 items follow the Agent Bus REQUEST `gb-t247-nks-1` (seq 32, 2026-10-10 12:13 ET), which is Grok Bot's relay of Aidan's words. Results come only from logs on this box: t224, t237 (overnight Coral lane: Edge TPU 1,612 model-steps/s vs Mac CPU ~10.6k), t232 (rule explosion), t227 (ladder). Everything is SIMULATION unless marked.

**NKS lens, briefly.** (1) Enumerate simple programs and look at what they do (mining the computational universe). (2) Wolfram classes: 1 fixed, 2 periodic, 3 random-looking, 4 localized structures and long transients. (3) Computational irreducibility: there is no shortcut, you must run it. (4) Principle of computational equivalence (PCE): almost every non-trivial system is equally universal. **On an int8 systolic array, mining** means: encode many candidate rules as int8 lookup/weight tensors, step them all at once as one batched matmul + saturating nonlinearity, and keep the ones whose compression ratio and transient length say class 4. For linear DSP transforms the lens says *reducible*: those are speed questions, not discovery questions.

**Results so far:** 8 of 32 have results, 4 partial, 20 not run.

| # | src | experiment | status |
|---|---|---|---|
| 1 | t224 | Coral int8 throughput vs CPU (setup + speed) | HAS RESULTS |
| 2 | t224 | Coral power / energy per inference | NOT RUN |
| 3 | t224 | Coral oscillator lattice (Kuramoto / DHO reservoir) | HAS RESULTS |
| 4 | t224 | multi-Coral pipelining for dense coupling | NOT RUN (one Coral on hand; NOTES.md only) |
| 5 | t224 | VCV Rack bridge (hear the network) | NOT RUN (design note in t224 NOTES.md) |
| 6 | t229 | time card: timestamp jitter and holdover | NOT RUN; TW-036 LO-drift sim in t237 is the closest result (193 W / 1 L) |
| 7 | t229 | explosive synchronization (secret protocol) | HAS RESULTS (sim) |
| 8 | t229 | rule-table explosion → convergence to a minimal set | HAS RESULTS |
| 9 | t229 | synthesize the minimal rule in real electronics | NOT RUN (t227 has ngspice crossbar constants |
| 10 | t238 | resonant computing on all processors | HAS RESULTS |
| 11 | t239 | Coral role verdict | PARTIAL |
| 12 | t239 | time chip vs frequency chip | NOT RUN |
| 13 | t239 | continuous computer | HAS RESULTS |
| 14 | t239 | ruliad on exotic math | NOT RUN |
| 15 | t239 | CTC equations (Deutsch fixed point) | HAS RESULTS (sim) |
| 16 | t239 | universal (Levin) search | PARTIAL |
| 17 | t239 | chip arrays: parallel vs sequence vs Pi / RISC-V / AXON | NOT RUN |
| 18 | t239 | firmware synthesis by freqing (virtual) | NOT RUN |
| 19 | t243 | zero-latency bitstream | PARTIAL |
| 20 | t245 | write a program into system memory like a car tuner | NOT RUN |
| 21 | t247 | TPU-as-DSP: DFT / STFT as int8 matrices | NOT RUN (bus seq 32; rig started ~12 |
| 22 | t247 | wavelet banks, Hilbert, chirp / fractional Fourier | NOT RUN |
| 23 | t247 | matched filters + learned time-frequency codec | NOT RUN |
| 24 | t247 | Coral batch-size crossover | NOT RUN; t237 suggests USB2 latency dominates at small batch |
| 25 | t247 | time coprocessor THEORY + over-specified state ablation | NOT RUN |
| 26 | t247 | oscillator swarms + spontaneous association learning | NOT RUN |
| 27 | t247 | Bayesian integration (Kalman / particle) vs oscillator phase codes | NOT RUN |
| 28 | t247 | logic banks sensing / projecting | NOT RUN |
| 29 | t247 | virtual subprocessor: controller freqing a core | NOT RUN |
| 30 | t247 | NKS explorer: enumerate + classify CA / rewrite systems | PARTIAL |
| 31 | t247 | rule inference from data | HAS RESULTS |
| 32 | t247 | learnability bounds vs matched-size neural nets | NOT RUN |

### 1. Coral int8 throughput vs CPU (setup + speed) (t224)
- **Rule / program enumerated:** fixed int8 matmul graph (one model step)
- **Space searched:** batch 1..1024 × model size N 16..512
- **Expected Wolfram class:** n/a (fixed linear map: class 1/2 behaviour)
- **Irreducible or reducible:** reducible: closed-form cost model (USB transfer + compute)
- **PCE implication:** none; a speed question, not a computation-class question
- **Mining on an int8 systolic array:** sweep shapes to find where the 8 MiB SRAM + USB latency curve crosses CPU
- **Runnable spec:** inputs: random int8 tensors; metric model-steps/s and outputs bit-equal to tflite int8; baseline Mac CPU numpy f32; processor Coral USB2 std clock vs CPU; est. 20 min
- **Status:** HAS RESULTS: t237 Mac lane 1,612 vs 10,569 model-steps/s (TPU loses 6.6×); bit-exact on NARMA 0.6042

### 2. Coral power / energy per inference (t224)
- **Rule / program enumerated:** same graph
- **Space searched:** duty cycle × batch
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** energy/op ranking per shape
- **Runnable spec:** inputs as above; metric J per model-step (USB power meter or INA228 on the 5 V line); baseline CPU package power; est. 30 min + a meter
- **Status:** NOT RUN: power_w_est is null in every proof row

### 3. Coral oscillator lattice (Kuramoto / DHO reservoir) (t224)
- **Rule / program enumerated:** x_{t+1} = q(W x_t + u_t), int8 W, saturating nonlinearity
- **Space searched:** N 64..5k, coupling K, sparsity, quantisation scale
- **Expected Wolfram class:** class 1-2 at low K, class 3-4 near the sync transition
- **Irreducible or reducible:** irreducible near criticality (must step it); reducible far from it (order parameter ODE)
- **PCE implication:** a quantised oscillator lattice is a candidate universal substrate; PCE predicts no class beyond what the CPU lattice shows
- **Mining on an int8 systolic array:** enumerate (K, scale) grid; keep cells with long transients (class 4 signature)
- **Runnable spec:** inputs NARMA-10 / Mackey-Glass; metric NRMSE + memory capacity; naive baseline random ESN + persistence; Coral vs CPU; est. 1 h
- **Status:** HAS RESULTS: t237 resonant lanes (5,576 box + 108,804 Mac runs); oscillator reservoirs LOSE memory capacity to random ESN (F-032)

### 4. multi-Coral pipelining for dense coupling (t224)
- **Rule / program enumerated:** segmented model (edgetpu_compiler --num_segments=K)
- **Space searched:** K 1..4 TPUs, N up to ~5k
- **Expected Wolfram class:** as #3
- **Irreducible or reducible:** as #3
- **PCE implication:** more SRAM, same computation class
- **Mining on an int8 systolic array:** throughput per added TPU
- **Runnable spec:** metric steps/s vs K; baseline one TPU + CPU; est. 30 min once 2+ TPUs exist
- **Status:** NOT RUN (one Coral on hand; NOTES.md only)

### 5. VCV Rack bridge (hear the network) (t224)
- **Rule / program enumerated:** map order parameter r(t) / cluster phases → OSC/MIDI ≤1 kHz
- **Space searched:** mapping functions
- **Expected Wolfram class:** n/a (sonification)
- **Irreducible or reducible:** n/a
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** inputs t237 lattice traces; metric listener A/B picks (ranked choice); baseline raw sine mapping; CPU; est. 1 h
- **Status:** NOT RUN (design note in t224 NOTES.md)

### 6. time card: timestamp jitter and holdover (t229)
- **Rule / program enumerated:** PPS / timestamp counter model
- **Space searched:** oscillator ppm, temperature, discipline loop gain
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible (Allan-variance model)
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** inputs host clock vs NTP/GPS-less reference; metric Allan deviation, holdover error; naive baseline free-running clock; CPU; est. overnight log
- **Status:** NOT RUN; TW-036 LO-drift sim in t237 is the closest result (193 W / 1 L)

### 7. explosive synchronization (secret protocol) (t229)
- **Rule / program enumerated:** Kuramoto with frequency-degree correlation
- **Space searched:** graph family × N × K schedule
- **Expected Wolfram class:** class 2 before and after; discontinuous (first-order) transition
- **Irreducible or reducible:** reducible in mean-field; irreducible at finite N near threshold
- **PCE implication:** sync onset is computation-universal only with structured coupling
- **Mining on an int8 systolic array:** enumerate graph/K schedules; hysteresis-width leaderboard
- **Runnable spec:** inputs scale-free graphs N 100..10k; metric order-parameter jump + hysteresis; baseline uncorrelated frequencies; CPU (vectorised) or Coral int8; est. 1 h
- **Status:** HAS RESULTS (sim): t183/t191 netsci-1-explosive-sync + t178 explosive-sync.mp4

### 8. rule-table explosion → convergence to a minimal set (t229)
- **Rule / program enumerated:** CA / multiway / hypergraph rule tables
- **Space searched:** radius-2 tables 2^32; rewrite systems k ≤ 3
- **Expected Wolfram class:** targets span classes 2 (184), 3 (30, 90, 150) and 4 (110)
- **Irreducible or reducible:** target rule irreducible, but inference of the table is reducible (one-step agreement)
- **PCE implication:** search finds the minimal equivalent rule (r=1 code) for every target: equivalent behaviour from minimal programs
- **Mining on an int8 systolic array:** GA over table bits as int8 masks; evaluate many tables per batch as one matmul
- **Runnable spec:** DONE spec: hidden ECA space-time 4×48×40; metric one-step agreement → free-run exact; baselines random + hypernet; CPU; ~5 h
- **Status:** HAS RESULTS: t232 GA 100% on 8 ECAs, hypernet 0%, random 0% (1,700 runs)

### 9. synthesize the minimal rule in real electronics (t229)
- **Rule / program enumerated:** logic network for an r=1 ECA (8-entry LUT)
- **Space searched:** gate count, delay, analog vs digital
- **Expected Wolfram class:** same class as the rule
- **Irreducible or reducible:** as the rule
- **PCE implication:** PCE: rule 110 hardware is universal in principle
- **Mining on an int8 systolic array:** n/a (hardware)
- **Runnable spec:** inputs t232 minimal table; metric ngspice settling time + energy, then breadboard match; baseline MCU lookup; est. 2 h sim
- **Status:** NOT RUN (t227 has ngspice crossbar constants: 175 ns, 3.9 pJ/MAC)

### 10. resonant computing on all processors (t238)
- **Rule / program enumerated:** resonant reservoir (DHO bank) step
- **Space searched:** processor × precision × N
- **Expected Wolfram class:** class 2-3
- **Irreducible or reducible:** as #3
- **PCE implication:** the same computation on 5 processors: equivalence holds (TPU int8 = CPU int8 bit-exact)
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** DONE spec; metric model-steps/s + NRMSE; est. overnight
- **Status:** HAS RESULTS: t237 per-processor table (box 6.6k, Mac 10.6k, Coral 1.6k model-steps/s)

### 11. Coral role verdict (t239)
- **Rule / program enumerated:** n/a (decision)
- **Space searched:** workloads × processors
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** n/a
- **PCE implication:** n/a
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** inputs #1-#4 results; metric steps/s and J per step per workload; baseline CPU; est. 30 min analysis
- **Status:** PARTIAL: branch t239-coral-verdict has no t239 commit; box-only results (rescued)

### 12. time chip vs frequency chip (t239)
- **Rule / program enumerated:** encode the same signal in time (spike timing) vs frequency (tone bank)
- **Space searched:** encoding × noise × bandwidth
- **Expected Wolfram class:** n/a (codes)
- **Irreducible or reducible:** reducible (information-theoretic capacity)
- **PCE implication:** none
- **Mining on an int8 systolic array:** int8 filterbank vs time-to-digital model
- **Runnable spec:** metric bits/s per mW (empirical MI); baseline amplitude coding; CPU sim; est. 1 h
- **Status:** NOT RUN

### 13. continuous computer (t239)
- **Rule / program enumerated:** ODE flow solving a problem (e.g. analog SAT/relaxation)
- **Space searched:** dynamics family × step size
- **Expected Wolfram class:** class 1-2 (dissipative) or 3 (chaotic solvers)
- **Irreducible or reducible:** irreducible for chaotic solvers
- **PCE implication:** digital emulation pays for the continuum (t227: no speedup)
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** DONE in part via t227 L2 analog relaxation (missed 1 SAT, 0.950); baseline random assignment 0.150
- **Status:** HAS RESULTS: t227

### 14. ruliad on exotic math (t239)
- **Rule / program enumerated:** multiway rewriting over non-standard algebras (quaternions, tropical, p-adic)
- **Space searched:** rule sets × algebra
- **Expected Wolfram class:** all four classes expected
- **Irreducible or reducible:** mostly irreducible
- **PCE implication:** PCE claims the same classes appear in every algebra
- **Mining on an int8 systolic array:** enumerate small rule sets; classify by compression ratio
- **Runnable spec:** metric compression, branchial growth rate; baseline standard integer rewriting; CPU; est. 2 h
- **Status:** NOT RUN

### 15. CTC equations (Deutsch fixed point) (t239)
- **Rule / program enumerated:** fixed-point consistency map
- **Space searched:** circuit size × noise
- **Expected Wolfram class:** n/a (fixed-point solver)
- **Irreducible or reducible:** reducible by iteration to a fixed point
- **PCE implication:** Aaronson-Watrous: CTC computers = PSPACE; simulating them costs the full search
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** DONE: t227 L4 + awesome-pluto docs/CTC-COSMOS.md; no CTC exists
- **Status:** HAS RESULTS (sim): t227 L4 matches L1

### 16. universal (Levin) search (t239)
- **Rule / program enumerated:** enumerate programs by length + log time
- **Space searched:** program length ≤ L on a tiny ISA
- **Expected Wolfram class:** the programs themselves span all classes
- **Irreducible or reducible:** irreducible: must run each candidate
- **PCE implication:** PCE: most short programs are simple; universal ones are rare but present
- **Mining on an int8 systolic array:** batch-evaluate thousands of tiny programs as int8 lookup sweeps
- **Runnable spec:** inputs target sequences; metric time-to-first-solution; baseline random search; CPU; est. 1 h
- **Status:** PARTIAL: t239/levin/levin_results.json exists (box-only, rescued); no report

### 17. chip arrays: parallel vs sequence vs Pi / RISC-V / AXON (t239)
- **Rule / program enumerated:** same kernel split across devices
- **Space searched:** topology × device mix
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible (Amdahl + link model)
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** metric throughput and J per op; baseline single CPU; est. 1 h sim (no hardware arrays on hand)
- **Status:** NOT RUN

### 18. firmware synthesis by freqing (virtual) (t239)
- **Rule / program enumerated:** controller code that writes its own lookup tables under clock changes
- **Space searched:** table edits × clock schedule
- **Expected Wolfram class:** class 2-4
- **Irreducible or reducible:** irreducible when self-modifying
- **PCE implication:** self-modifying firmware can be universal
- **Mining on an int8 systolic array:** enumerate small table edits; keep the ones that improve the objective
- **Runnable spec:** SIMULATION ONLY (no real glitching): metric task error under DVFS model; baseline fixed table; est. 1 h
- **Status:** NOT RUN

### 19. zero-latency bitstream (t243)
- **Rule / program enumerated:** streaming pipeline with look-ahead/prediction to hide latency
- **Space searched:** predictor × buffer depth
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** metric end-to-end latency and error; baseline no prediction; t237 TW-024 host round-trip; est. 30 min
- **Status:** PARTIAL: t237 TW-024 (256 W / 0 L) and TW-027 negative-delay echo model

### 20. write a program into system memory like a car tuner (t245)
- **Rule / program enumerated:** patch calibration tables in a simulated ECU/controller memory map
- **Space searched:** table cells × patch rules
- **Expected Wolfram class:** class 2
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** SIMULATION ONLY on an emulator (never a real device): metric objective gain vs stock map; baseline stock map; est. 1 h
- **Status:** NOT RUN

### 21. TPU-as-DSP: DFT / STFT as int8 matrices (t247)
- **Rule / program enumerated:** fixed linear transform
- **Space searched:** N 64..1024 × quantisation
- **Expected Wolfram class:** n/a (linear)
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** a DFT is one matmul: ideal systolic-array workload
- **Runnable spec:** metric SNR vs float64 + throughput on CPU/RTX 5080 (gpuq)/Coral; baseline numpy FFT; est. 1 h
- **Status:** NOT RUN (bus seq 32; rig started ~12:46 ET)

### 22. wavelet banks, Hilbert, chirp / fractional Fourier (t247)
- **Rule / program enumerated:** fixed linear transforms
- **Space searched:** basis × size
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** matmul banks
- **Runnable spec:** as above; baseline pywt / scipy
- **Status:** NOT RUN

### 23. matched filters + learned time-frequency codec (t247)
- **Rule / program enumerated:** learned int8 codebook
- **Space searched:** codebook size × SNR
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** train on CPU, run int8 on Coral
- **Runnable spec:** metric detection ROC / reconstruction SNR; baseline STFT thresholding
- **Status:** NOT RUN

### 24. Coral batch-size crossover (t247)
- **Rule / program enumerated:** same graphs
- **Space searched:** batch 1..4096
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible
- **PCE implication:** none
- **Mining on an int8 systolic array:** find the batch where Coral beats CPU (if any)
- **Runnable spec:** metric steps/s; baseline CPU; est. 20 min
- **Status:** NOT RUN; t237 suggests USB2 latency dominates at small batch

### 25. time coprocessor THEORY + over-specified state ablation (t247)
- **Rule / program enumerated:** state = (time, frequency, phase, power, energy, information, uncertainty)
- **Space searched:** ablation subsets 2^7
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible test: does a term add predictive weight?
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** metric conditional MI and prediction error per subset; baseline time-only state; CPU; est. 1 h
- **Status:** NOT RUN

### 26. oscillator swarms + spontaneous association learning (t247)
- **Rule / program enumerated:** coupled phase oscillators with Hebbian coupling
- **Space searched:** N × learning rate × noise
- **Expected Wolfram class:** class 2-4
- **Irreducible or reducible:** irreducible near transitions
- **PCE implication:** oscillator learning is one more universal substrate (PCE)
- **Mining on an int8 systolic array:** enumerate coupling rules; keep those that store associations
- **Runnable spec:** metric recall accuracy; baseline Hopfield + random; est. 1 h
- **Status:** NOT RUN

### 27. Bayesian integration (Kalman / particle) vs oscillator phase codes (t247)
- **Rule / program enumerated:** filtering programs
- **Space searched:** model × noise
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible (Kalman is optimal for linear-Gaussian)
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** metric RMSE + NLL; baseline Kalman; est. 30 min
- **Status:** NOT RUN

### 28. logic banks sensing / projecting (t247)
- **Rule / program enumerated:** banks of small boolean rules reading and writing a shared field
- **Space searched:** bank size × rule set
- **Expected Wolfram class:** class 2-4
- **Irreducible or reducible:** mixed
- **PCE implication:** PCE: banks of class-4 rules are universal
- **Mining on an int8 systolic array:** enumerate as in #8
- **Runnable spec:** metric task error; baseline single rule
- **Status:** NOT RUN

### 29. virtual subprocessor: controller freqing a core (t247)
- **Rule / program enumerated:** DVFS / glitch error model + outer controller
- **Space searched:** schedules × error model
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** reducible (MDP)
- **PCE implication:** none
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** SIMULATION ONLY: metric throughput at fixed error; baseline fixed clock; est. 1 h
- **Status:** NOT RUN

### 30. NKS explorer: enumerate + classify CA / rewrite systems (t247)
- **Rule / program enumerated:** ECA, totalistic, radius-2, rewrite systems
- **Space searched:** 2^8 .. 2^32 rules
- **Expected Wolfram class:** measure the class (compression, Lyapunov, transient length)
- **Irreducible or reducible:** measured per rule
- **PCE implication:** tests PCE's claim that class-4 rules are common enough to find by enumeration
- **Mining on an int8 systolic array:** each rule = one int8 lookup; batch thousands of rules per matmul step
- **Runnable spec:** metric class label agreement with Wolfram's ECA table; baseline random labels; CPU / Coral; est. 1 h
- **Status:** PARTIAL: t232 classifies by free-run; no explorer yet

### 31. rule inference from data (t247)
- **Rule / program enumerated:** infer a rule table from space-time
- **Space searched:** table space as #8
- **Expected Wolfram class:** as the target
- **Irreducible or reducible:** inference reducible
- **PCE implication:** n/a
- **Mining on an int8 systolic array:** as #8
- **Runnable spec:** DONE as t232 A1
- **Status:** HAS RESULTS: t232

### 32. learnability bounds vs matched-size neural nets (t247)
- **Rule / program enumerated:** PAC / MDL sample complexity for rule tables
- **Space searched:** table size × samples
- **Expected Wolfram class:** n/a
- **Irreducible or reducible:** bounds are closed-form
- **PCE implication:** PCE says nothing about sample complexity; this is where NKS and ML meet
- **Mining on an int8 systolic array:** n/a
- **Runnable spec:** metric samples to ε-error, rule learner vs MLP of equal parameter count; est. 1 h
- **Status:** NOT RUN

## Run order (by the REQUEST-SPEC rules: cheapest information per second first; Coral only where it beats CPU)
1. #24 batch crossover (decides whether Coral is used at all). 2. #30 NKS explorer + #32 learnability bounds (reuse t232 code). 3. #21-#23 TPU-as-DSP on CPU / GPU via gpuq first. 4. #25 over-specified state ablation. 5. #2 power, once a meter is on the 5 V line. Hardware writes (#9, #18, #20) stay simulation-only, and device risk only on ROG Flow / Jetson.