# t247-nks report: TPU-as-DSP, time coprocessor, natural computation, virtual subprocessor, NKS tooling

Branch `t247-nks`, built 2026-10-10 on AidanSuper (Ryzen 7 9800X3D, Windows 11). $0, zero LLM tokens from code.
Every number below is in `t247/proof.jsonl` (454 lines; fields `ts, exp_id, params_hash, metric, baseline_metric,
wall_s, tokens:0`, plus `label`). Labels: **MEASURED** = measured on this PC; **SIMULATION** = synthetic model or
computation; **NOT MEASURED** = not done, reason logged. Rebuild everything with `python3.12 t247/run_all.py --fresh`
(about 7 min; Part 1 uses a TensorFlow-CPU venv at `C:\src\t247-venv`).

Charts (portrait, phone-readable): `charts/01_dsp.png`, `02_theory.png`, `03_natural.png`, `04_vsub.png`,
`05_nks.png`. Video (20 s, 720x1280): `charts/t247_20s.mp4`.

## 1. TPU-as-DSP (`dsp/`): MEASURED on CPU; Coral and RTX 5080 NOT MEASURED
**What it is.** Nine classic DSP operators, each written as a single fixed matrix:
- 256-pt DFT
- STFT (Hann 64/32)
- 8-level Haar DWT
- 6-scale Morlet CWT bank
- Hilbert
- discrete fractional Fourier transform (a=0.5, Candan)
- 16 chirp matched filters
- learned (PCA/KLT) codec encoder and decoder

Each matrix matches its fast float64 algorithm to 269-317 dB, so it is the operator. Each was converted to a full-int8
TFLite model in the Edge-TPU-friendly 1x1-conv form (`dsp/models/*_b16.tflite`).

**Accuracy (MEASURED, 512 held-out signals, output SNR vs float64, dB).**

| op | TFLite int8 (sign-sym calib) | TFLite default calib | naive per-tensor int8 (baseline) | int8 in / int32 out |
|---|---|---|---|---|
| dft256 | 26.4 | 26.4 | 26.4 | 43.5 |
| stft64x32 | 32.5 | 32.7 | 32.5 | 42.3 |
| haar_dwt | 33.7 | 33.9 | 33.5 | 42.5 |
| morlet6 | 34.4 | 34.4 | 33.5 | 38.6 |
| hilbert | 34.8 | 34.8 | 34.8 | 35.7 |
| frft_a0.5 | 35.8 | 35.9 | 35.3 | 39.3 |
| matched16 | **33.8** | **27.3** | 33.8 | 44.1 |
| codec_enc64 | 34.3 | 34.3 | 34.1 | 45.1 |
| codec_dec64 | 33.5 | 33.6 | 33.0 | 33.6 |

- **The int8 output is the bottleneck.** Requantizing the output caps SNR at 26-36 dB; reading out the int32
  accumulator would give 36-45 dB. The DFT is worst because spectra are peaky.
- **Calibration barely matters.** Calibrated per-channel TFLite beats naive per-tensor rounding by only 0-0.9 dB.
- **The default calibration clips.** Its asymmetric min/max range clipped unseen matched-filter outputs (27.3 dB).
  Calibrating on [X; -X] restores 33.8 dB at no cost; this is valid because linear operators are odd.
- **Detection is unaffected.** int8 matched-filter detection matches float64 exactly: 0.659 / 0.987 / 1.0 / 1.0 at
  -15 / -10 / -5 / 0 dB, 16-way.
- **The learned codec ties the best fixed one.** At 4x compression on a band-limited class:

| codec | SNR (dB) |
|---|---|
| PCA, float64 | 10.3 |
| PCA, int8 | 10.3 |
| naive DFT low-pass | 0.0 |
| decimation | -2.6 |
| best fixed DFT mask | 10.5 |
| nonlinear adaptive top-k Fourier | 18.3 |

  For stationary signals the KLT is the DFT. A linear codec is a single matrix, so "learned" buys nothing here.

**Throughput (MEASURED, CPU, signals/s, invoke only).**

| op | baseline | int8 TFLite | speed-up |
|---|---|---|---|
| DFT-256, B=1 | numpy FFT float64: 124k | 412k (1 thread) | 3.3x |
| DFT-256, best | numpy FFT float64: 914k (B=1024) | 6.0M (B=1024, 16 threads) | 6.6x |
| Morlet bank | FFT: 69k | 2.8M | 41x |
| matched filters | float32 matmul (already fast): 7.4M | 41M | 5.5x |

Multithreading hurts at B <= 64 (thread overhead, BelowNormal priority).

**Coral: NOT MEASURED.**
- No Edge TPU is enumerated on USB.
- `edgetpu_compiler` is Linux-only and WSL is not installed, so the models are not Edge-TPU-compiled.
- pycoral and tflite_runtime have no Windows wheels for Python 3.12.

**Crossover (SIMULATION, analytic bound).**
- Every signal must cross USB2 as int8 in plus int8 out. At the 480 Mbit/s signalling ceiling (60 MB/s), a 256-pt DFT
  is capped at <=78k signals/s whatever the Edge TPU compute.
- This CPU measured 6.0M signals/s in int8, and even numpy FFT at B=1 does 124k.
- **So no batch size lets a USB2 Coral beat this CPU on any of these operators.**
- Coral could win only on kernels with more than about 5,000 MAC per I/O byte (deep cascades). A DFT has 170.

**RTX 5080: NOT MEASURED.** The `gpuq` daemon was DOWN (`gpuq status`), and the rules forbid GPU work outside gpuq.

## 2. Time coprocessor (`theory/THEORY.md`): SIMULATION
The theory covers general uses, then our stack: Pluto+ 2-RX receive-only with self-calibrated spacing, an ESP32
timestamp node, and the t237 engine. The 7-term over-specified state is time, frequency, phase, power, energy,
information and uncertainty. I ablated it and ranked the terms by mutual information.

**60 s time-error forecast (ridge, RMSE):**

| model | with heat coupling | control (no heat link) |
|---|---|---|
| naive persistence | 539 ns | 443 ns |
| time + freq + phase | 431 ns | 301 ns |
| all 7 terms | **358 ns** (-17%) | 301 ns |

The 17% gain exists only when heat moves the clock.

- **Ablation hides redundancy.** Dropping power alone costs 0.2% and energy alone 2.6%, but dropping both costs
  20.6%. Conditional MI: power 0.34 and energy 0.32 nats with heat, about 0.03-0.05 in the control.
- **Fault detection:** AUC 0.987 with all 7 terms, 0.833 with 3 terms, 0.650 for a naive consistency check.
- **2-RX spacing self-calibration:** 0.019 wavelength RMSE from 8 sources, against a 0.05 wavelength tape-measure
  baseline. With 3 sources it loses to the tape measure because of integer ambiguity.

**Answer: yes, but in specific places.** The non-reductionist model enables more engineering in:
- consistency-check fault detection
- forecasting, when a physical coupling exists
- error bars that need no training (rho = 0.50)

It is not a free gain everywhere.

## 3. Natural computation (`natural/`): SIMULATION
- **Oscillator associative memory** (Kuramoto + 2nd-harmonic locking): it never beats a Hopfield net on the same
  weights in any of 18 cells (load 0.14: 0.735 vs 0.827 overlap). It is also about 20x slower in numpy.
- **Spontaneous association learning** (STDP-like Hebbian): it reaches AUC 0.95 after 20.6 s of data. The 1 s-bin
  correlation baseline never gets there within 200 s. A correlation matrix with matched 20 ms bins gets there in
  17.0 s, so the win comes from the timescale, not from the oscillators.
- **Clock phase tracking at -10 dB (RMSE):** particle filter 0.385 rad, Kalman 0.690, PLL 0.717, best naive 0.967. The
  PLL is within about 5% of the Kalman filter at about 15x less compute.

## 4. Virtual subprocessor (`vsub/`): SIMULATION ONLY, no real glitching
The simulated core has f/V knobs, power and leakage, a thermal RC model, a timing-error/glitch model and Razor-style
replay. Energy per useful op (nJ):

| controller | train-like workload | unseen: bursty + 45 C + aged |
|---|---|---|
| nominal (baseline) | 2.235 | 2.799 |
| ondemand | 1.837 | 2.075 |
| static best | 0.565 | misses 7.3% of deadlines |
| Q-learning, frozen | 0.486 | misses 44% of deadlines |
| **model-based** | **0.501** | **0.959, 0 misses** |
| oracle | 0.481 | n/a |

- **The controller can learn useful schedules.** Only the model-based one stays safe under shift, and it beats every
  baseline within 250 epochs.
- **Q-learning is slow and unsafe online.** It needs 2.8-3.7 M epochs, and its online exploration causes silent
  corruption.
- **Caveat:** the model constants are illustrative, so only the ordering is meaningful.

## 5. NKS tooling (`nks/`): SIMULATION (explorer throughput MEASURED)
- **Auto-classifier** (compression, damage spreading, periodicity): 100% on 45 textbook-labelled ECA, against 44%
  for an always-class-2 baseline. That 100% is in-sample; leave-one-out also gives 100%. The 88 distinct ECA split
  8 / 65 / 12 / 3 across classes 1-4.
- **Rule inference from random probes:** majority vote recovers 100% of the 88 rules at up to 30% noise. The naive
  first-seen table recovers 6.1% at 30% noise.
- **Rule inference by watching the CA run:** only 30.7% of rules are identifiable, because some neighbourhoods
  never occur after the transient.
- **MDL radius selection:** 95-100% correct, against 0-20% for max-likelihood.
- **Learnability:** an r=1 lookup table recovers the exact rule from 64 samples (coupon collector 21.7, PAC bound
  854). A matched-size MLP (11 params) plateaus at 64% exact, and logistic regression at 43%.
- **Explorer throughput (MEASURED):** 1.96e8 cell-updates/s, 18x a pure-Python loop.

## 6. Nightly families (`nightly/`)
There are nine cheap kernels (<=0.2 s per call, numpy only), with specs T247-DSP-01, THY-01/02, NAT-01/02,
VSUB-01/02 and NKS-01/02. They follow the t237 contract `fn(p, seed) -> dict(metric, baseline, hb, feats)`.

To plug them in on the t237-engine branch (not edited from this branch):
1. Add `KERNELS.update(families.KERNELS)` in `engine/sims.py`.
2. Run `python t247/nightly/families.py --write-specs t237-engine/specs`.

`--selftest` runs each kernel once. The `families.py` docstring has the details.

## Not done, and why
- **Coral throughput:** no device attached, no Linux/WSL for `edgetpu_compiler`, and no pycoral for Python 3.12.
- **RTX 5080 benchmarks:** the gpuq daemon was DOWN.
- **Edge-TPU compile check of the int8 models:** the compiler is unavailable. The TF 2.21 op versions may also need an
  older converter.
- **Pluto+/ESP32 hardware validation:** analysis and simulation only, and no transmission, by rule.
- **CPU timing caveat:** timings were taken at BelowNormal priority while other rig jobs ran, so treat them as
  conservative.

## 7. RTX 5080 lane (appended 2026-10-11): MEASURED via gpuq
This replaces the section 1 "RTX 5080: NOT MEASURED" status. The old proof row stays; a new `p1.gpu.tput` row
supersedes it.

- **Claims came first.** Claims G1-G6 were pre-registered in `dsp/GPU_CLAIMS.md` and pushed (commit 7d8e355)
  before any GPU run.
- **How it ran.** Script `dsp/gpu_run.py`; chart `dsp/gpu_chart.py` -> `charts/07_dsp_gpu.png`. gpuq job
  `20261011-004919-0e8bb8`: priority 0, preemptible and checkpointable, `--vram 3G`, `--project t247`, not exclusive.
  Peak reserved VRAM was 36 MiB.
- **Software.** torch 2.10.0.dev (cu128), sm_120.
- **Operators and precisions.** The same 8 throughput operators and batches 1-1024 as section 1. fp32 with TF32 off;
  fp16 (tensor cores); int8 using the section 1 naive per-tensor scheme with an int32 accumulator out
  (`torch._int_mm`, padded to 32 rows when B < 32). cuFFT is a GPU fast-algorithm reference for the DFT.
- **Timing.** Warmup, then 21 repeats of at least 20 ms each, median, and a 95% bootstrap CI.
- **Baselines.** The section 1 CPU proof rows: the strict baseline is the best of the 4 CPU columns at the same B.
  The naive baseline is numpy FFT float64.
- **Proof rows.** 333 rows `p1.gpu.*` in `proof.jsonl`. Each carries `extra.prev_sha256`, the sha256 of the line
  before it, so these rows are hash-chained (the earlier rows have no chain field).

**Throughput, B=1024 and B=1 (signals/s, best GPU precision; CI in proof rows):**

| op | CPU best, B=1024 | GPU on-device, B=1024 | x | GPU host in/out, B=1024 | x | CPU best, B=1 | GPU on-device, B=1 | x |
|---|---|---|---|---|---|---|---|---|
| dft256 | 6.02M | 99.3M (int8) [98.1, 99.7] | 16.5 | 6.11M (fp16) | 1.02 | 412k | 96k | 0.23 |
| stft64x32 | 7.64M | 99.9M (fp16) | 13.1 | 4.97M | 0.65 | 300k | 99k | 0.33 |
| haar_dwt | 15.7M | 99.3M (int8) | 6.3 | 7.29M | 0.46 | 345k | 98k | 0.28 |
| morlet6 | 2.84M | 51.3M (fp16) | 18.1 | 2.39M | 0.84 | 144k | 84k | 0.58 |
| hilbert | 12.9M | 99.5M (int8) | 7.7 | 7.35M | 0.57 | 450k | 98k | 0.22 |
| frft_a0.5 | 7.83M | 99.2M (int8) | 12.7 | 6.12M | 0.78 | 325k | 97k | 0.30 |
| matched16 | 41.1M | 91.7M (fp16) | 2.2 | 9.46M (int8) | 0.23 | 624k | 100k | 0.16 |
| codec_enc64 | 25.3M | 99.6M (int8) | 3.9 | 8.88M (int8) | 0.35 | 680k | 99k | 0.15 |

cuFFT on DFT-256, on-device: 27.6M at B=1024 and 27k at B=1. The fp32 matrix beats cuFFT at every batch size
(68.7M at B=1024).

**Accuracy (SNR vs float64, dB, 512 held-out signals):**
- fp32: 135-145 dB.
- fp16: 68.9-71.9 dB.
- int8 with int32 accumulator: 35.7-45.1 dB, identical to the section 1 CPU naive `acc32` column on all 8 ops.

**Pre-registered verdicts:**
- **G1 WIN.** 99.3M with CI lower bound 98.1M, against a threshold of 30.1M (5x the CPU).
- **G2 CONFIRMED.** The GPU loses at B=1: 96k vs 412k.
- **G3 CONFIRMED.** From host memory the GPU reaches 6.11M against 6.02M, so it is transfer-bound and ties the CPU.
- **G4 CONFIRMED.** On-device, the GPU wins on 8/8 ops at B=1024.
- **G5 INCONCLUSIVE.** The host in/out crossover is B=1024 (fp16, +2%). That lies outside both the predicted
  {16, 64, 256, none} and the falsifier (B <= 4).
- **G6 CONFIRMED.**

**What it means.**
- **On-device, the GPU is launch-bound at every batch size.** A call takes about 10 us (fp16/int8) or 15 us (fp32)
  whatever the batch size, so 99M signals/s at B=1024 is a floor on GPU capability, not a ceiling. Larger batches,
  CUDA graphs or fused pipelines would go higher.
- **Host in/out, the CPU is the right place for one-shot DSP.** Pageable PCIe copies cap the GPU at about the CPU's
  int8 rate (0.2-1.0x).
- **Where the GPU pays.** Only when the signals are already on the GPU and stay there (a GPU-side pipeline), or at
  B >= 64 on-device.
- **Coral (section 1) still cannot beat this CPU either.**

**Caveats.**
- The CPU baseline numbers are from 2026-10-10, not re-run here.
- `--log` re-measured the numpy CPU baselines in the same session as a sanity check (stored in `cpu_check`; not
  used for the verdicts). Results were within 0.5-1.8x for 7/8 ops. `codec_enc64` float64 matmul came out 20-100x
  slower under python3.12/numpy 2.2.6 than in the TF venv. Its matrix has negative strides, which probably sends it
  down a non-BLAS path. The strict baseline for it is TFLite int8 anyway.
- Crash fixes, logged as allowed by the claims file: job `20261011-002835` failed because the daemon could not
  resolve the `python3.12` alias, so the job was resubmitted with the full exe path. Job `20261011-004510` crashed
  on a negative-stride codec matrix and was fixed with `np.ascontiguousarray`. Its SNR rows for the first 7 ops were
  kept by the checkpoint and resumed; the code is deterministic.

**Rebuild:**
- `gpuq submit --vram 3G --priority 0 --checkpointable --agent claude-code --project t247 --tag t247/dsp-gpu --cwd C:\src\pluto-t247 --wait -- <python3.12 full path> t247/dsp/gpu_run.py`
- then `python3.12 t247/dsp/gpu_run.py --log`
- then `python3.12 t247/dsp/gpu_chart.py`
