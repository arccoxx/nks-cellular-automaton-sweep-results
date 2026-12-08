# t247 Part 1 GPU lane: pre-registered claims (written 2026-10-11, BEFORE any GPU run)

This file was committed before `t247/dsp/gpu_run.py` ran on the GPU. The run may not edit it. Results are appended to
`t247/REPORT.md` section 7 and judged against the thresholds below exactly as written.

**What is measured.** RTX 5080 (through `gpuq`, priority 0, preemptible, checkpointable). The 8 operators that
section 1 benchmarks for throughput (`dft256, stft64x32, haar_dwt, morlet6, hilbert, frft_a0.5, matched16,
codec_enc64`), each run as one fixed matrix, `y = x @ W`. Batch sizes 1, 4, 16, 64, 256, 1024 (the same as section 1).
Three precisions:
- **fp32**: torch matmul with TF32 off (`float32_matmul_precision='highest'`).
- **fp16**: fp16 in, fp16 weights, fp16 out (tensor cores, fp32 accumulate).
- **int8**: the section 1 naive per-tensor symmetric int8 scheme. int8 in, int8 weights, int32 accumulator out
  (`torch._int_mm`). Rows are padded to 32 when B < 32, because the kernel needs more than 16 rows. The padding is
  counted as cost: throughput is real signals over time.

There is also one GPU fast-algorithm reference: cuFFT (`torch.fft.fft`, fp32) for `dft256`.

**Two timing regimes.**
- **device**: input already on the GPU. CUDA-event time of the operator alone.
- **e2e**: host numpy array in, host numpy array out. Includes H2D, the kernel, D2H and synchronization (pageable
  memory, the input converted to the lane dtype on the host first).

**Statistics.** Warmup of at least 20 calls and 0.2 s per cell. Then 21 repeats, each timing enough back-to-back calls
to last at least 20 ms. Report the median signals/s and a 95% bootstrap CI of the median (2000 resamples, seed 0).

**Baseline.** The existing section 1 CPU numbers in `t247/proof.jsonl` (`p1.tput.<op>.b<B>`, MEASURED 2026-10-10).
- The **naive baseline** is the fast float64 algorithm (`base_sps`).
- The **strict baseline** is the best CPU number at the same batch: max of fast float64, numpy float32 matmul,
  TFLite int8 with 1 thread, and TFLite int8 with all threads.

All speed-ups below are against the strict baseline unless stated otherwise. As a same-session sanity check, the job
also re-measures the numpy fast-algorithm and float32-matmul CPU numbers. They are reported, but not used for the
verdicts.

**Correctness.** 512 held-out signals (seed 2, as in section 1). Output SNR vs the float64 matrix product, in dB.

## Claims, with what counts as a win and what falsifies each

| id | claim (prediction) | win / confirmed if | falsified if |
|---|---|---|---|
| G1 | **Large batch, device-resident:** the GPU beats the best CPU on DFT-256 by at least 5x at B=1024 (best GPU precision, median). | lower CI bound of best-GPU sps >= 5 x 6.02M = 30.1M signals/s | upper CI bound < 6.02M (the GPU does not even beat the CPU) |
| G2 | **B=1 latency:** the GPU LOSES at B=1 on DFT-256, even device-resident, because of kernel-launch overhead. | best-GPU device sps upper CI < 412k (CPU int8, 1 thread) | best-GPU device sps lower CI > 412k |
| G3 | **End-to-end from host memory, B=1024, DFT-256:** transfer-bound. The GPU is within 0.5x to 2x of the best CPU, so no decisive win. | best-GPU e2e median in [3.0M, 12.0M] | median > 12.0M (decisive GPU win) or < 3.0M (decisive loss) |
| G4 | **Breadth, device-resident, B=1024:** the GPU beats the strict CPU baseline on at least 7 of the 8 operators (matched16 is the likely exception: 256x32 is too small to use the GPU). | >= 7/8 ops with best-GPU lower CI > strict CPU | <= 5/8 ops |
| G5 | **Crossover batch (e2e, DFT-256):** the smallest B at which best-GPU e2e beats the strict CPU is between 16 and 256 inclusive, or the GPU never wins e2e (consistent with G3). | crossover in {16, 64, 256} or none | crossover at B <= 4 |
| G6 | **Correctness:** fp32 >= 100 dB and fp16 >= 50 dB on every op. int8 int32-accumulator SNR equals the section 1 CPU naive `int8_acc32_no_outq_db` within 0.05 dB on every op (integer arithmetic is exact, so it should match bit for bit). | all three hold on all 8 ops | any op misses any one |

A fail on any claim is as publishable as a pass. Nothing here is tuned after seeing the data. The
only allowed post-hoc change is fixing a crash, and any such fix is logged in the REPORT section.

## Addendum 2026-10-14: G7 (computer-imagine-learning E2), registered BEFORE any E2 run

Ballot cil-g7, Aidan 2026-10-14 14:59 ET, option A "register G7 as written". G1-G6 above are unchanged. G7 is judged by
its own job (not `gpu_run.py`), through gpuq like every GPU job. Full text and context:
arccoxx/computer-imagine-learning `PREREG.md` (E2 / G7).

| id | claim (prediction) | win / confirmed if | falsified if |
|---|---|---|---|
| G7 | **Continuous time:** a Koopman/DMD continuous-time linear generator fit to `ifield/coupled_modes.py` states sampled at 4x subsampling beats linear interpolation between those frames by at least 2x off-grid. | interp RMSE / generator RMSE >= 2.0, over all state components at every off-grid time of the dense reference trajectory | ratio < 2.0: E2 is killed |
