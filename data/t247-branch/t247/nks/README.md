# t247 part 5 - NKS tooling (SIMULATION)

Everything here is a computational experiment (label **SIMULATION**). The one exception is explorer throughput, which is
wall-clock **MEASURED** on AidanSuper (CPU, numpy, BelowNormal priority). Zero LLM tokens, $0.
Reproduce with `python3.12 t247/nks/run.py`, about 200 s on 16 cores. It writes `t247/results/part5_nks.json`,
appends 102 lines to `t247/proof.jsonl` and draws `t247/charts/05_nks.png` (`nks/chart.py` redraws the chart from the JSON).

| file | what |
|---|---|
| `ca.py` | vectorized ECA / radius-r / 5-neighbour totalistic CA, 88 ECA equivalence classes, features (lzma ratio, shifted-cycle detection, damage spreading = Lyapunov proxy), Wolfram-class auto-classifier, reference labels |
| `rewrite.py` | 2-tag rewrite systems over {0,1} (all productions of length 1..3, 196 systems) |
| `infer.py` | rule inference from noisy observations: majority-vote table vs first-seen baseline; two-part MDL radius selection |
| `learn.py` | learnability bounds (finite-class PAC, coupon collector, delta-cover) and lookup vs logistic regression vs matched-size MLPs |
| `run.py`, `chart.py` | experiment driver, phone chart |
| `../nightly/fam_nks.py` | two cheap kernels + specs for the t237 overnight engine |

## (a) Explorer and auto-classifier
The classifier uses 3 random initial conditions (density 1/2), W=200 and T=400, and analyses the last 200 rows. Its rules, in order:
- class 1 if most runs end in a homogeneous fixed point;
- class 2 if most runs end in a cycle (shifts allowed), found within the last 200 rows (period up to 128);
- otherwise class 3 if the spacetime lzma ratio is at least 0.7;
- otherwise class 4.

Reference labels come from the commonly cited Wolfram (1984, ANKS) assignments:
- class 1: 0 8 32 40 128 136 160 168
- class 2: 1 2 3 4 5 6 7 9 11 13 15 19 23 24 51 56 108 170 184 204
- class 3: 18 22 30 45 60 86 90 105 126 129 146 150
- class 4: 54 110 124 137 193

| test (45 reference rules) | accuracy | baseline (always class 2) |
|---|---|---|
| lzma rule, threshold 0.7 (**in-sample**: I picked the threshold after looking at these rules) | 100% (45/45) | 44% |
| same rule, leave-one-out threshold refit | 100% | 44% |
| damage-speed rule instead of lzma (v >= 0.5 light-cone units, in-sample) | 97.8% | 44% |

- **Census of the 88 inequivalent ECA:** class 1/2/3/4 = 8/65/12/3. The class-4 picks are 54, 110 and **73**. Rule 73 is
  normally called class 2, because it forms walls that only look aperiodic at W=200 and T=400. The class-3 picks are 18 22 30 45 60 90 105 **106** 122 126 146 150.
  Rule 106 is sometimes called class 4. Over all 256 rules the counts are 24/194/30/8.
- **Totalistic k=2, r=2 (64 codes):** 15/17/29/3. Baseline: 64 random general r=2 tables give 0/29/31/4.
  The fraction of class 4 is 4.7% vs 6.3%, so there is no evidence that totalistic rules are richer.
- **2-tag systems (196, init `1011010011`):** 24 halt, 46 cycle, 111 blow up past length 600, 15 still open after 3000 steps.
  That is 92.3% resolved, against 35.7% for the naive 300-step budget.
- **Throughput (MEASURED):** the numpy explorer runs all 256 rules in parallel at 1.96e8 cell-updates/s, against 1.09e7 for a pure-python loop (18x).

Caveats:
- A 45-rule reference set is small, and the labels are partly conventional. Rule 54 and the 3-vs-4 boundary are debated.
- Finite width and time can make class-2 rules with long transients look like class 4 (rule 73).
- Behaviour classes for tag systems are not textbook labels.

## (b) Rule inference from data
**Identification** means every neighbourhood has been observed and the inferred table equals the truth, at that n and at every
larger n tested. The test covers the 88 minimal rules with 3 seeds each and allows at most 20,000 observations. Noise flips the observed next bit.

| noise | random probes: majority vote | random probes: naive first-seen | watch it run: majority vote | watch it run: first-seen |
|---|---|---|---|---|
| 0 | 100% (median n=20) | 100% | 30.7% (median n=31) | 30.7% |
| 0.05 | 100% (24) | 65.9% | 30.7% | 21.2% |
| 0.1 | 100% (31) | 49.2% | 30.7% | 12.9% |
| 0.2 | 100% (60) | 23.1% | 30.7% | 4.5% |
| 0.3 | 100% (131) | 6.1% | 30.7% | 0.8% |

**Identifiability finding:** with noise 0, 61 of the 88 rules (all 8 class 1, 49 class 2, and class-3 rules 18 122 126 146) **cannot be
identified from their own long-run trajectory**, because some neighbourhoods never occur after the transient. Active probing (setting random
states) fixes this at about 20 samples. Watching passively caps out at 31%, however much data there is.

**MDL radius selection** (40 random rules per cell, r in 0..3) vs max-likelihood (minimum training error, ties go to the smaller r):

| setting | MDL | max-likelihood |
|---|---|---|
| noise 0 | 97.5-100% | 97.5-100% |
| noise 0.05, n=64-256 | 95-100% | 10-20% |
| noise 0.1, n=64-256 | 100% | 0-5% |
| n=4096, any noise | 100% | 100% |

## (c) Learnability bounds vs matched-size nets
**Bounds:**

| | radius 1 (|H| = 2^8) | radius 2 (|H| = 2^32) |
|---|---|---|
| finite-class PAC bound (epsilon=0.01, delta=0.05) | 854 | 2518 |
| coupon-collector mean | 21.7 | 129.9 |
| delta-cover (all neighbourhoods seen w.p. 0.95) | 38 | 204 |

**Empirical setup:** noise-free iid uniform training samples. Accuracy is per cell over all neighbourhoods, and "exact" means the rule was recovered exactly. Rollout is 100-step agreement from a random state.

| r=1, 88 rules x 2 seeds | params | n=32: acc / exact | n=1024: acc / exact / rollout |
|---|---|---|---|
| lookup table (majority) | 8 | 0.993 / 94% | 1.000 / 100% / 1.000 |
| MLP h=2 (matched size) | 11 | 0.934 / 63% | 0.945 / 64% / 0.860 |
| MLP h=8 | 41 | 0.991 / 93% | 0.999 / 99% / 0.997 |
| logistic regression | 4 | 0.836 / 42% | 0.835 / 43% / 0.774 |
| baseline: majority class / persistence | 1 | 0.626 / 0.500 | 0.631 / 0.500 |

| r=2, 30 random rules x 2 seeds | params | n=128 exact | n=2048: acc / exact / rollout |
|---|---|---|---|
| lookup table | 32 | 80% | 1.000 / 100% / 1.000 |
| MLP h=5 (matched size) | 36 | 30% | 0.934 / 20% / 0.690 |
| MLP h=16 | 113 | 77% | 0.999 / 97% / 0.984 |
| logistic regression | 6 | 0% | 0.681 / 0% / 0.615 |
| baseline: majority class / persistence | 1 | 0% | 0.580 / 0.514 |

What the numbers show:
- The lookup table reaches 100% exact recovery at n of about 64 (r=1) and 512 (r=2). That is close to the coupon/cover numbers and about 13x / 5x below the PAC bound.
- Neural nets of matched size plateau well short of exact recovery (64% and 20%).
- Nets need about 3.5-5x the parameters to match the table, and even then they miss a few rules at large n.

Caveats:
- This is a best case for the table, with uniform inputs and no noise; part (b) shows how trajectory data breaks identifiability.
- The MLPs use sklearn lbfgs with one random init and no tuning.
- PAC is a worst-case, any-distribution bound, so it is loose by design.

## Nightly families
`t247/nightly/fam_nks.py` adds two kernels, each under 0.02 s per call:
- `t247_ca_infer`: majority vote vs first-seen, for random probes or watching the rule run.
- `t247_mdl_radius`: MDL vs max-likelihood radius selection.

It also defines specs `T247-NKS-01` and `T247-NKS-02` in the t237 spec format. To plug them in, run `KERNELS.update(fam_nks.KERNELS)` in
`t237-engine/engine/sims.py` and drop the SPECS dicts into `specs/*.json`.
