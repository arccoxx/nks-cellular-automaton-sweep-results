"""Phone-readable portrait chart for the Part 1 GPU lane (reads t247/results/part1_gpu.json after gpu_run.py --log)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r = json.load(open(os.path.join(common.RESULTS, 'part1_gpu.json'))); C = r['cells']; V = r['verdicts']
Bs = [1, 4, 16, 64, 256, 1024]; OPS = ['dft256', 'stft64x32', 'haar_dwt', 'morlet6', 'hilbert', 'frft_a0.5', 'matched16', 'codec_enc64']
cell = lambda op, p, g, B: C[f'{op}|{p}|{g}|{B}']
best = lambda op, g, B: max((cell(op, p, g, B) for p in ('fp32', 'fp16', 'int8')), key=lambda c: c['sps_median'])
plt.rcParams.update({'font.size': 16, 'axes.titlesize': 19, 'axes.labelsize': 17, 'legend.fontsize': 12.5})
fig = plt.figure(figsize=(7, 12.4), dpi=160)
fig.text(0.5, 0.985, 'TPU-as-DSP on the RTX 5080', ha='center', va='top', fontsize=20, weight='bold')
fig.text(0.5, 0.955, f'MEASURED via gpuq ({r["env"]["device"]}, torch {r["env"]["torch"].split("+")[0]})', ha='center', va='top', fontsize=12.5, color='#b03030')

ax = fig.add_axes([0.17, 0.57, 0.78, 0.33])
ax.loglog(Bs, [r['naive_cpu'][f'dft256|{B}'] for B in Bs], 'o-', color='#636363', lw=2.5, label='CPU numpy FFT f64 (naive)')
ax.loglog(Bs, [r['strict_cpu'][f'dft256|{B}'] for B in Bs], 'D-', color='#08519c', lw=3, label='CPU best (incl. TFLite int8)')
for p, col, mk in (('fp16', '#e6550d', 's'), ('int8', '#31a354', '^'), ('fp32', '#fdae6b', 'v')):
    m = np.array([cell('dft256', p, 'device', B)['sps_median'] for B in Bs]); ci = np.array([cell('dft256', p, 'device', B)['ci95'] for B in Bs])
    ax.errorbar(Bs, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt=mk + '-', color=col, lw=2.2, capsize=3, label=f'GPU {p}, data on GPU')
e = [best('dft256', 'e2e', B)['sps_median'] for B in Bs]
ax.loglog(Bs, e, 'x--', color='#756bb1', lw=2.5, ms=9, label='GPU best, host in/out (e2e)')
ax.set_xlabel('batch size (signals)'); ax.set_ylabel('signals / s'); ax.set_title('Speed: 256-pt DFT as one matrix')
ax.set_ylim(5e3, 3e8); ax.legend(loc='upper left', fontsize=11); ax.grid(alpha=0.3, which='both')

ax2 = fig.add_axes([0.30, 0.25, 0.65, 0.24]); y = np.arange(len(OPS))
dv = [best(o, 'device', 1024)['sps_median'] / r['strict_cpu'][f'{o}|1024'] for o in OPS]
ee = [best(o, 'e2e', 1024)['sps_median'] / r['strict_cpu'][f'{o}|1024'] for o in OPS]
ax2.barh(y - 0.2, dv, 0.4, color='#e6550d', label='data on GPU'); ax2.barh(y + 0.2, ee, 0.4, color='#756bb1', label='host in/out')
ax2.axvline(1, color='k', lw=1.5); ax2.set_xscale('log'); ax2.set_yticks(y); ax2.set_yticklabels(OPS, fontsize=13); ax2.invert_yaxis()
ax2.set_xlabel('GPU / best CPU, B=1024 (x)'); ax2.set_title('All 8 operators at B=1024'); ax2.legend(loc='lower right', fontsize=11); ax2.grid(axis='x', alpha=0.3, which='both')

g1, g2, g3 = V['G1'], V['G2'], V['G3']
txt = (f"Takeaway: with data already on the GPU, DFT-256 at B=1024 runs\n{g1['obs'] / 1e6:.0f}M signals/s ({g1['prec']}), "
       f"{g1['obs'] / r['strict_cpu']['dft256|1024']:.0f}x the best CPU (6.0M).\n"
       f"From host memory it gets {g3['obs'] / 1e6:.1f}M ({g3['obs'] / r['strict_cpu']['dft256|1024']:.1f}x): PCIe copies eat the gain.\n"
       f"At B=1 the GPU does {g2['obs'] / 1e3:.0f}k/s vs 412k CPU int8: launch latency.\n"
       f"Pre-registered: G1 {g1['verdict']}, G2 {g2['verdict']}, G3 {g3['verdict'].split(' ')[0]},\n"
       f"G4 {V['G4']['verdict']}, G5 {V['G5']['verdict']}, G6 {V['G6']['verdict']}.\n"
       f"Per call ~10 us at every B: still launch-bound at B=1024.")
fig.text(0.04, 0.175, txt, ha='left', va='top', fontsize=12.2, linespacing=1.4)
out = os.path.join(common.CHARTS, '07_dsp_gpu.png'); fig.savefig(out); print(out)
