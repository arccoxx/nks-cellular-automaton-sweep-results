"""Phone-readable portrait chart for Part 1 (reads t247/results/part1_dsp.json)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r = json.load(open(os.path.join(common.RESULTS, 'part1_dsp.json')))
plt.rcParams.update({'font.size': 16, 'axes.titlesize': 19, 'axes.labelsize': 17, 'legend.fontsize': 13.5})
fig = plt.figure(figsize=(7, 12.4), dpi=160)
fig.text(0.5, 0.985, 'TPU-as-DSP: classic DSP as int8 matrices', ha='center', va='top', fontsize=20, weight='bold')
fig.text(0.5, 0.955, 'MEASURED on this PC (Ryzen 7 9800X3D, CPU only)', ha='center', va='top', fontsize=14, color='#b03030')

ax = fig.add_axes([0.30, 0.60, 0.65, 0.31])
names = list(r['ops'].keys()); y = np.arange(len(names))
q = [r['ops'][k]['snr_tflite_int8_db'] for k in names]; nv = [r['ops'][k]['snr_naive_int8_db'] for k in names]
ac = [r['ops'][k]['snr_int8_acc32_no_outq_db'] for k in names]
ax.barh(y - 0.27, ac, 0.27, color='#9ecae1', label='int8 in, int32 out (ceiling)')
ax.barh(y, q, 0.27, color='#08519c', label='TFLite int8 (calibrated)')
ax.barh(y + 0.27, nv, 0.27, color='#bdbdbd', label='naive int8 baseline')
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=14); ax.invert_yaxis(); ax.set_xlabel('output SNR vs float64 (dB)')
ax.set_title('Accuracy: int8 keeps 26-36 dB'); ax.legend(loc='lower right', framealpha=0.9); ax.grid(axis='x', alpha=0.3)

ax2 = fig.add_axes([0.17, 0.25, 0.78, 0.27])
op = 'dft256'; T = r['throughput'][op]; Bs = sorted(int(b) for b in T)
g = lambda k: [T[str(b)][k] if str(b) in T else T[b][k] for b in Bs]
ax2.loglog(Bs, g('base_sps'), 'o-', color='#636363', lw=2.5, label='numpy FFT float64 (baseline)')
ax2.loglog(Bs, g('np_f32_matmul_sps'), 's-', color='#9ecae1', lw=2.5, label='float32 matmul')
ax2.loglog(Bs, [max(a, b) for a, b in zip(g('tflite_int8_1t_sps'), g('tflite_int8_allt_sps'))], 'D-', color='#08519c', lw=3, label='TFLite int8 (best threads)')
cb = r['coral_bound'][op]['coral_ceiling_sps']
ax2.axhline(cb, color='#e6550d', ls='--', lw=2.5, label='Coral USB2 ceiling (SIMULATION bound)')
ax2.set_xlabel('batch size (signals)'); ax2.set_ylabel('signals / s'); ax2.set_title('Speed: 256-pt DFT'); ax2.legend(loc='lower right', fontsize=12)
ax2.grid(alpha=0.3, which='both')

txt = ("What it is: DFT, STFT, wavelets, Hilbert, FrFT, matched\nfilters and a learned codec, each as ONE fixed int8 matrix.\n"
       "Why it matters: any int8 matmul engine becomes a DSP.\nThe int8 OUTPUT caps SNR at 26-36 dB (int32 out: 36-45 dB).\n"
       "What we can do now: CPU int8 is 3-7x numpy FFT (DFT).\nCoral over USB2 cannot beat this CPU at any batch (I/O bound);\n"
       "Coral not attached, compiler not run: NOT MEASURED.")
fig.text(0.04, 0.165, txt, ha='left', va='top', fontsize=13.2, linespacing=1.35)
out = os.path.join(common.CHARTS, '01_dsp.png'); os.makedirs(common.CHARTS, exist_ok=True); fig.savefig(out); print(out)
