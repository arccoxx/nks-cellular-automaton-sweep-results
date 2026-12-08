"""Short portrait MP4 (20 s, 15 fps, 720x1280): three t247 ideas moving at once. All panels are SIMULATION (synthetic
signals / dynamics); the int8 STFT uses the same int8 arithmetic as Part 1, emulated in numpy.
Run with the t247 venv (needs imageio-ffmpeg):  C:\\src\\t247-venv\\Scripts\\python.exe t247/video.py"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, 'dsp'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
import imageio_ffmpeg
import common
import operators as O

plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
plt.rcParams.update({'font.size': 15})
FPS, SEC = 15, 20; NF = FPS * SEC

# --- panel A: int8 STFT of a long chirp + tone + burst signal (column-by-column) ---
n_long = 256 * 40; t = np.arange(n_long); r = np.random.default_rng(3)
sig = np.cos(2 * np.pi * (0.03 * t + 0.5 * (0.4 / n_long) * t ** 2)) + 0.5 * np.cos(2 * np.pi * 0.12 * t)
sig += 1.5 * np.exp(-0.5 * ((t - 0.6 * n_long) / 400) ** 2) * np.cos(2 * np.pi * 0.35 * t) + 0.3 * r.standard_normal(n_long)
frames = np.lib.stride_tricks.sliding_window_view(sig, 256)[::64]; frames = frames / np.abs(frames).max(1, keepdims=True)
Wd = O.dft()  # 256-pt DFT as a matrix; int8 emulation: per-channel weights, int8 input, int8 output
sw = np.maximum(np.abs(Wd).max(0), 1e-12) / 127; Wq = np.round(Wd / sw) * sw; Xq = np.round(frames * 127) / 127
Yacc = Xq @ Wq; so = np.abs(frames @ Wd).max() / 127; Y8 = np.clip(np.round(Yacc / so), -127, 127) * so
spec8 = 20 * np.log10(np.abs(Y8[:, :129] + 1j * Y8[:, 256:256 + 129]) + 1e-3).T
specf = 20 * np.log10(np.abs((frames @ Wd)[:, :129] + 1j * (frames @ Wd)[:, 256:256 + 129]) + 1e-3).T
ncol = spec8.shape[1]

# --- panel B: Kuramoto swarm, coupling ramps up over the clip ---
No = 64; om = r.normal(0, 0.6, No); th = r.uniform(0, 2 * np.pi, No); dt = 0.05

# --- panel C: elementary CA rule 110 spacetime ---
W_ca, T_ca = 160, NF; ca = np.zeros((T_ca, W_ca), np.uint8); ca[0, -1] = 1; rule = 110
tab = np.array([(rule >> i) & 1 for i in range(8)], np.uint8)
for i in range(1, T_ca):
    p = ca[i - 1]; ca[i] = tab[(np.roll(p, 1) << 2) | (p << 1) | np.roll(p, -1)]

fig = plt.figure(figsize=(7.2, 12.8), dpi=100)
fig.text(0.5, 0.985, 't247 in 20 seconds  (SIMULATION)', ha='center', va='top', fontsize=21, weight='bold')
axA = fig.add_axes([0.1, 0.67, 0.85, 0.25]); axB = fig.add_axes([0.2, 0.33, 0.6, 0.30]); axC = fig.add_axes([0.06, 0.04, 0.88, 0.24])
imA = axA.imshow(np.full_like(spec8, np.nan), aspect='auto', origin='lower', cmap='magma', vmin=spec8.max() - 50, vmax=spec8.max(), extent=[0, ncol, 0, 0.5])
axA.set_title('1. Spectrogram from ONE int8 matrix', fontsize=16); axA.set_ylabel('freq (cyc/sample)'); axA.set_xticks([])
txtA = axA.text(0.02, 0.92, '', transform=axA.transAxes, color='w', fontsize=13, va='top')
circ = np.linspace(0, 2 * np.pi, 200); axB.plot(np.cos(circ), np.sin(circ), color='#bbb', lw=1.5)
dots = axB.scatter(np.cos(th), np.sin(th), s=60, c=om, cmap='coolwarm'); arrow, = axB.plot([0, 0], [0, 0], color='k', lw=4)
axB.set_xlim(-1.25, 1.25); axB.set_ylim(-1.25, 1.25); axB.set_aspect('equal'); axB.axis('off')
axB.set_title('2. 64 digital oscillators syncing', fontsize=16); txtB = axB.text(0, -1.42, '', ha='center', fontsize=14)
imC = axC.imshow(np.zeros((90, W_ca)), cmap='Greys', vmin=0, vmax=1, aspect='auto', interpolation='nearest')
axC.set_title('3. Rule 110 (Wolfram class 4) unfolding', fontsize=16); axC.set_xticks([]); axC.set_yticks([])


def step(f):
    global th
    c = int(round((f + 1) / NF * ncol)); disp = np.full_like(spec8, np.nan); disp[:, :c] = spec8[:, :c]; imA.set_data(disp)
    if c > 0:
        e = np.mean((spec8[:, :c] - specf[:, :c]) ** 2) ** 0.5; txtA.set_text(f'int8 vs float64: rms diff {e:.2f} dB')
    K = 2.5 * f / NF
    for _ in range(3):
        z = np.mean(np.exp(1j * th)); th = th + dt * (om + K * np.abs(z) * np.sin(np.angle(z) - th))
    z = np.mean(np.exp(1j * th)); dots.set_offsets(np.c_[np.cos(th), np.sin(th)]); arrow.set_data([0, z.real], [0, z.imag])
    txtB.set_text(f'coupling K={K:.2f}   order r={abs(z):.2f}')
    lo = max(0, f - 89); win = ca[lo:f + 1]; pad = np.zeros((90 - len(win), W_ca)); imC.set_data(np.vstack([win, pad]))
    return imA, dots, arrow, imC, txtA, txtB


ani = animation.FuncAnimation(fig, step, frames=NF, blit=False)
out = os.path.join(common.CHARTS, 't247_20s.mp4')
ani.save(out, writer=animation.FFMpegWriter(fps=FPS, bitrate=1800, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']))
print(out, os.path.getsize(out))
