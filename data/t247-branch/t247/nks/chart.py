"""Phone-portrait chart for part 5 from the results dict (t247/results/part5_nks.json). SIMULATION."""
import os
import sys
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402


def make(OUT):
    pa = OUT['parts']['a_explorer']; inf = OUT['parts']['b_inference']['identification']; lrn = OUT['parts']['c_learnability']
    dist88 = {int(k): v for k, v in pa['eca_class_distribution_88_minimal'].items()}
    acc = pa['validation']['acc_insample']; loo_acc = pa['validation']['acc_loo']; base_acc = pa['validation']['majority_baseline']
    import matplotlib  # noqa: E402
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt  # noqa: E402
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 16, 'legend.fontsize': 13,
                         'xtick.labelsize': 14, 'ytick.labelsize': 14})
    fig = plt.figure(figsize=(7, 12.4), dpi=160)
    fig.text(0.5, 0.985, 'NKS tooling: CA explorer + rule learning', ha='center', va='top', fontsize=19, weight='bold')
    fig.text(0.5, 0.955, 'SIMULATION (computational)', ha='center', va='top', fontsize=14, color='#b22222', weight='bold')
    ax1 = fig.add_axes([0.14, 0.715, 0.80, 0.185])
    cnt = [dist88[k] for k in range(1, 5)]
    bars = ax1.bar(['1\nfixed', '2\ncyclic', '3\nchaotic', '4\ncomplex'], cnt, color=['#9e9e9e', '#4c72b0', '#dd8452', '#55a868'])
    for bb, c in zip(bars, cnt):
        ax1.text(bb.get_x() + bb.get_width() / 2, c + 0.5, str(c), ha='center', fontsize=14)
    ax1.set_title('88 distinct ECA rules, auto-classified', fontsize=16)
    ax1.set_ylabel('rules'); ax1.set_ylim(0, max(cnt) * 1.25)
    ax1.text(0.98, 0.95, 'vs textbook labels: %.0f%%\n(LOO %.0f%%, naive %.0f%%)' % (100 * acc, 100 * loo_acc, 100 * base_acc),
             transform=ax1.transAxes, ha='right', va='top', fontsize=12)
    ax2 = fig.add_axes([0.14, 0.455, 0.80, 0.17])
    nz = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3]
    ax2.plot(nz, [100 * inf['uniform_%g' % z]['id_rate'] for z in nz], 'o-', lw=3, label='majority vote, random probes')
    ax2.plot(nz, [100 * inf['trajectory_%g' % z]['id_rate'] for z in nz], 's-', lw=3, label='majority vote, watch it run')
    ax2.plot(nz, [100 * inf['uniform_%g' % z]['id_rate_first_seen'] for z in nz], 'x--', lw=2, color='gray', label='naive first-seen')
    ax2.set_xlabel('observation noise (bit-flip prob.)'); ax2.set_ylabel('rules recovered %')
    ax2.set_title('Recover exact rule (n <= 20k obs.)', fontsize=16); ax2.set_ylim(-5, 160); ax2.legend(loc='upper right', fontsize=11)
    ax3 = fig.add_axes([0.14, 0.205, 0.80, 0.17])
    R1 = lrn['r1']
    for m, st in (('lookup', 'o-'), ('mlp_h2', 's-'), ('mlp_h8', 'd-'), ('logreg', '^-'), ('persistence', 'x--')):
        ax3.semilogx(R1['ns'], [100 * R1['results'][m][str(n)]['exact'] for n in R1['ns']], st, lw=2.5,
                     label='%s (%d p)' % (m.replace('_h', ' h'), R1['results'][m]['params']))
    ax3.axvline(R1['bounds']['coupon_mean'], color='k', ls=':', lw=1.5)
    ax3.text(R1['bounds']['coupon_mean'] * 1.08, 50, 'coupon\n%.0f' % R1['bounds']['coupon_mean'], fontsize=11)
    ax3.set_xlabel('training examples'); ax3.set_ylabel('exact rule %'); ax3.set_ylim(-5, 105)
    ax3.set_title('Lookup table vs same-size neural nets', fontsize=16); ax3.legend(fontsize=10, loc='lower right')
    fig.text(0.04, 0.125, 'What it is: enumerate tiny programs (CA), sort them\nby behaviour, infer the exact rule from data.', fontsize=13, va='top', linespacing=1.15)
    fig.text(0.04, 0.075, 'Why it matters: a lookup table beats same-size nets;\n69% of rules are unrecoverable by just watching.', fontsize=13, va='top', linespacing=1.15)
    fig.text(0.04, 0.025, 'What we can do now: probe actively, let MDL pick size.', fontsize=13, va='top')
    os.makedirs(common.CHARTS, exist_ok=True)
    fig.savefig(os.path.join(common.CHARTS, '05_nks.png'))


if __name__ == '__main__':
    make(json.load(open(os.path.join(common.RESULTS, 'part5_nks.json'))))
