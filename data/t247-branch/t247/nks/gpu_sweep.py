"""t247 NKS GPU lane - fam_nks k_ca_infer (T247-NKS-01) batched on the RTX 5080. SIMULATION, not hardware.
Exact ECA rule identification from n noisy (neighbourhood -> next) observations, B random rules per config at once.
method: majority vote per neighbourhood; naive baseline: first-seen lookup table (same contract as fam_nks.k_ca_infer).
Grid = the T247-NKS-01 spec grid in nightly/fam_nks.py (n x noise x mode, 50 configs). One round = the whole grid at one
seed; rounds run seed, seed+1, ... until --minutes elapse or gpuq asks to checkpoint. Then one proof row per config in
t247/proof.jsonl, aggregated over the job's seeds: extra.n_experiments = B x rounds rules, extra.wins = rules the method
recovers and the baseline does not (losses = the reverse). Exit 0 either way. ALL GPU work through gpuq (fed by work/tools/gpu_feeder.py):
  python3.12 -m gpuq submit --vram 3G --priority 0 --checkpointable --agent claude-code --project t247 --tag t247/nks-gpu
      --name t247-nks-gpu --cwd C:\\src\\pluto-t247 -- python3.12 t247/nks/gpu_sweep.py --seed 1000 --minutes 9
CPU self-test (no CUDA):  GPUQ_CPU_ONLY=1 CUDA_VISIBLE_DEVICES= python3.12 t247/nks/gpu_sweep.py --selftest"""
import os, sys, time, argparse, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); T247 = os.path.dirname(HERE)
sys.path.insert(0, T247); sys.path.insert(0, os.path.join(T247, 'nightly'))
import common  # noqa: E402
import fam_nks  # noqa: E402
import torch  # noqa: E402

GRID = next(s for s in fam_nks.SPECS if s['id'] == 'T247-NKS-01')['grid']
W, BURN = 128, 64


def ca_infer(B, n, noise, mode, seed, dev):
    """Return (method_ok, baseline_ok) bool tensors of shape (B,), one entry per random ECA rule."""
    g = torch.Generator(device=dev).manual_seed(seed)
    rules = torch.randint(0, 256, (B, 1), generator=g, device=dev)
    tab = ((rules >> torch.arange(8, device=dev)) & 1).to(torch.uint8)                       # (B, 8)
    if mode == 'uniform':
        idx = torch.randint(0, 8, (B, n), generator=g, device=dev)
    else:  # watch the rule run after a burn-in, then sample n observed neighbourhoods
        x = torch.randint(0, 2, (B, W), generator=g, device=dev, dtype=torch.uint8); rows = []
        for t in range(BURN + n // W + 2):
            nb = (x.roll(1, 1).long() << 2) | (x.long() << 1) | x.roll(-1, 1).long()
            if t >= BURN:
                rows.append(nb)
            x = tab.gather(1, nb)
        allnb = torch.cat(rows, 1)
        perm = torch.rand(allnb.shape, generator=g, device=dev).argsort(1)[:, :n]
        idx = allnb.gather(1, perm)
    y = tab.gather(1, idx).long() ^ (torch.rand((B, n), generator=g, device=dev) < noise).long()
    ones = torch.zeros(B, 8, device=dev, dtype=torch.long).scatter_add_(1, idx, y)
    tot = torch.zeros(B, 8, device=dev, dtype=torch.long).scatter_add_(1, idx, torch.ones_like(y))
    okm = (tot > 0).all(1) & ((ones * 2 > tot).to(torch.uint8) == tab).all(1)
    hit = idx.unsqueeze(1) == torch.arange(8, device=dev).view(1, 8, 1)                        # (B, 8, n)
    first = hit.to(torch.uint8).argmax(2)                                                     # first position per k
    fs = y.gather(1, first)
    okb = hit.any(2).all(1) & (fs == tab.long()).all(1)
    return okm, okb


CONFIGS = list(itertools.product(GRID['n'], GRID['noise'], GRID['mode']))


def parse_configs(spec):
    """--configs "n:noise:mode,..." (chosen by work/tools/gpu_feeder.py from earlier results); empty = the spec grid."""
    return [(int(n), float(z), m) for n, z, m in (c.split(':') for c in spec.split(','))] if spec else CONFIGS


def log_rows(acc, seeds, B, dev, job, configs=CONFIGS):
    """One proof row per config, aggregated over the seeds this job ran (keeps proof.jsonl at ~50 rows per job)."""
    for (n, noise, mode), (m, b, w, l, wall) in zip(configs, acc):
        N = B * len(seeds)
        common.log('p5gpu_ca_infer_n%d_noise%g_%s_s%d-%d' % (n, noise, mode, seeds[0], seeds[-1]),
                   dict(n=n, noise=noise, mode=mode, seed0=seeds[0], seed1=seeds[-1], B=B, W=W, burn=BURN,
                        kernel='t247_ca_infer'),
                   m / N, b / N, wall, 'SIMULATION',
                   'fraction of random ECA rules recovered exactly (majority vote)', 'naive first-seen lookup table',
                   dict(n_experiments=N, wins=w, losses=l, device=str(dev), gpuq_job=job, spec='T247-NKS-01',
                        gen_seed='seed*100+config_index'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--minutes', type=float, default=9)
    ap.add_argument('--B', type=int, default=32768); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--configs', default='')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])  # cpu: work/tools/neuro_orch.py fills idle cores
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    configs = parse_configs(a.configs)
    if a.selftest:  # CPU, tiny B, proof rows go to a throwaway file; the method must beat the baseline at noise 0.1
        okm, okb = ca_infer(512, 256, 0.1, 'trajectory', 1, torch.device('cpu'))
        okm0, _ = ca_infer(512, 1024, 0.0, 'uniform', 2, torch.device('cpu'))
        assert parse_configs('48:0.15:uniform') == [(48, 0.15, 'uniform')] and parse_configs('') == CONFIGS
        assert okm0.all() and okm.float().mean() > okb.float().mean(), (okm.float().mean(), okb.float().mean())
        print('selftest ok: noise0.1 traj method %.3f baseline %.3f' % (okm.float().mean(), okb.float().mean())); return
    if a.device == 'cpu':  # outside gpuq; yields (logs what it has, exits) when the orchestrator raises its yield flag
        runtime = None
        if a.threads:
            torch.set_num_threads(a.threads)
        yield_flag = os.environ.get('ORCH_YIELD_FILE', '')
        should_stop = lambda: bool(yield_flag) and os.path.exists(yield_flag)
    else:
        from gpuq import runtime
        runtime.apply_limits(); runtime.start_reporter()
        assert torch.cuda.is_available(), 'CUDA not available'
        should_stop = runtime.should_checkpoint
    dev, job, t0, seeds = torch.device(a.device), os.environ.get('GPUQ_JOB_ID'), time.time(), []
    acc = [[0, 0, 0, 0, 0.0] for _ in configs]
    while time.time() - t0 < a.minutes * 60:
        s = a.seed + len(seeds)
        for ci, (n, noise, mode) in enumerate(configs):
            t = time.perf_counter()
            okm, okb = ca_infer(a.B, n, noise, mode, s * 100 + ci, dev)
            r = acc[ci]
            r[0] += okm.sum().item(); r[1] += okb.sum().item(); r[2] += (okm & ~okb).sum().item()
            r[3] += (okb & ~okm).sum().item(); r[4] += time.perf_counter() - t
        seeds.append(s)
        print('seed %d done: %d experiments, %.0fs' % (s, len(seeds) * len(configs) * a.B, time.time() - t0), flush=True)
        if should_stop():  # ponytail: no resume state; rows logged below, feeder submits the next seed block
            break
    if seeds:
        log_rows(acc, seeds, a.B, dev, job, configs)
    print('DONE rows=%d experiments=%d seeds=%d..%d wall=%.0fs' % (len(configs) if seeds else 0,
          len(seeds) * len(configs) * a.B, a.seed, a.seed + len(seeds) - 1, time.time() - t0), flush=True)
    if runtime and runtime.should_checkpoint():
        runtime.preempted()

if __name__ == '__main__':
    main()
