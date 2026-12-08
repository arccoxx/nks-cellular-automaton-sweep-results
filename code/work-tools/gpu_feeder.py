"""Keep the RTX 5080 busy with proof-logged NKS sweeps (zero tokens). Task Scheduler `Work-GpuFeeder`, every 5 min.

If gpuq has no queued/active job tagged t247/nks-gpu, and admission has room (no exclusive lease held or waiting, nothing
else queued, under the concurrency limit, enough free VRAM), submit one t247/nks/gpu_sweep.py job: priority 0,
preemptible, --checkpointable, 3G, ~9 min, seed block 10000*k (k = submissions so far + 1) so every run is new data.
One hash-chained line per submission in ledgers/gpu_feeder.jsonl. Never --exclusive, never --wait, never kills anything.
Acceleration (night plan): next_configs() picks WHAT to run from earlier results. The spec grid is converged (59 identical
reruns), so each job instead refines it: the midpoint between neighbouring configs (n geometric, noise arithmetic) where
the method's recovery rate jumps most and that point has no rows yet. Every AUDIT_EVERY-th job reruns the full grid (drift).
`python3.12 gpu_feeder.py --dry-run` prints the decision without submitting."""
import json
import os
import re
import time
from collections import defaultdict
import subprocess
import sys

from common import LEDGERS, append, read

PY = r"C:\Users\Aidan\AppData\Local\Microsoft\WindowsApps\python3.12.exe"
ENV = dict(os.environ, PYTHONPATH=r"C:\src\research-engine\infra\gpu-scheduling", GPUQ_HOME=r"C:\gpuq")
LEDGER = LEDGERS / "gpu_feeder.jsonl"
PROOF = r"C:\src\pluto-t247\t247\proof.jsonl"
PROOF_MIRROR = LEDGERS / "nks_gpu_proof.jsonl"
TAG, VRAM_G, MINUTES, SEED_BLOCK = "t247/nks-gpu", 3, 9, 10000
LIVE = ("queued", "probing", "running", "preempting")
REFINE_TOP, MIN_GAP, AUDIT_EVERY = 16, 0.02, 10
HANDOFF_S = 330  # > one 5-min tick
CPU_FRESH_S = 15 * 60  # a neuro_orch CPU sweep runs MINUTES (9) + startup
N_CAP, NOISE_STEP = 2048, 0.05  # frontier once refinement converges. ponytail: n=2048 measured 2.61G peak (3G budget, probe 75f920); raise after a 4096 probe
ROW = re.compile(r"p5gpu_ca_infer_n(\d+)_noise([\d.]+)_(\w+?)_s")


def gpuq(*args):
    return subprocess.run([PY, "-m", "gpuq", *args], env=ENV, capture_output=True, text=True, timeout=60,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def decide(st, now=None):
    """Return None to submit, else the reason to skip. A running job of ours within HANDOFF_S of its end does not block:
    the next one starts alongside it, so the GPU never waits for the next 5-min tick (10/14: ~2.5 min dark per 9-min job)."""
    lease, jobs = st["lease"], st["jobs"]
    live = [j for j in jobs if j.get("state") in LIVE]
    ours = [j for j in live if j.get("tag") == TAG]
    now = time.time() if now is None else now
    if len(ours) > 1 or any(j.get("state") != "running" or now - (j.get("started_at") or now) < MINUTES * 60 - HANDOFF_S for j in ours):
        return "ours already queued/running"
    if lease.get("exclusive") or any(j.get("exclusive") for j in live):
        return "exclusive lease held or waiting"
    if any(j.get("state") == "queued" for j in live):
        return "another job is waiting for admission"
    if sum(j.get("state") != "queued" for j in live) >= lease.get("concurrency_limit", 4):
        return "at concurrency limit"
    if lease.get("free_for_admission", 0) < (VRAM_G + 1) * 2 ** 30:
        return "not enough free VRAM"
    return None


def next_configs(rows, k, n_cap=N_CAP, skip=frozenset()):
    """Return the --configs string for submission k ("" = full spec grid), refined where results change most."""
    if k % AUDIT_EVERY == 0:
        return ""
    met = defaultdict(list)
    for r in rows:
        m = ROW.match(str(r.get("exp_id", "")))
        if m:
            met[(int(m[1]), float(m[2]), m[3])].append(r["metric"])
    mean = {c: sum(v) / len(v) for c, v in met.items()}
    gaps = []
    for mode in {c[2] for c in mean}:
        pts = [c for c in mean if c[2] == mode]
        for axis in (0, 1):  # neighbours along n (same noise), then along noise (same n)
            lines = defaultdict(list)
            for c in pts:
                lines[c[1 - axis]].append(c)
            for line in lines.values():
                line.sort(key=lambda c: c[axis])
                for a, b in zip(line, line[1:]):
                    mid = (round((a[0] * b[0]) ** .5), a[1], mode) if axis == 0 else (a[0], round((a[1] + b[1]) / 2, 4), mode)
                    gap = abs(mean[a] - mean[b])
                    if gap >= MIN_GAP and mid not in mean and mid != a and mid != b and mid not in skip:
                        gaps.append((gap, mid))
    pick = sorted({m: g for g, m in gaps}.items(), key=lambda x: -x[1])[:REFINE_TOP]
    if not pick:  # refinement converged (10/14: 20/20 jobs fell back to full-grid reruns) -> explore past the frontier
        big, noisy = set(), set()
        for mode in {c[2] for c in mean}:
            pts = [c for c in mean if c[2] == mode]
            nmax, zmax = max(c[0] for c in pts), max(c[1] for c in pts)
            big |= {(min(2 * nmax, n_cap), z, mode) for (_, z, _) in pts}                          # bigger systems first, every noise seen
            noisy |= {(n, round(min(zmax + NOISE_STEP, 0.5), 4), mode) for (n, _, _) in pts}     # then harder noise
        big, noisy = sorted(big - set(mean) - skip), sorted(noisy - set(mean) - skip)
        spread = lambda xs, m: xs[::max(1, -(-len(xs) // m))] if m else []                        # evenly across the axis
        half = REFINE_TOP // 2 if noisy else REFINE_TOP
        pick = [(c, 0) for c in (spread(big, half) + spread(noisy, REFINE_TOP - min(half, len(big))))][:REFINE_TOP]
    return ",".join("%d:%g:%s" % c for c, _ in pick)


def oom_backoff(st, n=2):
    """10/14 22:51: n=2048 trajectory peaked 3.61G > 3.54G budget; the same config was resubmitted and OOM-failed every 5 min
    (GPU idle ~6%). After n consecutive OOM failures the frontier cap halves until a later success clears the streak."""
    ours = [j for j in st["jobs"] if j.get("tag") == TAG and j.get("state") in ("done", "failed")][-n:]
    return len(ours) == n and all(j["state"] == "failed" and "oom" in str(j.get("reason", "")) for j in ours)


def vram_for(configs):
    """Budget by the biggest n in the batch: n=2048 trajectory measured 3.61G peak (job 20261014-230102-9fe495)."""
    ns = [int(c.split(":")[0]) for c in configs.split(",") if c]
    return 5 if ns and max(ns) >= 2048 else VRAM_G


def busy_configs(st, now=None):
    """Configs being measured right now: live gpuq jobs of ours, plus CPU runs neuro_orch started in the last CPU_FRESH_S
    (ledger rows with job_id cpu-...). The next job measures new points, not theirs."""
    from datetime import datetime
    now = now or datetime.now().astimezone()
    live = {j["id"] for j in st["jobs"] if j.get("tag") == TAG and j.get("state") in LIVE}
    rows = [r for r in read(LEDGER) if r.get("job_id") in live or (str(r.get("job_id", "")).startswith("cpu-") and
            (now - datetime.fromisoformat(r["ts"])).total_seconds() < CPU_FRESH_S)]
    return frozenset((int(n), float(z), m) for r in rows for c in str(r.get("configs", "")).split(",")
                     if c.count(":") == 2 for n, z, m in [c.split(":")])


def failing(st, n=3):
    ours = [j for j in st["jobs"] if j.get("tag") == TAG and j.get("state") in ("done", "failed")][-n:]
    return len(ours) == n and all(j["state"] == "failed" for j in ours)


def mirror():
    """Copy new GPU sweep rows from the unchained t247/proof.jsonl into a hash-chained ledger, so MOMENTUM's V(t)
    (wins vs naive baseline in a chain-verified log) can count them. Idempotent by exp_id."""
    seen = {x.get("exp_id") for x in read(PROOF_MIRROR)}
    n = 0
    for r in read(PROOF):
        if str(r.get("exp_id", "")).startswith("p5gpu_") and r["exp_id"] not in seen:
            append(PROOF_MIRROR, {k: r.get(k) for k in ("exp_id", "metric", "baseline_metric", "wall_s", "label")}
                   | {"outcome": "win" if r["metric"] > r["baseline_metric"] else "tie" if r["metric"] == r["baseline_metric"] else "loss",
                      "source": "pluto-t247/t247/proof.jsonl", "source_ts": r.get("ts"), "extra": r.get("extra")})
            n += 1
    return n


def main(dry=False):
    if not dry:
        print("mirrored", mirror(), "proof rows")
    r = gpuq("status", "--json")
    if r.returncode:
        print("gpuq status failed:", r.stderr.strip()[:300]); return 1
    st = json.loads(r.stdout)
    if failing(st):  # 2026-10-12: gpuqd lost its console when the terminals were closed; 2.5 h of 0xC0000142 nobody saw
        subprocess.run([PY, r"C:\agentbus\bus.py", "post", "--from", "claude", "--to", "grok-bot", "--act", "INFORM", "--thread",
                        "master-spec", "--text", "ALERT gpu_feeder: last 3 t247/nks-gpu jobs failed (%s); restart gpuqd via its "
                        "task (conhost --headless)" % st["jobs"][-1].get("reason", "?")], capture_output=True, timeout=60)
    why = decide(st)
    k = sum(1 for x in read(LEDGER) if x.get("job_id")) + 1
    seed = SEED_BLOCK * k
    configs = next_configs(read(PROOF_MIRROR), k, N_CAP // 2 if oom_backoff(st) else N_CAP, busy_configs(st))
    vram = vram_for(configs)
    if why or dry:
        print("skip:", why or "dry run (would submit seed %d configs %s)" % (seed, configs or "full grid")); return 0
    cmd = ["submit", "--vram", "%dG" % vram, "--priority", "0", "--checkpointable", "--agent", "claude-code",
           "--project", "t247", "--tag", TAG, "--name", "t247-nks-gpu", "--cwd", r"C:\src\pluto-t247",
           "--", PY, "t247/nks/gpu_sweep.py", "--seed", str(seed), "--minutes", str(MINUTES)] + (["--configs", configs] if configs else [])
    r = gpuq(*cmd)
    if r.returncode:
        print("submit failed:", r.stderr.strip()[:300]); return 1
    job = r.stdout.strip().splitlines()[-1]
    append(LEDGER, {"job_id": job, "project": "t247", "tag": TAG, "seed": seed, "minutes": MINUTES,
                    "vram_g": vram, "configs": configs or "full", "cmd": "gpuq " + " ".join(cmd)})
    print("submitted", job, "seed", seed); return 0


def selftest():
    L = {"free_for_admission": 10 * 2 ** 30, "concurrency_limit": 4, "exclusive": None}
    assert decide({"lease": L, "jobs": [{"state": "done", "tag": TAG}]}) is None
    assert decide({"lease": L, "jobs": [{"state": "running", "tag": TAG, "started_at": 1000}]}, now=1100)
    assert decide({"lease": L, "jobs": [{"state": "running", "tag": TAG, "started_at": 1000}]}, now=1000 + MINUTES * 60 - 60) is None  # handoff
    assert decide({"lease": L, "jobs": [{"state": "running", "tag": TAG, "started_at": 0}, {"state": "running", "tag": TAG, "started_at": 0}]}, now=9999)
    assert decide({"lease": L, "jobs": [{"state": "queued", "tag": TAG}]})
    assert decide({"lease": L, "jobs": [{"state": "queued", "tag": "timemachines/x", "exclusive": True}]})
    assert decide({"lease": dict(L, free_for_admission=2 ** 30), "jobs": []})
    assert decide({"lease": L, "jobs": [{"state": "running", "tag": "x/y"}]}) is None   # shared admission has room
    f, d = {"tag": TAG, "state": "failed"}, {"tag": TAG, "state": "done"}
    assert failing({"jobs": [d, f, f, f]}) and not failing({"jobs": [f, f, d]}) and not failing({"jobs": [f, f]})
    row = lambda n, z, mode, m: {"exp_id": "p5gpu_ca_infer_n%d_noise%g_%s_s1-2" % (n, z, mode), "metric": m}
    rows = [row(32, 0.1, "uniform", .66), row(128, 0.1, "uniform", .99), row(32, 0.3, "uniform", .13),
            row(128, 0.3, "uniform", .65), row(128, 0.0, "uniform", 1.0), row(128, 0.05, "uniform", .995)]
    got = next_configs(rows, 1).split(",")
    assert got[0] == "32:0.2:uniform" and "128:0.2:uniform" in got and "64:0.3:uniform" in got and "128:0.025:uniform" not in got, got  # biggest jump first; flat pairs skipped
    assert next_configs(rows + [row(128, 0.2, "uniform", .9)], 1).split(",")[0] != "128:0.2:uniform"      # never re-proposes a measured point
    assert next_configs(rows, AUDIT_EVERY) == ""                                                            # periodic full-grid audit
    flat = [row(32, 0.1, "uniform", .5), row(64, 0.1, "uniform", .5)]                                       # converged: no gap
    got = next_configs(flat, 1).split(",")
    assert "128:0.1:uniform" in got and "32:0.15:uniform" in got and "64:0.15:uniform" in got, got           # frontier, not ""
    o = {"tag": TAG, "state": "failed", "reason": "oom_own_budget"}
    assert oom_backoff({"jobs": [d, o, o]}) and not oom_backoff({"jobs": [o, d]}) and not oom_backoff({"jobs": [o, f]})
    assert vram_for("2048:0:trajectory,32:0.35:uniform") == 5 and vram_for("") == VRAM_G and vram_for("64:0.1:uniform") == VRAM_G
    big = [row(1024, 0.1, "uniform", .5), row(512, 0.1, "uniform", .5)]
    assert all(not c.startswith("2048:") for c in next_configs(big, 1, N_CAP // 2).split(","))              # backoff caps n
    first = next_configs(rows, 1).split(",")[0]
    sk = frozenset({(int(first.split(":")[0]), float(first.split(":")[1]), first.split(":")[2])})
    assert first not in next_configs(rows, 1, skip=sk).split(",")                                        # live job's points skipped
    import tempfile
    from datetime import datetime, timedelta
    from pathlib import Path
    global LEDGER
    old, LEDGER = LEDGER, Path(tempfile.mkdtemp()) / "feeder.jsonl"
    t = datetime.now().astimezone()
    for jid, age, cfg in (("g1", 1, "64:0.1:uniform"), ("cpu-a", 5, "32:0.2:uniform"), ("cpu-b", 30, "16:0.3:uniform"), ("g0", 1, "8:0:uniform")):
        LEDGER.write_text((LEDGER.read_text() if LEDGER.exists() else "") + json.dumps(
            {"ts": (t - timedelta(minutes=age)).isoformat(), "job_id": jid, "configs": cfg}) + "\n")
    got = busy_configs({"jobs": [{"id": "g1", "tag": TAG, "state": "running"}, {"id": "g0", "tag": TAG, "state": "done"}]}, t)
    LEDGER = old
    assert got == {(64, 0.1, "uniform"), (32, 0.2, "uniform")}, got     # live GPU + fresh CPU; stale CPU and done GPU free
    print("selftest ok")


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main("--dry-run" in sys.argv))
