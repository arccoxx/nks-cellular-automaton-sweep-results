#!/usr/bin/env python3
"""NEURO-ORCH: few-shot adaptive scheduler for idle compute (zero tokens except dives). Runs inside Work-Orchestrator (5 min).

Each tick: sample utilization (nvidia-smi + gpuq, psutil, coral status) -> state/util-samples.jsonl; read user inputs
(phone inbox, portal chat, ballots); if a resource is idle, launch the bandit's best background arm on it; log every
decision hash-chained in ledgers/orchestrator.jsonl.

Bandit: Thompson sampling over arms with a 3-level hierarchical Beta prior (global -> family -> arm, empirical Bayes,
strength KAPPA pseudo-pulls). A never-pulled arm samples from its family's posterior, so one pull of a sibling already
moves it: that is the "learns from virtually no samples" part, stated as a prior, not a promise.
Design rationale (VALUE.md, CIL E1b computer-imagine-learning 052a1a0): few-shot comes from structure in the prior, not
from the model class. A net given the true locality prior matched rule extraction; here context features tie the
family-pooled prior on replay regret and the MLP is worst (VALUE.md correction 10/15 14:30, frozen snapshots). Next lever: pool by family x resource x time since the last novel result. Rewards are value.py's
v in [0, 1] (fractional Beta update: alpha += v, beta += 1 - v). History seeds the posteriors: every past NKS GPU job
and t237 batch in value.results() is a past pull of that arm.
Neural option: a 16-unit MLP on (arm, family, hour, hours since last pull) is fit hourly against the bandit's posterior
mean on a time-ordered 70/30 split of the same history; it replaces the arm prior mean only while its held-out MSE is
>= 5% lower (state/neuro_eval.json). Otherwise it is off and the report says so.

Priority and control (Aidan): any non-test phone-inbox row, portal chat/ballot row or ballots.jsonl row in the last
USER_HOLD_MIN minutes is user work at priority 100: background CPU arms and dives hold (GPU background keeps running at gpuq
priority 0, preemptible, so gpuq preempts it for any real job). state/ORCH_PAUSE (file exists) = kill switch: no launches.
state/ORCH_PIN (text: an arm name) = run that arm whenever its resource is idle. From the phone: "orch pause",
"orch resume", "orch pin <arm>", "orch unpin". Background CPU work runs at BELOW_NORMAL priority, no window.
Dives: strategic queue (TODO-AUDIT rows + NOT MET verdicts ranked by EV/cost) -> one headless Claude dive at a time that
writes projects/dives/<id>.md + .json (never edits other files, never pushes, never touches timemachines/questions).
  python3.12 tools/neuro_orch.py [--dry-run]     one tick
  python3.12 tools/neuro_orch.py --eval          bandit vs MLP on held-out history
  python3.12 tools/neuro_orch.py --queue         print the ranked dive queue
  python3.12 tools/neuro_orch.py --run-arm ARM   (internal) run a CPU arm, record its result and reward
  python3.12 tools/neuro_orch.py --selftest
"""
import bisect
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from common import LEDGERS, STATE, WORK, append, now, read

PY = r"C:\Users\Aidan\AppData\Local\Microsoft\WindowsApps\python3.12.exe"
PLUTO_PY = r"C:\pluto\venv\Scripts\python.exe"     # pylibiio + pyadi-iio: pluto_rx switches to libiio once it is installed
GPUQ_ENV = dict(os.environ, PYTHONPATH=r"C:\src\research-engine\infra\gpu-scheduling", GPUQ_HOME=r"C:\gpuq")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
# argv: regression_all.py, out path. Atomic replace, and only on JSON, so readers never see a partial or empty file.
REGRESSION_BG = ("import os, subprocess, sys; r = subprocess.run([sys.executable, sys.argv[1], '--fast', '--json'], capture_output=True, "
                 "text=True, errors='replace', timeout=400); o = r.stdout[r.stdout.find('{'):]; t = sys.argv[2] + '.tmp'; "
                 "'{' in r.stdout and (open(t, 'w', encoding='utf-8').write(o), os.replace(t, sys.argv[2]))")
LOG = LEDGERS / "orchestrator.jsonl"
RESULTS = LEDGERS / "results.jsonl"
ST = STATE / "neuro_orch.json"
SAMPLES = STATE / "util-samples.jsonl"
EVAL = STATE / "neuro_eval.json"
PAUSE, PIN = STATE / "ORCH_PAUSE", STATE / "ORCH_PIN"
DIVES = WORK / "projects" / "dives"
KAPPA = 4.0
GPU_IDLE_UTIL, CPU_IDLE_PCT = 10, 50
USER_HOLD_MIN, DIVE_GAP_MIN, DIVES_PER_DAY, CPU_GAP_MIN = 15, 40, 8, 30   # dive gap/day cap: legacy, not applied (TD-099)
# TD-099 (bk-infra, team-lead ruling: OPERATOR-2026-10-13-0135 standing rule "Claude's own spend is uncapped"): dives are no
# longer throttled by funds. The binding limit is the rig: concurrent dives + background arms target
#   min(queue length, floor((free RAM - RAM_FLOOR_GB) / RAM_PER_DIVE_GB), DIVE_MAX)
# filled at most DIVE_BURST launches per tick (staggered start), lookup-gated, held by Aidan's input / portal p95 / pause.
# If dive logs show rate limiting (it would also hit the master session and the portal chat), the target halves.
RAM_FLOOR_GB, RAM_PER_DIVE_GB, DIVE_MAX, DIVE_BURST = 8.0, 0.5, 64, 8
LOOKUP_BUDGET = 120                                   # lookups per tick (~0.3 s each)
# Adaptive cap (master decision 10/15): start 8; +4 per hour only if the last hour had no rate/usage-limit text in any
# Claude log (dives, portal chat, master transcript), median verified value per finished dive >= 0.3 (unverified = 0) and
# no git index.lock failures in dive logs; ceiling 32; halve at once on a rate-limit sign; 4 if the master's or the
# portal chat's response latency degrades. Every ramp decision is logged with its evidence (kind dive-ramp).
DIVE_CAP0, DIVE_STEP, DIVE_CEIL, DIVE_FLOOR_DEGRADED, DIVE_MIN_V = 8, 4, 32, 4, 0.3
MASTER_FILE = WORK / "status" / "MASTER-SESSION.txt"
# API-error text only: a session that merely discusses rate limits (10/15 18:59, the master's own reply) is not a sign
# the CLI's current notice ("You've hit your weekly limit · resets 9am") matched none of these on 10-27 (0 of 24 dive logs
# that died on it); anchored to a line start or a transcript "text" value, because observer logs quote it in prose
RATE_LIMIT = re.compile(r"API Error.{0,120}(rate|429|overloaded|limit)|rate_limit_error|overloaded_error|usage limit reached|"
                        r"limit will reset|\b429 Too Many|(?:^|\n|\"text\": ?\")You've hit your [\w ]{0,20}limit", re.I)
CLAUDE = Path.home() / r"AppData\Roaming\npm\node_modules\@anthropic-ai\claude-code\bin\claude.exe"
# read-only repos only: bare 'questions' also dropped our own belief-question dives (TD-1144, TD-972, TD-954 ...)
NEVER = re.compile(r"timemachine|questions[- _]?(eos|cli)|desktop[\\/]questions|qeos|chronograph", re.I)
USER_PRIORITY, BACKGROUND_PRIORITY = 100, 0

# arm -> (family, resource). Families pool the prior.
ARMS = {
    "gpu:t247-nks": ("gpu-research", "gpu"),
    "gpu:movies-bench": ("gpu-research", "gpu"),
    "cpu:philosophy-checks": ("cpu-research", "cpu"),
    "cpu:t275-refresh": ("cpu-research", "cpu"),
    "cpu:metalearn": ("cpu-research", "cpu"),
    "cpu:t237-engine": ("cpu-research", "cpu"),
    "dive": ("dive", "cpu"),
    "tpu:coral": ("tpu", "tpu"),
    "cpu:t247-nks-cpu": ("cpu-research", "cpu"),   # NKS frontier configs on idle cores (gpu_sweep --device cpu)
    "fpga:pluto-rx": ("rf-explore", "fpga"),       # receive-only spectrum survey on the Pluto+ (tools/pluto_rx.py)
    "cpu:beliefs-queue": ("cpu-research", "cpu"),  # top runnable status/queue.json item (beliefs stage in _tick, not Thompson)
}
# Arms Thompson may not pick (reversible: delete the entry). Their CPU slot falls to the other arms; dives fill by RAM.
PAUSED_ARMS = {
    # 2026-10-24 TK-tool-accel: 53 runs/24h, mean value 0, 100% reruns (status/value/value.json saturation); it was still
    # drawn ~840x/24h only to hit launch()'s saturation skip. Its own Pluto-T237-OvernightEngine task is untouched.
    "cpu:t237-engine": "paused 2026-10-24 (TK-tool-accel): 0 value, 100% reruns",
}
CHECKS = WORK / "tools" / "checks"                # belief checks: tools/checks/<question id>.py appends a verdicts row
# CPU pool (team-lead 10/15 03:13: CPU 17% of 16 cores while one arm ran per tick): up to K_CPU slots of background work,
# RESERVED cores kept for the portal, Aidan and the master; each arm is its own lock (never two copies at once).
CORES = os.cpu_count() or 4
RESERVED = 4
K_CPU = max(1, CORES - RESERVED)
NKS_CPU_THREADS = max(1, K_CPU - 3)                 # the long arm; 3 slots stay for the short ones
SLOTS = {"cpu:t247-nks-cpu": NKS_CPU_THREADS}
NO_GAP = {"cpu:t247-nks-cpu"}                     # every run measures new configs, so no rerun gap
ADMIT_PCT, ADMIT_WINDOW_S = 85, 30   # launch only while total CPU over the last 30 s < 85% (team-lead 03:21: the explore lane,
                                     # AuditRepair, master tools and Claude workers load the CPU outside our K slots)
YIELD = STATE / "ORCH_YIELD"                      # present = background CPU jobs log what they have and exit
QUIET = STATE / "ORCH_QUIET"                    # present (< 75 min old) = a load-guarded timing check is running: CPU arms
                                                 # hold and yield (Aidan 10-18 05:24: let A2b/A3b run, no quality cut; work is
                                                 # time-shifted, not dropped: yielded sweeps log their finished seeds first)
PORTAL = "http://127.0.0.1:8787/"
PLUTO_T247 = Path(r"C:\src\pluto-t247")
try:   # selfimprove lane's arms (tools/selfimprove/loop.py; `loop` collides with art_loop, so load it under its own name)
    import importlib.util
    _spec = importlib.util.spec_from_file_location("selfimprove_loop", WORK / "tools" / "selfimprove" / "loop.py")
    selfimprove_loop = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(selfimprove_loop)
    ARMS.update(selfimprove_loop.ARMS)
except Exception:     # a broken sibling lane must not stop the orchestrator
    selfimprove_loop = None
_W = json.loads((WORK / "config" / "value_weights.json").read_text(encoding="utf-8"))
ARM_TYPE, TYPE_W, RHO_SLOTS = _W["arm_types"], _W["type_weights"], _W.get("rho_min_cpu_slots", 0.2)


def arm_type(a):
    return ARM_TYPE.get("dive" if a.startswith("dive") else a) or ("C" if a.startswith("cpu:selfimprove-") else "K")


def wreward(arm, v):
    """Bandit reward = the weighted type vector of the arm's result, scaled into [0, 1]: v * w_type / max(w).
    One result has one type, so the vector has one non-zero component (type weights: config/value_weights.json)."""
    typ = arm_type(arm)
    return round(v * TYPE_W.get(typ, 1.0) / max(TYPE_W.values()), 4)
SCHEDULE = WORK / "projects" / "buildgraph" / "SCHEDULE.json"
DAG = WORK / "projects" / "buildgraph" / "DAG.json"
VALUE_JSON = WORK / "status" / "value" / "value.json"
KAPPA_CTX, SAT_DAMP = 2.0, 0.5
FORGET_HL = (12, 24)   # half-lives (h) evaluate() tries; leverage H-A found 12 h best on MSE


def sh(args, timeout=60, **kw):
    return subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout, creationflags=NOWIN, **kw)


def load_state():
    return json.loads(ST.read_text(encoding="utf-8")) if ST.exists() else {}


def save_state(st):
    ST.write_text(json.dumps(st, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- utilization
def gpuq_status():
    r = sh([PY, "-m", "gpuq", "status", "--json"], env=GPUQ_ENV)
    return json.loads(r.stdout) if r.returncode == 0 else None


def sample(cpu_pct=None):
    """cpu_pct: a total-CPU figure the caller already measured over ADMIT_WINDOW_S (orch_events keeps a rolling one), so an
    event-triggered tick does not block 30 s re-measuring it."""
    s = {"gpu_util": None, "gpu_mem_mb": None, "gpuq_running": None, "gpuq_queued": None, "cpu_pct": cpu_pct, "tpu_busy": None,
         "pluto_up": pluto_up()}
    try:
        r = sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], timeout=20)
        u, m = r.stdout.strip().splitlines()[0].split(",")
        s["gpu_util"], s["gpu_mem_mb"] = int(u), int(m)
    except Exception:
        pass
    q = gpuq_status()
    if q:
        s["gpuq_running"] = sum(j.get("state") in ("running", "probing") for j in q["jobs"])
        s["gpuq_queued"] = sum(j.get("state") == "queued" for j in q["jobs"])
    try:
        import psutil
        if cpu_pct is None:
            s["cpu_pct"] = psutil.cpu_percent(interval=ADMIT_WINDOW_S)   # the admission window: total CPU, every process
    except ImportError:
        out = sh(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"]).stdout.strip()
        s["cpu_pct"] = float(out) if out.replace(".", "").isdigit() else None
    try:
        tpu = json.loads((WORK / "status" / "utilization.json").read_text(encoding="utf-8")).get("tpu", {})
        s["tpu_busy"] = None if "idle" not in tpu else (0 if tpu["idle"] else 1)
    except Exception:
        pass
    return s, q


def pluto_up():
    """The Pluto+ iiod port answers (alloc lane 10/15: the FPGA/SDR was never a resource here, so it idled at 0 B/s)."""
    import socket
    try:
        socket.create_connection(("192.168.2.1", 30431), timeout=1).close()
        return True
    except OSError:
        return False


def portal_ms(n=5):
    """p95 (= max of n) of n GETs to the local portal, ms; None when it does not answer."""
    import time
    import urllib.request
    xs = []
    for _ in range(n):
        t = time.perf_counter()
        try:
            urllib.request.urlopen(PORTAL, timeout=5).read(256)
        except Exception:
            return None
        xs.append((time.perf_counter() - t) * 1000)
    return round(sorted(xs)[-1], 1)


def portal_slow(cur, history):
    """Latency rising: p95 above 3x the median of the last 12 samples and +300 ms over it."""
    hist = sorted(h for h in history[-12:] if h is not None)
    if cur is None or len(hist) < 3:
        return False
    base = hist[len(hist) // 2]
    return cur > max(3 * base, base + 300)


def alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def idle_resources(s):
    gpu = s["gpuq_queued"] == 0 and (s["gpuq_running"] == 0 or (s["gpu_util"] is not None and s["gpu_util"] < GPU_IDLE_UTIL))
    cpu = s["cpu_pct"] is not None and s["cpu_pct"] < ADMIT_PCT                # measured: whole-machine load, not our slots
    return {"gpu": bool(gpu), "cpu": bool(cpu), "tpu": False, "fpga": bool(s.get("pluto_up"))}   # fpga: busy = its arm runs


# ---------------------------------------------------------------- user priority + control
def user_items(since):
    """Aidan's inputs newer than `since` (datetime): phone inbox (non-test), portal chat/ballot, ballots ledger."""
    out = []
    for r in read(STATE / "phone-inbox.jsonl"):
        if not r.get("test"):
            out.append(("phone", r))
    for r in read(STATE / "portal-chat.jsonl"):
        if r.get("event") in ("chat", "ballot"):
            out.append(("portal", r))
    for r in read(LEDGERS / "ballots.jsonl"):
        if not r.get("test"):          # /decide e2e rows
            out.append(("ballot", r))
    for r in read(LEDGERS / "decisions.jsonl"):
        if r.get("kind") == "overdue":  # tools/decisions.py: an Aidan decision past its ETA is user work too
            out.append(("decision-overdue", r))
    hold = STATE / "ORCH_HOLD"     # orch_events.py: a portal chat turn in flight has no chat row until it is answered
    if hold.exists():
        out.append(("hold", {"ts": datetime.fromtimestamp(hold.stat().st_mtime).astimezone().isoformat(), "text": ""}))
    res = []
    for src, r in out:
        try:
            t = datetime.fromisoformat(r["ts"])
        except (KeyError, ValueError, TypeError):
            continue
        t = t if t.tzinfo else t.astimezone()
        if t > since:
            res.append({"src": src, "ts": r["ts"], "text": str(r.get("text") or r.get("q") or r.get("answer", ""))[:200],
                        "id": r.get("id")})
    return res


def phone_commands(items):
    """`orch pause|resume|pin <arm>|unpin` from the phone -> control files."""
    done = []
    for it in items:
        m = re.match(r"^\s*orch\s+(pause|resume|unpin|pin\s+(\S+))\s*$", it["text"], re.I) if it["src"] == "phone" else None
        if not m:
            continue
        cmd = m.group(1).lower()
        if cmd == "pause":
            PAUSE.write_text(it["ts"], encoding="utf-8")
        elif cmd == "resume":
            PAUSE.unlink(missing_ok=True)
        elif cmd == "unpin":
            PIN.unlink(missing_ok=True)
        elif m.group(2) in ARMS:
            PIN.write_text(m.group(2), encoding="utf-8")
        done.append(cmd)
    return done


# ---------------------------------------------------------------- bandit
def kept_param(key, default):
    """A value kept by tools/selfimprove/loop.py (projects/selfimprove/params.json) after a verified win, else default."""
    try:
        return json.loads((WORK / "projects" / "selfimprove" / "params.json").read_text(encoding="utf-8")).get(key, default)
    except (OSError, ValueError):
        return default


def _pulls_fast():
    """pulls() minus history, same list: stream LOG, parse only lines containing '"kind": "reward' (position-free substring;
    relies on default json.dumps separators, which common.append uses), fold corrections through an index instead of a scan
    (TD-1191-fix: 3.81 s -> 0.45 s, 30751 pulls identical)."""
    out, at = [], defaultdict(list)   # (arm, current reward) -> ascending indices into out
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines() if LOG.exists() else []:
        if '"kind": "reward' not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "reward":
            at[(r["arm"], float(r["reward"]))].append(len(out))
            out.append((r["arm"], float(r["reward"]), r["ts"]))
        elif r.get("kind") == "reward-correction":   # replaces the latest matching reward (ledger stays append-only)
            l = at.get((r["arm"], r["supersedes_reward"]))
            if l:
                i, v = l.pop(), float(r["reward"])
                out[i] = (r["arm"], v, out[i][2])
                bisect.insort(at[(r["arm"], v)], i)
    return out


def pulls():
    """(arm, reward, t) for every resolved pull: ledger rewards + history seeded from value.results()."""
    if kept_param("neuro_orch.pulls_fast", False):
        return _pulls_fast() + [tuple(h) for h in load_state().get("history", [])]
    out = []
    for r in read(LOG):
        if r.get("kind") == "reward":
            out.append((r["arm"], float(r["reward"]), r["ts"]))
        elif r.get("kind") == "reward-correction":   # replaces the latest matching reward (ledger stays append-only)
            i = max((i for i, p in enumerate(out) if p[0] == r["arm"] and p[1] == r["supersedes_reward"]), default=None)
            if i is not None:
                out[i] = (r["arm"], float(r["reward"]), out[i][2])
    return out + [tuple(h) for h in load_state().get("history", [])]


def seed_history(st, days=7):
    """Past pulls of the arms we can attribute: every NKS GPU job and every t237 batch value.py scored before this
    orchestrator started (later ones arrive as reward rows, so nothing is counted twice)."""
    import value
    since = datetime.now().astimezone() - timedelta(days=days)
    start = datetime.fromisoformat(st.get("started") or now())
    hist = [(r["src"], r["v"], r["t"].isoformat(timespec="seconds")) for r in value.results(since) if r["src"] in ARMS and r["t"] < start]
    st["history"] = hist
    st["history_ts"] = now()
    return hist


def fam_of(a, arms=ARMS):
    return arms[a][0] if a in arms else "dive" if a.startswith("dive") else a.split(":")[0]


def context(t, prev, mean):
    """(6-hour bucket, did this arm's previous pull beat its running mean?). Known at decision time."""
    return (datetime.fromisoformat(t).hour // 6, "none" if prev is None else "hi" if prev >= mean else "lo")


def with_context(ps):
    """[(arm, r, t, ctx)] in time order; ctx uses only the arm's earlier pulls."""
    out, hist = [], defaultdict(list)
    for a, r, t in sorted(ps, key=lambda p: p[2]):
        h = hist[a]
        out.append((a, r, t, context(t, h[-1] if h else None, sum(h) / len(h) if h else 0.0)))
        h.append(r)
    return out


def ctx_now(ps, arm):
    h = [r for a, r, _ in sorted(ps, key=lambda p: p[2]) if a == arm]
    return context(now(), h[-1] if h else None, sum(h) / len(h) if h else 0.0)


def posteriors_ctx(ps, cur_ctx, arms=ARMS, prior_mean=None):
    """Contextual layer on top of the hierarchy: arm x context cell ~ Beta(KAPPA_CTX * m_arm + cell wins, ...),
    so a context never seen for an arm starts at the arm's own posterior mean."""
    base = posteriors(ps, arms, prior_mean=prior_mean)
    ca, cb = defaultdict(float), defaultdict(float)
    for a, r, _, c in with_context(ps):
        ca[(a, c)] += r; cb[(a, c)] += 1 - r
    out = {}
    for a, (al, be, n) in base.items():
        m = al / (al + be)
        c = cur_ctx.get(a) if isinstance(cur_ctx, dict) else cur_ctx
        out[a] = (KAPPA_CTX * m + ca[(a, c)], KAPPA_CTX * (1 - m) + cb[(a, c)], n)
    return out


def saturated_arms(ps, window=8, thr=-0.005):
    """Arms whose reward slope over the last `window` pulls is negative and whose last half is below the first half,
    plus sources value.py flags saturated (ROI-ACCELERATION rule 1: shift share off a flattening S-curve)."""
    out = {}
    by = defaultdict(list)
    for a, r, t in sorted(ps, key=lambda p: p[2]):
        by[a].append(r)
    for a, xs in by.items():
        last = xs[-window:]
        n = len(last)
        if n >= 4:
            mx, my = (n - 1) / 2, sum(last) / n
            slope = sum((i - mx) * (y - my) for i, y in enumerate(last)) / sum((i - mx) ** 2 for i in range(n))
            if slope < thr and sum(last[n // 2:]) / (n - n // 2) < sum(last[:n // 2]) / (n // 2):
                out[a] = "pull slope %.3f over last %d" % (slope, n)
    try:
        sat = json.loads(VALUE_JSON.read_text(encoding="utf-8")).get("saturation", {})
        for src, v in sat.items():
            if v.get("saturated") and src in ARMS:
                out.setdefault(src, "value.py: mean v %.3f vs %.3f prev 24h, %s%% reruns" % (
                    v["mean_v_24h"], v["mean_v_prev_24h"], round(100 * (v.get("rerun_share_24h") or 0))))
    except (OSError, ValueError):
        pass
    return out


def posteriors(ps, arms=ARMS, kappa=KAPPA, prior_mean=None, half_life_h=None, ref=None):
    """Hierarchical Beta: global -> family -> arm. Returns {arm: (alpha, beta, n)}. prior_mean: optional {arm: m} (MLP).
    half_life_h: forget old pulls, weight 0.5 ** (age_h / half_life_h) at time `ref` (leverage lane H-A, PREREG-2026-10-15:
    24 h half-life -12.8% held-out MSE vs no forgetting; regret gain 1 decision of 16). Used only when evaluate() picks it."""
    ga, gb = 1.0, 1.0
    fa, fb = defaultdict(float), defaultdict(float)
    aa, ab, an = defaultdict(float), defaultdict(float), defaultdict(int)
    ref = ref or datetime.now().astimezone()
    for arm, r, t in ps:
        w = 0.5 ** (max(0.0, (ref - datetime.fromisoformat(t)).total_seconds() / 3600) / half_life_h) if half_life_h else 1.0
        ga += w * r; gb += w * (1 - r)
        fa[fam_of(arm, arms)] += w * r; fb[fam_of(arm, arms)] += w * (1 - r)
        aa[arm] += w * r; ab[arm] += w * (1 - r); an[arm] += 1
    mg = ga / (ga + gb)
    out = {}
    for arm in set(arms) | set(an):
        f = fam_of(arm, arms)
        mf = (kappa * mg + fa[f]) / (kappa + fa[f] + fb[f])                    # family posterior mean, shrunk to global
        m = prior_mean.get(arm, mf) if prior_mean else mf
        out[arm] = (kappa * m + aa[arm], kappa * (1 - m) + ab[arm], an[arm])
    return out


def thompson(post, candidates, rng=random):
    draws = {a: rng.betavariate(*post[a][:2]) for a in candidates if a in post}
    return (max(draws, key=draws.get), draws) if draws else (None, {})


# ---------------------------------------------------------------- idle -> explore by value of information (alloc lane)
# projects/alloc/THEORY.md. An idle slot's opportunity cost is the best arm that could use it, not zero, so the gate is: run
# the confident leader if there is one (exploit), else the arm whose next pull is worth most as information about which arm
# is best (knowledge gradient, Frazier-Powell-Dayanik 2008; one-step optimal, a heuristic over longer horizons).
EXPLOIT_Z = 2.0


def bmean(p):
    return p[0] / (p[0] + p[1])


def bsd(p):
    n = p[0] + p[1]
    return math.sqrt(p[0] * p[1] / (n * n * (n + 1)))


def knowledge_gradient(post, cands):
    """KG_a = E[max_b mu_b after one more pull of a] - max_b mu_b, exact for a Bernoulli reward on Beta(alpha, beta):
    the pull lifts mu_a to (alpha+1)/(n+1) with prob mu_a, else drops it to alpha/(n+1). Gaussian form: sigma~ f(-|gap|/sigma~),
    i.e. the posterior variance reduction times how reachable a change of the decision is."""
    m = {a: bmean(post[a]) for a in cands}
    out = {}
    for a in cands:
        al, n = post[a][0], post[a][0] + post[a][1]
        other = max((m[b] for b in cands if b != a), default=0.0)
        out[a] = m[a] * max((al + 1) / (n + 1), other) + (1 - m[a]) * max(al / (n + 1), other) - max(m[a], other)
    return out


def leader(post, cands, z=EXPLOIT_Z):
    """The posterior-mean leader when it beats the runner-up by z posterior sd (heuristic exploit gate), else None."""
    r = sorted(cands, key=lambda a: -bmean(post[a]))
    if len(r) == 1 or (r and bmean(post[r[0]]) - z * bsd(post[r[0]]) > bmean(post[r[1]])):
        return r[0]
    return None


def voi_pick(post, cands):
    cands = [a for a in cands if a in post]
    if not cands:
        return None, {}
    lead = leader(post, cands)
    if lead:
        return lead, {lead: "exploit"}
    kg = knowledge_gradient(post, cands)
    return max(cands, key=lambda a: (kg[a], bsd(post[a]))), {a: round(v, 6) for a, v in kg.items()}


def explore_replay(ps, window_h=1, burn=0.3, seeds=10, arms=None):
    """Bandit-feedback replay (the policy learns only from the arms it picks; evaluate() lets every model see every pull,
    so information has no value there). Each window with >= 2 logged arms is one idle-slot decision; the pick earns its
    arm's observed mean that window and adds that arm's pulls to the policy's own history. Shared burn-in. Policies:
    thompson (current tick), greedy, voi (candidate: leader gate else knowledge gradient), random. Reports regret, the
    knowledge MSE (posterior mean vs the window's observed mean, before the update) and the mean posterior sd at the end."""
    ps = sorted(ps, key=lambda p: p[2])
    i0 = int(len(ps) * burn)
    t_cut = datetime.fromisoformat(ps[i0][2])
    arms = arms or {a: ARMS.get(a, (fam_of(a), "?")) for a in {a for a, _, _ in ps}}
    windows = defaultdict(list)
    for i in range(i0, len(ps)):
        windows[int((datetime.fromisoformat(ps[i][2]) - t_cut).total_seconds() // (3600 * window_h))].append(i)
    pol = {"thompson": lambda post, c, rng: thompson(post, c, rng)[0], "greedy": lambda post, c, rng: max(c, key=lambda a: bmean(post[a])),
           "voi": lambda post, c, rng: voi_pick(post, c)[0], "random": lambda post, c, rng: rng.choice(c)}
    runs = {name: [{"tr": list(ps[:i0]), "reg": 0.0, "se": 0.0, "n": 0, "rng": random.Random(k), "pulled": set()}
                   for k in range(seeds if name in ("thompson", "random") else 1)] for name in pol}
    n_dec, test_arms = 0, set()
    for w in sorted(windows):
        by = defaultdict(list)
        for i in windows[w]:
            by[ps[i][0]].append(ps[i][1])
        if len(by) < 2:
            continue
        n_dec += 1
        obs = {a: sum(v) / len(v) for a, v in by.items()}
        test_arms |= set(obs)
        cands = sorted(obs)
        for name, rs in runs.items():
            for r in rs:
                post = posteriors(r["tr"], arms=arms)
                r["se"] += sum((bmean(post[a]) - obs[a]) ** 2 for a in cands)
                r["n"] += len(cands)
                pick = pol[name](post, cands, r["rng"])
                r["reg"] += max(obs.values()) - obs[pick]
                r["pulled"].add(pick)
                r["tr"] += [ps[i] for i in windows[w] if ps[i][0] == pick]
    out = {"method": "bandit-feedback replay, %d h windows, burn-in %d%%, %d seeds for thompson/random" % (window_h, burn * 100, seeds),
           "decisions": n_dec, "policies": {}}
    avg = lambda xs: round(sum(xs) / len(xs), 5)
    for name, rs in runs.items():
        sd_end = [sum(bsd(posteriors(r["tr"], arms=arms)[a]) for a in test_arms) / max(1, len(test_arms)) for r in rs]
        out["policies"][name] = {"regret": avg([r["reg"] for r in rs]), "regret_per_decision": avg([r["reg"] / max(1, n_dec) for r in rs]),
                                 "knowledge_mse": avg([r["se"] / max(1, r["n"]) for r in rs]), "posterior_sd_end": avg(sd_end),
                                 "arms_tried": avg([len(r["pulled"]) for r in rs])}
    P = out["policies"]
    out["voi_wins"] = bool(n_dec and P["voi"]["regret"] < P["thompson"]["regret"])
    return out


def explore_on():
    """Production gate: the idle-explore rule runs only while the last live evaluate() found it beat Thompson on replay."""
    try:
        return bool(json.loads(EVAL.read_text(encoding="utf-8")).get("use_explore"))
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- strategic dive queue
SECTION_W = {"1.": 0.8, "2.": 0.9, "3.": 0.3, "4.": 1.0, "5.": 0.7, "6.": 1.0, "7.": 0.6}
STATUS_EV = {"NOT MET": 1.0, "PARTIAL": 0.8, "NOT STARTED": 0.6, "UNTRIAGED": 0.5, "BLOCKED": 0.4, "open": 0.7,
             "open escalation": 1.0, "not done": 0.7, "not fixed": 0.8}
STATUS_COST = {"PARTIAL": 1.0, "NOT MET": 1.5, "UNTRIAGED": 1.5, "NOT STARTED": 2.0, "BLOCKED": 3.0}


DIVE_RESOURCES = ("CPU", "GPU", "network")   # a dive is CPU research; GPU/network items get a plan, TPU waits on N-06
STAGE_AFTER_H, STAGE_MAX = 6, 3
FIX_MAX = 4   # TD-1137: fix chains pay off only to depth ~3 (75-77% confirm vs 69% fresh); fix8+ recovered 0.00
              # graded value across 21 dives (net-negative on opportunity cost). Park an item after FIX_MAX fixes.


def _jload(p):
    """utf-8, else cp1252 (audit-repair 11-01: an agent's `python3.12 -c open(..., 'w')` wrote '±' as cp1252, so
    TD-1156-s3.observer.json read as 'observer pending' and parked the item 43 h; 5 of 9634 dive files)."""
    b = p.read_bytes()
    try:
        return json.loads(b.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(b.decode("cp1252"))


def dive_history(base):
    """{stem: (json dict, observer dict or None, mtime)} for every dive of an item: base, base-fix, base-fix2..., base-s2..."""
    out = {}
    for f in DIVES.glob("%s*.json" % base) if DIVES.exists() else []:
        stem = f.stem
        if stem.endswith(".observer") or not re.fullmatch(re.escape(base) + r"(-fix\d*|-s\d+)?", stem):
            continue
        try:
            d = _jload(f)
        except ValueError:
            d = {}
        o = DIVES / (stem + ".observer.json")
        try:
            obs = _jload(o) if o.exists() else None
        except ValueError:
            obs = None
        out[stem] = (d, obs, f.stat().st_mtime)
    return out


def next_stage(base, hist, now_ts):
    """The follow-up dive an already-dived item needs, or None (stacked S-curves, 10/16 root cause: the one-shot frontier
    of 363 items was exhausted by 18:00 10/15 and the fill launched 0 dives for 15 h at target 20-28):
      refuted claims (observer wrong list) and no correction yet -> <base>-fix[n]: correct the dive with the observer's list
      latest dive confirmed, older than STAGE_AFTER_H, stage < STAGE_MAX -> <base>-s<k+1>: take its proposal one verified step further
    A dive still waiting for its observer, or a fix still unobserved, yields None."""
    if not hist:
        return None
    latest = max(hist, key=lambda k: hist[k][2])
    d, obs, mt = hist[latest]
    if obs is None:
        return None
    if obs.get("wrong"):
        n = sum(1 for k in hist if "-fix" in k)
        if n >= FIX_MAX:               # TD-1137: stop net-negative deep fixing; park the item (no more -fix dives)
            return None
        return {"id": "%s-fix%s" % (base, n + 1 if n else ""), "kind": "fix", "prev": latest,
                "context": "CORRECTION of dive %s. The independent observer refuted these claims: %s. Re-check each one, fix the "
                           "dive's finding and proposal, and verify again." % (latest, json.dumps(obs.get("wrong"))[:1500])}
    stage = max([int(k.rsplit("-s", 1)[1]) for k in hist if re.search(r"-s\d+$", k)] or [1])
    if stage < STAGE_MAX and now_ts - mt > STAGE_AFTER_H * 3600 and (d.get("proposal") or d.get("finding")):
        return {"id": "%s-s%d" % (base, stage + 1), "kind": "stage", "prev": latest,
                "context": "STAGE %d. Dive %s (observer-confirmed) found: %s Proposed next step: %s Take exactly that step one "
                           "verified increment further (run its check; write the next patch/proposal), or show why it is wrong."
                           % (stage + 1, latest, str(d.get("finding"))[:600], str(d.get("proposal"))[:600])}
    return None


def schedule_queue():
    """buildgraph's arm queue: Claude-owned CPU/GPU/network items of SCHEDULE.json whose deps are all closed (DAG.json
    `closed`). Never-dived items first in (wave, priority) order, then corrections of dives the observer refuted, then the
    next stage of confirmed dives. None if the schedule is missing (then dive_queue() ranks TODO-AUDIT itself)."""
    import time
    try:
        sch = json.loads(SCHEDULE.read_text(encoding="utf-8"))
        closed = set(json.loads(DAG.read_text(encoding="utf-8")).get("closed", {}))
    except (OSError, ValueError):
        return None
    # in flight = in_flight(): a .log < 2 h old with no .json, per next dive id. (audit-repair 10-30, was: ANY artifact of
    # the item modified in the last 2 h, so an observed dive's -fix waited 2 h idle: TD-1147..1149 observed 05:38-05:46,
    # dive-queue-starved from 05:44. Before that: any id NAMED in a commit message in the last 12 h — far too broad: naming an id in a 'fix' or
    # 'lesson' commit re-excluded it and starved the lane. The a608914b4 trap; LESSON 10-20; fix TK-dive-refill.)
    out, nt = [], time.time()
    for w in sch.get("waves", []):
        for i in w.get("items", []):
            if (i.get("owner") != "Claude" or i.get("resource") not in DIVE_RESOURCES or i["id"] in closed
                    or i["id"].startswith("N-") or not all(d in closed for d in i.get("deps", []))
                    or NEVER.search(i.get("title", "") + i.get("repo", ""))):
                continue
            row = {"id": i["id"], "base": i["id"], "item": i["title"], "status": "wave %s" % w.get("wave"), "owner": i["owner"],
                   "evidence": "projects/buildgraph/SCHEDULE.json", "sources": i.get("source", ""), "score": i.get("value", 0),
                   "wave": w.get("wave"), "priority": i.get("priority", 99), "stage": 1, "context": "",
                   "resource": i.get("resource")}
            hist = dive_history(i["id"])
            if hist:
                nxt = next_stage(i["id"], hist, nt)
                if not nxt or in_flight(nxt["id"], nt):
                    continue
                row.update(id=nxt["id"], context=nxt["context"], stage=2 if nxt["kind"] == "fix" else 3)
            elif in_flight(i["id"], nt):
                continue
            elif i.get("resource") != "CPU":
                row["context"] = ("This item runs on %s; a dive cannot use it. Produce the plan: the exact job (gpuq submit "
                                  "command or network fetch), its inputs, the measurable pass criterion, and any CPU-side "
                                  "precheck you can run now." % i["resource"])
            out.append(row)
    # audit-repair 10-21: NOT MET spec verdicts as the last stage. Only dive_queue's no-SCHEDULE fallback offered them, so
    # with SCHEDULE.json present no V- dive ever ran (0 of 11958) while the frontier sat empty (dive-queue-starved, 4% util).
    out += [{"wave": 99, "priority": 99, "context": "", **v, "stage": 4} for v in verdict_items()]
    # TK-tool-accel 10-24: third starvation (10-19, 10-23, 10-24). Not the commit-mention trap (gone since 10-20): the
    # SCHEDULE frontier is finite — 536 items at STAGE_MAX, 16 parked at FIX_MAX, the 24 fresh ones all NEVER-gated, 0
    # NOT MET verdicts. Open research/agi-llm requests are regenerated every tick as a standing source.
    out += [{"wave": 98, "priority": 99, "context": "", "stage": 1, **r} for r in register_items()]
    return sorted(out, key=lambda r: (r["stage"], r["wave"], r["priority"]))


def verdict_items():
    """One dive per NOT MET spec item (latest verdict per (spec, item)); once dived, its next_stage() (fix of refuted claims /
    next stage of a confirmed dive) like schedule items. audit-repair 10-21: a one-shot V- dive starved the queue again
    1 h after 1d7bc249, with 13 of 16 V- dives observer-refuted and never corrected."""
    latest, nt = {}, time.time()
    for r in read(LEDGERS / "verdicts.jsonl"):
        if "verdict" in r:
            latest[(r["spec"], r["item"])] = r
    out = {}
    for (spec, item), r in latest.items():
        vid = "V-" + Path(spec).stem + "-" + item
        if r["verdict"] == "MET" or NEVER.search(r.get("note", "")):
            continue
        row = {"id": vid, "base": vid, "item": f"{spec} {item}: {r.get('note', '')}"[:300],
               "status": "NOT MET", "owner": "claude-code", "evidence": "ledgers/verdicts.jsonl", "sources": spec,
               "score": round(STATUS_EV["NOT MET"] * 0.9 * (1 + math.log1p(1)) / STATUS_COST["NOT MET"], 4)}
        hist = dive_history(vid)
        if hist:
            nxt = next_stage(vid, hist, nt)
            if not nxt or in_flight(nxt["id"], nt):
                continue
            row.update(id=nxt["id"], context=nxt["context"])
        out[vid] = row
    return list(out.values())


def in_flight(iid, nt):
    """A .log younger than 2 h and no .json = running or just died (audit-repair 10-27: this held only for never-dived ids,
    so a staged/fix id whose dive exited without output, e.g. on the weekly limit, was relaunched every tick)."""
    log = DIVES / (iid + ".log")
    return log.exists() and not (DIVES / (iid + ".json")).exists() and nt - log.stat().st_mtime < 7200


REGISTER = WORK / "requests" / "REGISTER.jsonl"
REGISTER_THEMES, REGISTER_OPEN = ("research", "agi-llm"), ("missing", "partial")


def register_items(path=None, nt=None):
    """One dive per open request (latest row per id: theme research/agi-llm, status missing/partial), id RQ-<id>.
    Artifact-based: done only when projects/dives/RQ-<id>.json exists (then next_stage's fix/stage follow-ups); a .log
    with no .json yet = in flight. Nothing about commits."""
    nt, latest = nt or time.time(), {}
    for r in read(path or REGISTER):
        latest.setdefault(r.get("id"), {}).update({k: v for k, v in r.items() if v is not None})
    out = []
    for rid, r in latest.items():
        if (not rid or r.get("theme") not in REGISTER_THEMES or r.get("status") not in REGISTER_OPEN
                or NEVER.search(r.get("text", ""))):
            continue
        vid = "RQ-" + rid
        row = {"id": vid, "base": vid, "item": r.get("text", "")[:300], "status": r["status"], "owner": "Claude",
               "evidence": r.get("evidence") or "none", "sources": r.get("source", ""), "resource": "CPU",
               "score": round(STATUS_EV.get("NOT STARTED" if r["status"] == "missing" else "PARTIAL", 0.5)
                              / STATUS_COST["NOT STARTED" if r["status"] == "missing" else "PARTIAL"], 4)}
        hist = dive_history(vid)
        if hist:
            nxt = next_stage(vid, hist, nt)
            if not nxt or in_flight(nxt["id"], nt):
                continue
            row.update(id=nxt["id"], context=nxt["context"])
        elif in_flight(vid, nt):
            continue
        out.append(row)
    return out


def dive_queue():
    """SCHEDULE.json (buildgraph) when present; else rank incomplete items by EV / cost. EV = status weight x area weight x (1 + ln(1 + #sources)) x escalation boost;
    cost = status cost x 3 for hardware. Items owned by / waiting on Aidan, or touching timemachines/questions, are skipped."""
    q = schedule_queue()
    if q is not None:
        return q
    esc = {r["topic"] for r in read(LEDGERS / "escalations.jsonl") if r.get("state") == "open"}
    done = {p.stem for p in DIVES.glob("*.json")} if DIVES.exists() else set()
    items, sec = [], "?"
    audit = WORK / "projects" / "TODO-AUDIT-2026-10-14.md"
    for line in audit.read_text(encoding="utf-8").splitlines() if audit.exists() else []:
        m = re.match(r"^## (\d\.)", line)
        if m:
            sec = m.group(1)
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) != 6 or not re.match(r"^[A-Za-z]+-?\d", c[0]) or c[0] == "id":
            continue
        iid, item, owner, status, evidence, sources = c
        if NEVER.search(item + owner) or re.search(r"aidan", owner + status, re.I) or "ballot" in status or "closed" in status:
            continue
        ev = STATUS_EV.get(status, 0.5) * SECTION_W.get(sec, 0.6) * (1 + math.log1p(sources.count(",") + 1))
        ev *= 1.5 if any(t.replace("-", " ") in item.lower() for t in esc) else 1.0
        cost = STATUS_COST.get(status, 1.5) * (3 if sec == "3." else 1)
        items.append({"id": iid, "item": item, "status": status, "owner": owner, "evidence": evidence, "sources": sources,
                      "score": round(ev / cost, 4)})
    items += verdict_items()
    return sorted((i for i in items if i["id"] not in done), key=lambda i: -i["score"])


DIVE_PROMPT = """Background dive (neuro_orch.py, priority 0, preemptible by Aidan's work). Item {id} from {src}:
  {item}
  status: {status}; owner: {owner}; last evidence: {evidence}; sources: {sources}
{context}
Goal: move this item forward with the smallest VERIFIED step. Read the cited sources in C:\\src\\work first.
Output, both required, nothing else written anywhere:
  projects/dives/{id}.md   - what the item asks, what exists (paths, commits), the gap, and ONE concrete next step or a
                             small fix written as a patch/proposal (do not apply it), with the command that verifies it.
  projects/dives/{id}.json - {{"id": "{id}", "verified": true|false, "check": "<command you ran or null>",
                              "check_output": "<last lines>", "finding": "<one sentence>", "proposal": "<one sentence>",
                              "value_basis": "<why this matters>"}}
"verified": true only if you actually ran a check (python3.12 ...) and quote its output. Hard rules: never edit files outside
projects/dives/, never commit or push, never touch timemachines or questions repos, no network writes, no emails.
This is one headless run: it ends at your final reply and anything still running in the background dies unwritten, so run
every command in the foreground (Bash timeout <= 600000 ms); if the full job needs longer, run the subset that fits, write
both outputs, and name the rest as the next step. (audit-repair 10-31: TD-1186 backgrounded a 30-min script and exited.)
Hypotheses stay hypotheses. Be brief."""


def n_dives(running):
    return sum(a.startswith("dive:") for a in running)


def dive_target(queue_len, free_gb):
    return max(0, min(queue_len, int((free_gb - RAM_FLOOR_GB) / RAM_PER_DIVE_GB), DIVE_MAX))


def master_latency(hours=1, base_hours=6):
    """Median seconds from each of Aidan's prompts to the master session's first reply: last `hours` vs the `base_hours`
    before. Reads the pinned master transcript (status/MASTER-SESSION.txt)."""
    try:
        sid = MASTER_FILE.read_text(encoding="utf-8-sig").split()[0]
        f = next((Path.home() / ".claude" / "projects").glob("*/%s.jsonl" % sid))
    except (OSError, StopIteration, IndexError):
        return None, None, []
    raw = f.read_bytes()[-20_000_000:].decode("utf-8", errors="replace").splitlines()
    lat, errs, pending = [], [], None
    for line in raw:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        t = r.get("timestamp")
        if not t:
            continue
        msg = r.get("message") or {}
        if r.get("type") == "user" and isinstance(msg.get("content"), str):
            pending = t                                   # a human prompt (tool results arrive as lists)
        elif r.get("type") == "assistant" and pending:
            a = datetime.fromisoformat(pending.replace("Z", "+00:00"))
            b = datetime.fromisoformat(t.replace("Z", "+00:00"))
            lat.append((b, (b - a).total_seconds()))
            pending = None
        if (r.get("isApiErrorMessage") or r.get("error") or r.get("type") == "system") and RATE_LIMIT.search(line[:3000]):
            errs.append(t)
    nowu = datetime.now().astimezone()
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    last = [x for b, x in lat if nowu - b < timedelta(hours=hours)]
    base = [x for b, x in lat if timedelta(hours=hours) <= nowu - b < timedelta(hours=hours + base_hours)]
    recent_errs = [e for e in errs if nowu - datetime.fromisoformat(e.replace("Z", "+00:00")) < timedelta(hours=hours)]
    return med(last), med(base), recent_errs


def claude_health(hours=1):
    """Evidence for the dive ramp: rate-limit text (dives, portal chat, master), master and portal latency, index.lock
    failures in dive logs, and the verified value of dives finished in the window."""
    nowt = datetime.now().astimezone()
    cut = nowt - timedelta(hours=hours)
    ev = {"rate_limit_dive_logs": rate_limited(60 * hours)}
    portal = [r for r in read(STATE / "portal-chat.jsonl") if r.get("ts") and datetime.fromisoformat(r["ts"]) > cut]
    ev["portal_chat_errors"] = sum(r.get("event") == "chat_error" for r in portal)
    ev["rate_limit_portal"] = sum(r.get("event") == "chat_error" and bool(RATE_LIMIT.search(json.dumps(r))) for r in portal)
    m_last, m_base, m_err = master_latency(hours)
    ev.update({"master_latency_s": m_last, "master_latency_base_s": m_base, "rate_limit_master": len(m_err)})
    ev["master_degraded"] = bool(m_last and m_base and m_last > max(60.0, 3 * m_base))
    ev["portal_degraded"] = ev["portal_chat_errors"] > 0
    locks = []
    import time
    for f in DIVES.glob("*.log") if DIVES.exists() else []:
        try:
            if f.stat().st_mtime > time.time() - 3600 * hours and "index.lock" in f.read_text(encoding="utf-8", errors="replace"):
                locks.append(f.stem)
        except OSError:
            continue
    ev["index_lock_logs"] = locks
    last = {}
    for r in read(RESULTS):              # a later row with the same id (observer correction) supersedes
        if str(r.get("id", "")).startswith("dive:"):
            last[r["id"]] = r
    first = {}
    for r in read(RESULTS):
        if str(r.get("id", "")).startswith("dive:"):
            first.setdefault(r["id"], r["ts"])
    fin = [i for i in last if datetime.fromisoformat(first[i]) > cut]
    # observed value only (master decision): a dive counts once the observer has scored it (observe_sync applied the verdict)
    vs = [float(last[i].get("value") or 0) for i in fin if (DIVES / ("%s.observer.json" % i[5:])).exists()]
    ev["dives_awaiting_observer"] = len(fin) - len(vs)
    ev["dives_observed"] = len(vs)
    ev["dive_v_median"] = sorted(vs)[len(vs) // 2] if vs else None
    ev["rate_limit_any"] = bool(ev["rate_limit_dive_logs"] or ev["rate_limit_portal"] or ev["rate_limit_master"])
    return ev


def ramp(st, ev, nowt=None):
    """Adaptive dive cap. Returns (cap, decision or None); every change or hourly evaluation is a decision."""
    nowt = nowt or datetime.now().astimezone()
    cap = st.get("dive_cap", DIVE_CAP0)
    if ev["rate_limit_any"]:
        new, why = max(1, cap // 2), "halve: rate/usage-limit sign"
    elif ev["master_degraded"] or ev["portal_degraded"]:
        new, why = min(cap, DIVE_FLOOR_DEGRADED), "drop to %d: Aidan-facing latency degraded" % DIVE_FLOOR_DEGRADED
    elif not st.get("dive_cap_ts") or nowt - datetime.fromisoformat(st["dive_cap_ts"]) >= timedelta(hours=1):
        ok = (ev["dive_v_median"] is not None and ev["dive_v_median"] >= DIVE_MIN_V and not ev["index_lock_logs"])
        new = min(DIVE_CEIL, cap + DIVE_STEP) if ok and st.get("dive_cap_ts") else cap
        why = ("raise +%d: clean hour" % DIVE_STEP if new > cap else
               "hold: first hour" if not st.get("dive_cap_ts") else
               "hold: %s" % ("median dive v %s < %.1f" % (ev["dive_v_median"], DIVE_MIN_V) if not ok and not ev["index_lock_logs"]
                             else "index.lock in dive logs" if ev["index_lock_logs"] else "at ceiling"))
        st["dive_cap_ts"] = nowt.isoformat(timespec="seconds")
    else:
        return cap, None
    if new != cap or why.startswith(("hold", "raise")):
        st["dive_cap"] = new
        return new, {"kind": "dive-ramp", "from": cap, "to": new, "why": why, "evidence": ev}
    return cap, None


def _log_tail(t):
    """claude -p --output-format json ends with one {"type":"result",...} line (stderr may precede it): search its decoded result."""
    for line in reversed(t.strip().splitlines()[-5:]):
        if line.lstrip().startswith("{"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("type") == "result":
                return "\n" + str(r.get("result") or "")[-4000:]
    return t[-4000:]


def rate_limited(minutes=30):
    """Dive logs written in the last `minutes` that mention rate limiting."""
    import time
    cut = time.time() - minutes * 60
    hits = []
    for f in DIVES.glob("*.log") if DIVES.exists() else []:
        try:
            if f.stat().st_mtime > cut and RATE_LIMIT.search(_log_tail(f.read_text(encoding="utf-8", errors="replace"))):
                hits.append(f.stem)
        except OSError:
            continue
    return hits


def quiet_running():
    """A load-guarded check is past its quiet gate and running (QUIET tagged "run", < 75 min old)."""
    try:
        return time.time() - QUIET.stat().st_mtime < 75 * 60 and QUIET.read_text(encoding="utf-8").startswith("run")
    except OSError:
        return False


def launchable(queue, cache, running):
    """Queue items a dive could still start: not lookup-cached done/claimed, not already running. 10/17-18: all 60 items were
    cached done, nothing launched, yet dive_top showed TD-076/448/041 and opportunity.py counted 161.8 idle agent-h on 10/17."""
    return [i for i in queue if i["id"] not in cache and "dive:" + i["id"] not in running]


def next_dive(queue, exclude, cache, budget, window=30):
    """First queue item not excluded, not cached done/claimed, and not rated done/claimed by lookup now. Scans window by
    window until an item passes, the queue ends or budget[0] lookups are spent. Mutates exclude, cache and budget."""
    skipped = []
    while budget[0] > 0:
        rest = [i for i in queue if i["id"] not in exclude and i["id"] not in cache]
        if not rest:
            return None, skipped
        item, sk = vetted(rest, max_lookups=min(window, budget[0]))
        budget[0] -= len(sk) + (1 if item else 0)
        skipped += sk
        exclude |= {i for i, _ in sk}
        cache.update({i: [pr, now()] for i, pr in sk})
        if item:
            exclude.add(item["id"])
            return item, skipped
        if not sk:
            return None, skipped
    return None, skipped


# --- recommender SHADOW (TD-1121): run the lane-bandit live on every real dive pick, log it next to the scheduler's
#     pick; reward is joined later from <id>.observer.json. Shadow-only — a failure here must never affect scheduling. ---
SHADOW = LEDGERS / "recommender-shadow.jsonl"
_REC = {"obj": None}                               # module-cached warmed Recommender; reset to None re-warms it


def _dive_lane(i):
    """The lane the TD-1121 bandit's arms are over, derived from a dive id (base / fix / stage / verdict)."""
    return ("verdict" if i.startswith("V-") else "fix" if re.search(r"-fix\d*$", i)
            else "stage" if re.search(r"-s\d+$", i) else "base")


def shadow_recommend(item_id):
    """Log the recommender's lane pick beside the scheduler's actual pick for this dive (reward left null, joined
    later by recommender_reconcile). The recommender is warmed once per process from already-resolved shadow rows, so
    its posterior learns live. Never raises into the caller — the real scheduler is unaffected if anything here fails."""
    try:
        import numpy as np
        from recommender import Recommender, Arm
        if _REC["obj"] is None:
            rec = Recommender(arms=[Arm(l) for l in ("base", "fix", "stage", "verdict")])
            for r in _shadow_rows():                                      # warm on resolved rows where the pick matched
                if r.get("reward") is not None and r.get("rec_pick") == r.get("sched_lane"):
                    rec.record({"chosen": r["rec_pick"], "bucket": "dive", "problem": r["id"],
                                "scored": r.get("scored", [])}, r["reward"], log=False)
            _REC["obj"] = rec
        p = _REC["obj"].recommend(item_id, {"type": "dive"}, np.random.default_rng())
        append(SHADOW, {"ts": now(), "id": item_id, "sched_lane": _dive_lane(item_id), "rec_pick": p["chosen"],
                        "match": p["chosen"] == _dive_lane(item_id), "scored": p["scored"], "reward": None})
    except Exception:                                                     # noqa: BLE001 -- shadow must never break dives
        pass


def _shadow_rows():
    """Shadow pick rows with rewards joined from later {"kind": "shadow-reward"} rows. Append-only: filling the reward
    by rewriting a hashed row in place broke the chain (verify.py broken_chains, 2026-10-21)."""
    rows, rew = [], {}
    for r in read(SHADOW):
        if r.get("kind") == "shadow-reward":
            rew[r["id"]] = r["reward"]
        else:
            rows.append(dict(r))
    for r in rows:
        if r.get("reward") is None and r["id"] in rew:
            r["reward"] = rew[r["id"]]
    return rows


def recommender_reconcile():
    """Fill null rewards in the shadow ledger from <id>.observer.json (reward = dive W x [verdict==confirmed]); then
    drop the cached recommender so the next shadow pick re-warms on the new rewards. Returns counts + realized lift."""
    import numpy as np
    rows = _shadow_rows()
    D = WORK / "projects" / "dives"
    filled = 0
    for r in rows:
        if r.get("reward") is not None:
            continue
        ob, dj = D / ("%s.observer.json" % r["id"]), D / ("%s.json" % r["id"])
        if not (ob.exists() and dj.exists()):
            continue
        try:
            v = json.loads(ob.read_text(encoding="utf-8")).get("verdict")
            d = json.loads(dj.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if v is None:
            continue
        w = 1.0 if d.get("verified") and d.get("check_output") else 0.0
        r["reward"] = round(w * (v == "confirmed"), 4)
        append(SHADOW, {"kind": "shadow-reward", "id": r["id"], "reward": r["reward"]})
        filled += 1
    if filled:
        _REC["obj"] = None
    res = [r for r in rows if r.get("reward") is not None]
    matched = [r["reward"] for r in res if r.get("match")]
    sched = [r["reward"] for r in res]
    return {"rows": len(rows), "resolved": len(res), "filled": filled,
            "scheduler_W": round(float(np.mean(sched)), 4) if sched else None,
            "recommender_W_on_matches": round(float(np.mean(matched)), 4) if matched else None,
            "matched_rounds": len(matched)}


def vetted(queue, max_lookups=10):
    """First queue item tools/lookup.py does not rate "done" (DAG closed, MET REBOOT verdict, CLAIMS done) or "claimed"
    (a CLAIMS row in the last 12 h). bk-infra 10/15: the queue still offered REBOOT items MET the night before (B2/C2/D2/D3/H1),
    and the TD-033 dive spent a Claude run rediscovering that. ~0.3 s per lookup, so only the head of the queue is checked."""
    import lookup
    skipped = []
    for item in queue[:max_lookups]:
        prior = lookup.lookup(item.get("base", item["id"])).get("prior")
        if prior in ("done", "claimed"):
            skipped.append([item["id"], prior])
            continue
        return item, skipped
    return None, skipped


def launch_dive(item, dry):
    if dry or not CLAUDE.exists():
        return {"dry" if dry else "error": "claude.exe missing" if not dry else True}
    DIVES.mkdir(parents=True, exist_ok=True)
    prompt = DIVE_PROMPT.format(src="ledgers/verdicts.jsonl" if item["id"].startswith("V-") else "requests/REGISTER.jsonl"
                                if item["id"].startswith("RQ-") else "projects/TODO-AUDIT-2026-10-14.md",
                                **{"context": "", **item})
    log = open(DIVES / f"{item['id']}.log", "w", encoding="utf-8")
    p = subprocess.Popen([str(CLAUDE), "-p", prompt, "--max-turns", "40", "--allowedTools", "Read", "Grep", "Glob",
                          "Edit(projects/dives/**)", "Bash(python3.12:*)", "Bash(git log:*)",
                          "Bash(git show:*)", "Bash(git status:*)", "--disallowedTools", "Bash(git push:*)", "Bash(git commit:*)",
                          "Bash(rm:*)", "mcp__questions-eos", "Bash(find /:*)"],   # see observe_dive.launch
                         cwd=str(WORK), stdout=log, stderr=subprocess.STDOUT, creationflags=NOWIN | BELOW,
                         env=dict(os.environ, PYTHONUTF8="1"))   # the dive's python writes utf-8 (see _jload)
    return {"pid": p.pid}


OBS_BURST, OBS_MAX = 4, 8


def observed_factor(obs):
    """Master decision 10/15: dive value x (confirmed claims / checked claims), and 0 while any claim is refuted (until a
    corrected dive is re-observed). No claims checked = nothing verified = 0."""
    checked, wrong = int(obs.get("checked") or 0), len(obs.get("wrong") or [])
    if wrong or checked <= 0:
        return 0.0
    return (checked - wrong) / checked


def observe_sync(st, pending_items):
    """Apply observer verdicts to dive values (superseding results row + reward-correction) and launch the observer for
    finished dives that have none. Base value = the dive's first (pre-observer) results row. Returns the changes made."""
    import value
    first, last = {}, {}
    for r in read(RESULTS):
        if str(r.get("id", "")).startswith("dive:"):
            first.setdefault(r["id"], r)
            last[r["id"]] = r
    changes = []
    # TD-1167/1170-fix: tracked-but-missing = vanished outside git (10-21: 10 relaunched, 7 committed verdicts overwritten)
    # -> don't regrade; a staged/committed `git rm` is untracked, so that still relaunches
    tracked = set(subprocess.run(["git", "ls-files", "projects/dives/*.observer.json"], cwd=str(WORK),
                                 capture_output=True, text=True).stdout.split())
    # TD-1188: a dive whose pending entry was lost has no dive: row, so it was never observed and next_stage parked its
    # base (10-27: 5 RQ fix/stage dives). Launch-only: no base value to correct (r0 None).
    first.update({"dive:" + f.stem: None for f in DIVES.glob("*.json") if "." not in f.stem and "dive:" + f.stem not in first})
    for rid, r0 in first.items():
        iid = rid[5:]
        obs_f = DIVES / f"{iid}.observer.json"
        if not obs_f.exists():
            if f"projects/dives/{iid}.observer.json" in tracked:
                changes.append({"item": iid, "observer": "missing-tracked"})   # `git rm` it to force a regrade, `git checkout` to restore
                continue
            # ponytail: at most OBS_BURST new observers per tick and OBS_MAX alive (10/15 15:2x the first sync launched 27 at once)
            alive_obs = sum(1 for p in st.get("pending", []) if p.get("arm") == "observe" and alive(p.get("pid", -1)))
            if (iid not in pending_items and (DIVES / f"{iid}.json").exists()
                    and sum(c.get("observer") == "launched" for c in changes) < OBS_BURST and alive_obs < OBS_MAX):
                st.setdefault("pending", []).append({"arm": "observe", "ts": now(), "item": iid, **launch_observer(iid)})
                changes.append({"item": iid, "observer": "launched"})
            continue
        try:
            obs = json.loads(obs_f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if r0 is None:
            continue
        f = observed_factor(obs)
        target = round(float(r0.get("value") or 0) * f, 4)
        cur = float(last[rid].get("value") or 0)
        if abs(cur - target) > 1e-9:
            append(RESULTS, {"lane": "orchestrator", "id": rid, "W": r0.get("W"), "N": r0.get("N"), "D": r0.get("D"), "R": r0.get("R"),
                             "value": target, "observed_factor": round(f, 4), "observer_verdict": obs.get("verdict"),
                             "what": "observer %s: %s/%s claims confirmed" % (obs.get("verdict"), int(obs.get("checked") or 0) - len(obs.get("wrong") or []),
                                                                         obs.get("checked")),
                             "basis": "observed value = value.py value %s x confirmed/checked, 0 while any claim is refuted "
                                      "(projects/dives/%s.observer.json); supersedes earlier rows with this id" % (r0.get("value"), iid)})
            append(LOG, {"kind": "reward-correction", "arm": rid, "reward": wreward("dive", target),
                         "supersedes_reward": wreward("dive", cur), "why": "observer %s, factor %.3f" % (obs.get("verdict"), f)})
            changes.append({"item": iid, "verdict": obs.get("verdict"), "factor": round(f, 4), "value": [cur, target]})
    return changes


OBSERVER_SCALE = {"confirmed": 1.0, "partly-wrong": 0.0, "wrong": 0.0}   # superseded by observed_factor; kept for readers


def launch_observer(iid):
    """tools/observe_dive.py (bk-infra, TD-114): read-only headless Claude, writes projects/dives/<id>.observer.json."""
    if not (WORK / "tools" / "observe_dive.py").exists():
        return {"skip": "observe_dive.py missing"}
    pr = subprocess.Popen([PY, str(WORK / "tools" / "observe_dive.py"), iid], cwd=str(WORK), creationflags=NOWIN | BELOW,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"pid": pr.pid}


def dive_reward(iid):
    """W = verified check (1) / note only (0.5) / nothing (0); N = 1 (new item); R = 1 for NOT MET verdicts and escalations."""
    j = DIVES / f"{iid}.json"
    if not j.exists():
        return None
    try:
        d = json.loads(j.read_text(encoding="utf-8"))
    except ValueError:
        d = {}
    W = 1.0 if d.get("verified") and d.get("check_output") else 0.0   # master 10/15: unverified dive output counts 0
    R = 1.0 if iid.startswith("V-") else 0.0
    return W, R, d


# ---------------------------------------------------------------- arms
def run_cpu_arm(arm):
    """Runs in a BELOW_NORMAL child. Returns (W, N, D, R, what)."""
    sys.path.insert(0, str(WORK / "tools"))
    st_key = "arm_memo:" + arm
    memo = load_state().get(st_key)
    if arm == "cpu:philosophy-checks":
        d = WORK / "projects" / "philosophy" / "checks"
        want = {}
        for blk in (d / "OUTPUTS.txt").read_text(encoding="utf-8").split("### ")[1:]:
            name, _, body = blk.partition("\n")
            want[name.strip()] = body.strip()
        strip = lambda s: re.sub(r"\d+\.\d+s\b|\d+(\.\d+)? ?(ms|s)\b|time ratio [\d.]+x", "<t>", s)   # wall-clock noise (c02: 4.8x vs 5.1x)
        ok, n = 0, 0
        for f in sorted(d.glob("c*.py")):
            n += 1
            r = sh([PY, f.name], timeout=300, cwd=str(d))
            got = (r.stdout.strip() + "\nexit=%d" % r.returncode).strip()
            ok += r.returncode == 0 and (f.name not in want or strip(got) == strip(want[f.name]))
        h = hashlib.sha256("".join(sorted(p.read_text(encoding="utf-8") for p in d.glob("c*.py"))).encode()).hexdigest()
        # novel only when the checks changed since the last verification; the first run replicates OUTPUTS.txt
        return ok / max(n, 1), 0.0 if memo in (h, None) else 1.0, 0.0, 0.0, f"{ok}/{n} checks reproduce OUTPUTS.txt", h
    if arm == "cpu:t275-refresh":
        import t275_refresh
        r = t275_refresh.refresh()
        changed = bool(r["gpu_findings_changed"] or r["pluto_changed"] or r["requests_added"])
        return 1.0, 1.0 if changed else 0.0, 1.0 if r["requests_added"] else 0.0, 0.0, \
            f"gpu_findings_changed={r['gpu_findings_changed']} pluto_changed={r['pluto_changed']} transfers={len(r['requests_added'])}", None
    if arm == "cpu:metalearn":
        import metalearn
        if not isinstance(memo, dict):
            memo = next((r["weights"] for r in reversed(read(LEDGERS / "policy.jsonl")) if r.get("kind") == "category_weights"), {})
        r = metalearn.metalearn()
        # novel only if a category weight moved >= 1%: more outcomes that leave the policy unchanged are activity, not return
        moved = [c for c, w in r["weights"].items() if abs(w - memo.get(c, 0)) >= 0.01 * max(abs(w), 1e-9)]
        return 1.0, 1.0 if moved else 0.0, 0.0, 0.0, f"n_outcomes={r['n_outcomes']} moved={moved}", r["weights"]
    if arm.startswith("cpu:selfimprove-") and selfimprove_loop:
        return selfimprove_loop.run_arm(arm)
    if arm == "cpu:beliefs-queue":
        import beliefs
        beliefs.tick()                                      # fresh queue first
        item = beliefs_next()
        if not item:
            return 0.0, 0.0, 0.0, 0.0, "no runnable queue item", None
        # TD-1120: detect the load guard by the function every guarded check calls (guarded_measure). The old
        # "CPU_MAX" literal test missed A2b entirely — A2b imports guarded_measure from A3b and never names CPU_MAX,
        # so guarded was False, the quiet-window block was skipped, and A2b ran at any CPU -> deferred 'before start'.
        guarded = "guarded_measure" in (CHECKS / ("%s.py" % item)).read_text(encoding="utf-8")
        if guarded:                                         # quiet window: hold CPU arms, yield running sweeps, wait for the load to fall
            import psutil
            QUIET.write_text(now(), encoding="utf-8")
            YIELD.write_text(now(), encoding="utf-8")
            # TD-1120: launch the guarded check ONLY when the machine has been DEEPLY quiet with NO spike recently.
            # A guarded check runs ~8 min and aborts on any 5s window >= 50%; this busy rig has intermittent spikes
            # from background agents, so a brief dip isn't enough — attempting then just burns an 8-min run that a
            # mid-run spike defers. Require GATE% across `need` consecutive 10s windows (so no sample >= GATE% in the
            # last need*10 s): a quiet *recent history* predicts the next 8 min stay clean. Deep gate (35% x6 = 60s)
            # well under the check's 50% guard. Hold up to 4200s; if never achieved, return WITHOUT running (QUIET
            # kept) so dives/maintenance keep draining. Held returns write no deferred row -> no 30-min cooldown.
            gate, need, t0, streak = 35, 6, time.time(), 0
            while time.time() - t0 < 4200:
                if psutil.cpu_percent(interval=10) < gate:
                    streak += 1
                    if streak >= need:
                        break
                else:
                    streak = 0
            if streak < need:
                return 0.0, 0.0, 0.0, 0.0, "%s held: no deep-quiet window (<%d%% x%d); draining (QUIET kept)" % (item, gate, need), None
            QUIET.write_text("run " + now(), encoding="utf-8")  # gate passed: now the dive fill yields too (quiet_running)
        try:
            r = sh([PY, str(CHECKS / ("%s.py" % item))], timeout=3600, cwd=str(CHECKS))
        finally:
            if guarded:
                QUIET.unlink(missing_ok=True)
        out, new = beliefs.tick()                           # consume the check's verdict row: posterior + queue update
        rows = [x for x in new if x["prop"] == item]
        p0, p1 = (rows[0]["prev"].get("p"), rows[-1]["new"].get("p")) if rows else (None, None)
        surprise = bool(rows) and p0 is not None and rows[-1]["evidence"]["says"] != (p0 > 0.5)
        what = "%s exit=%d p %s -> %s; queue top %s; %s" % (item, r.returncode, p0, p1, [c["id"] for c in out["top"][:5]],
                                                          (r.stdout.strip() or r.stderr.strip())[-300:])
        return 1.0 if r.returncode == 0 and rows else 0.0, 1.0 if surprise else 0.0, 0.0, 0.0, what, None
    raise ValueError(arm)


def beliefs_next(top=None, ran=None):
    """Top unblocked (beliefs.py keeps blocked questions out of `top`), not-yet-run queue item that has a runnable check
    tools/checks/<id>.py; combined runs expand to their questions in rank order. None when nothing is runnable."""
    if top is None:
        try:
            top = json.loads((WORK / "status" / "queue.json").read_text(encoding="utf-8"))["top"]
        except (OSError, ValueError, KeyError):
            return None
    if ran is None:
        ran = {r.get("item") for r in read(LEDGERS / "verdicts.jsonl") if r.get("spec") == "beliefs"}
        # a load-guarded check that deferred (no verdict) sits out 30 min, so it cannot starve the items below it
        cut = (datetime.now().astimezone() - timedelta(minutes=30)).isoformat(timespec="seconds")
        ran |= {r.get("prop") for r in read(LEDGERS / "beliefs.jsonl") if r.get("kind") == "deferred" and str(r.get("ts")) > cut}
    return next((i for c in top for i in c.get("answers", [c["id"]]) if i not in ran and (CHECKS / ("%s.py" % i)).exists()),
                None)


def record_cpu_arm(arm):
    try:
        W, N, D, R, what, memo = run_cpu_arm(arm)
    except Exception as e:
        W, N, D, R, what, memo = 0.0, 0.0, 0.0, 0.0, "error: %s" % str(e)[:300], None
    import value
    v = value.value(W, N, D, R)
    rid = "%s@%s" % (arm, now())
    if not arm.startswith("cpu:selfimprove-"):     # selfimprove writes its own results row for each verified win
        append(RESULTS, {"lane": "orchestrator", "id": rid, "type": arm_type(arm), "W": W, "N": N, "D": D, "R": R,
                         "value": v, "what": what, "basis": "value.py formula; arm run by neuro_orch"})
    append(LOG, {"kind": "reward", "arm": arm, "reward": wreward(arm, v), "v": v, "type": arm_type(arm),
                 "result_id": rid, "what": what})
    if memo is not None:
        st = load_state()
        st["arm_memo:" + arm] = memo
        save_state(st)
    return v


def launch(arm, dry, st, queue):
    """Start one arm. Returns a pending record (resolved by later ticks) or {'skip': reason}."""
    if dry:
        return {"dry": True}
    if arm == "gpu:t247-nks":
        import gpu_feeder
        before = len(read(LEDGERS / "gpu_feeder.jsonl"))
        gpu_feeder.main()
        rows = read(LEDGERS / "gpu_feeder.jsonl")
        return {"job": rows[-1]["job_id"]} if len(rows) > before else {"skip": "feeder declined (see gpu_feeder)"}
    if arm == "gpu:movies-bench":
        # Aidan 10-17 22:20 "shrink the movies bench": 718 reruns / 7.6 GPU-h / 0 value in 7 days (projects/acceleration
        # REPORT-2026-10-17). A rerun of an unchanged bench adds nothing, so run at most once per 24 h.
        import time
        b = WORK / "projects" / "movies" / "bench.json"
        if b.exists() and time.time() - b.stat().st_mtime < 24 * 3600:
            return {"skip": "movies bench ran in the last 24 h (shrunk 10-17)"}
        r = sh([PY, "-m", "gpuq", "submit", "--vram", "3G", "--priority", str(BACKGROUND_PRIORITY), "--agent", "claude-code",
                "--project", "work", "--tag", "work/movies-bench", "--name", "movies-bench", "--cwd", str(WORK), "--",
                PY, "tools/movies_lab.py", "bench"], env=GPUQ_ENV)
        return {"job": r.stdout.strip().splitlines()[-1], "had_bench": (WORK / "projects" / "movies" / "bench.json").exists()} if r.returncode == 0 else {"skip": "submit failed: " + r.stderr[-200:]}
    if arm == "cpu:t237-engine":
        # saturation guard (review_cycle 2026-10-19: 96.9% reruns, ~0.0066 value/run, ~24 CPU-h for ~2.5 value;
        # it was starving the top-VOI belief questions). Stop re-feeding it CPU when its own output is near-pure rerun.
        # Additive + reversible; the task keeps its own daily/logon triggers, so this never fully disables it.
        try:
            sat = json.loads((WORK / "status" / "value" / "value.json").read_text(encoding="utf-8")).get("saturation", {}).get("cpu:t237-engine", {})
            if sat.get("rerun_share_24h", 0) >= 0.9 and sat.get("mean_v_24h", 1) <= 0.02:
                return {"skip": "t237 saturated: rerun %.0f%%, mean_v %.4f (review_cycle); CPU freed for top-VOI questions"
                        % (100 * sat["rerun_share_24h"], sat["mean_v_24h"])}
        except (OSError, ValueError, KeyError):
            pass
        info = sh(["powershell", "-NoProfile", "-Command", "(Get-ScheduledTask -TaskName 'Pluto-T237-OvernightEngine').State"]).stdout.strip()
        if info == "Running":
            return {"skip": "t237 engine already running"}
        sh(["powershell", "-NoProfile", "-Command", "Start-ScheduledTask -TaskName 'Pluto-T237-OvernightEngine'"])
        return {"since": now()}
    if arm == "cpu:t247-nks-cpu":
        import gpu_feeder
        gst = gpuq_status() or {"jobs": []}
        k = sum(1 for x in read(gpu_feeder.LEDGER) if x.get("job_id")) + 1
        k += k % gpu_feeder.AUDIT_EVERY == 0              # the full-grid audit is the GPU lane's job, not a CPU frontier run
        configs = gpu_feeder.next_configs(read(gpu_feeder.PROOF_MIRROR), k, 512, gpu_feeder.busy_configs(gst))
        if not configs:
            return {"skip": "no unmeasured configs"}
        job, seed = "cpu-" + datetime.now().strftime("%Y%m%d-%H%M%S"), gpu_feeder.SEED_BLOCK * k
        threads = min(NKS_CPU_THREADS, st.get("_cpu_room_threads", NKS_CPU_THREADS))
        if threads < 1:
            return {"skip": "no CPU headroom under %d%%" % ADMIT_PCT}
        cmd = [PY, "t247/nks/gpu_sweep.py", "--device", "cpu", "--threads", str(threads), "--minutes",
               str(gpu_feeder.MINUTES), "--seed", str(seed), "--B", "8192", "--configs", configs]
        log = open(STATE / "task-logs" / "nks-cpu.log", "a", encoding="utf-8")
        pr = subprocess.Popen(cmd, cwd=str(PLUTO_T247), stdout=log, stderr=subprocess.STDOUT, creationflags=NOWIN | BELOW,
                              env=dict(os.environ, GPUQ_JOB_ID=job, ORCH_YIELD_FILE=str(YIELD)))
        append(gpu_feeder.LEDGER, {"job_id": job, "project": "t247", "tag": gpu_feeder.TAG, "seed": seed, "minutes": gpu_feeder.MINUTES,
                                   "device": "cpu", "threads": threads, "configs": configs, "cmd": " ".join(cmd[1:]),
                                   "by": "neuro_orch"})
        return {"job": job, "pid": pr.pid, "slots": threads}
    if arm == "fpga:pluto-rx":
        log = open(STATE / "task-logs" / "pluto-rx.log", "a", encoding="utf-8")
        py = PLUTO_PY if Path(PLUTO_PY).exists() else PY
        pr = subprocess.Popen([py, str(WORK / "tools" / "pluto_rx.py"), "--minutes", "55"], cwd=str(WORK / "tools"),
                              stdout=log, stderr=subprocess.STDOUT, creationflags=NOWIN | BELOW)
        return {"pid": pr.pid, "since": now(), "slots": 0}          # a radio, not a CPU slot
    if arm == "dive":
        item, skipped = vetted(queue)
        if not item:
            return {"skip": "dive queue empty after lookup", "lookup_skipped": skipped}
        return {"item": item["id"], "lookup_skipped": skipped, **launch_dive(item, dry)}
    if arm.startswith("cpu:"):
        p = subprocess.Popen([PY, str(Path(__file__)), "--run-arm", arm], cwd=str(WORK / "tools"), creationflags=NOWIN | BELOW,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"pid": p.pid, "self_reward": True}
    return {"skip": "no launcher"}


def resolve(st, q):
    """Turn finished pending launches into reward rows."""
    import value
    keep, out = [], []
    jobs = {j.get("id"): j for j in (q or {}).get("jobs", [])}
    vres = None
    try:   # copy fresh sweep rows into the chained mirror first, so a just-finished job is not scored 0 for missing rows
        import gpu_feeder
        gpu_feeder.mirror()
    except Exception:
        pass
    # audit-repair 10-27: one pending dive/observe per item (the latest). 07:00-09:00 every dive died on the weekly limit
    # with no .json, the fill relaunched the same 8 staged ids each tick (~60 pending each), and once the .json landed
    # every copy scored it again: 1175 results rows for dive:RQ-IA-A001-10-s3 and one observer per copy.
    last_of = {(p["arm"], p.get("item")): i for i, p in enumerate(st.get("pending", [])) if p["arm"] in ("dive", "observe")}
    st["pending"] = [p for i, p in enumerate(st.get("pending", []))
                     if p["arm"] not in ("dive", "observe") or last_of[(p["arm"], p.get("item"))] == i]
    for p in st.get("pending", []):
        age_h = (datetime.now().astimezone() - datetime.fromisoformat(p["ts"])).total_seconds() / 3600
        rew, what = None, None
        if p.get("self_reward"):
            continue                                               # the child appends its own reward row
        if "job" in p:
            j = jobs.get(p["job"], {})
            if str(p["job"]).startswith("cpu-"):          # not a gpuq job: its state is its process
                j = {"state": "running" if alive(p.get("pid", -1)) else "done"}
            if j.get("state") == "failed":
                rew, what = 0.0, "gpuq job failed: %s" % j.get("reason")
            elif j.get("state") == "done" or age_h > 3:
                if p["arm"] == "gpu:movies-bench":
                    ok = j.get("state") == "done"
                    v = value.value(1.0 if ok else 0.0, 0.0 if p.get("had_bench") else 1.0, 0.0, 0.0)
                    rid = "movies-bench@" + p["job"]
                    append(RESULTS, {"lane": "orchestrator", "id": rid, "W": 1.0 if ok else 0.0, "N": 0.0 if p.get("had_bench") else 1.0,
                                     "D": 0.0, "R": 0.0, "value": v, "what": "projects/movies/bench.json rerun", "basis": "value.py formula"})
                    rew, what = v, "bench " + ("done" if ok else "missing")
                else:
                    vres = vres if vres is not None else value.results(datetime.now().astimezone() - timedelta(hours=6))
                    hit = [r for r in vres if r["id"] == p["job"]]
                    if hit:
                        rew, what = hit[0]["v"], "job rows %d, W %.2f, N %.2f" % (hit[0]["rows"], hit[0]["W"], hit[0]["N"])
                    elif age_h > 3 or j.get("state") == "done":
                        rew, what = 0.0, "no proof rows for job"
        elif p["arm"] == "cpu:t237-engine" and age_h > 2:
            vres = vres if vres is not None else value.results(datetime.now().astimezone() - timedelta(hours=6))
            hit = [r["v"] for r in vres if r["src"] == "cpu:t237-engine" and r["t"] >= datetime.fromisoformat(p["since"])]
            rew, what = (sum(hit) / len(hit) if hit else 0.0), "%d t237 batches" % len(hit)
        elif p["arm"] == "fpga:pluto-rx" and not alive(p.get("pid", -1)):
            rows = [r for r in read(LEDGERS / "pluto_rx.jsonl") if r["ts"] >= p["since"] and r.get("bytes")]
            W, N = (1.0 if rows else 0.0), (sum(r.get("novelty", 0) for r in rows) / len(rows) if rows else 0.0)
            rew, rid = value.value(W, N, 0.0, 0.0), "fpga:pluto-rx@" + p["since"]
            append(RESULTS, {"lane": "orchestrator", "id": rid, "type": arm_type(p["arm"]), "W": W, "N": round(N, 4), "D": 0.0,
                             "R": 0.0, "value": rew, "what": "%d RX bursts, %.0f MB, mean novelty %.3f" % (
                                 len(rows), sum(r["bytes"] for r in rows) / 1e6, N),
                             "basis": "value.py formula; N = mean fraction of PSD bins >= 6 dB off the baseline"})
            what = "%d bursts" % len(rows)
        elif p["arm"] == "dive":
            dr = dive_reward(p["item"])
            if dr or age_h > 2:
                W, R, d = dr or (0.0, 0.0, {})
                v = value.value(W, 1.0, 0.0, R)
                append(RESULTS, {"lane": "orchestrator", "id": "dive:" + p["item"], "W": W, "N": 1.0, "D": 0.0, "R": R, "value": v,
                                 "what": d.get("finding", "no output"), "artifacts": [f"projects/dives/{p['item']}.md"],
                                 "basis": "value.py formula; verified=%s" % d.get("verified")})
                rew, what = v, d.get("finding", "dive produced nothing in 2 h")
                # TD-114, mandatory (master decision): every finished dive gets the read-only observer; observe_sync()
                # applies its verdict to the dive's value on this and later ticks
                keep.append({"arm": "observe", "ts": now(), "item": p["item"], **launch_observer(p["item"])})
        elif p["arm"] == "observe":
            if (DIVES / f"{p['item']}.observer.json").exists() or age_h > 2:
                continue                                   # verdict landed (observe_sync scores it) or the observer died
            keep.append(p)
            continue
        if rew is None:
            keep.append(p)
        else:
            out.append(append(LOG, {"kind": "reward", "arm": p["arm"] if p["arm"] != "dive" else "dive:" + p["item"],
                                    "reward": wreward(p["arm"], rew), "v": round(rew, 4), "what": what, "launched": p["ts"]}))
    st["pending"] = keep
    return out


def mlp_prior(st, cur_ctx):
    try:
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not ev.get("use_mlp"):
        return None
    import pickle
    model = pickle.loads(bytes.fromhex(ev["model_hex"]))
    # only arms the MLP was trained on: an unseen arm's one-hot weight is noise, it keeps its family prior
    return {a: float(min(1, max(0, model.predict([feat(a, now(), cur_ctx[a], ev["arms"], ev["fams"])])[0])))
            for a in ev["arms_in_train"] if a in ARMS and a in cur_ctx}


def feat(arm, t, ctx, arms, fams):
    h = datetime.fromisoformat(t).hour
    return [float(arm == a) for a in arms] + [float(fam_of(arm) == f) for f in fams] + \
        [math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24), float(ctx[1] == "hi"), float(ctx[1] == "lo")]


def replay_data(days=7):
    """Every scored result of the last `days` as a pull; orchestrator rows map back to their arm."""
    import value
    out = []
    for r in value.results(datetime.now().astimezone() - timedelta(days=days)):
        a, rid = r["src"], str(r["id"])
        if a == "result:orchestrator":
            a = "dive" if rid.startswith("dive:") else "gpu:movies-bench" if rid.startswith("movies-bench@") else rid.split("@")[0]
        out.append((a, float(r["v"]), r["t"].isoformat(timespec="seconds")))
    return sorted(out, key=lambda p: p[2])


SNAPSHOTS = STATE / "replay-snapshots"


def freeze(path=None):
    """Write the current replay pulls to a JSON snapshot (list of [arm, reward, ts]) and return its path. evaluate() on a
    snapshot is a pure function of the file: the live ledgers grow, and value.py's D term is retroactive (a later citation
    raises an earlier result's v), so a replay of the live ledgers is not reproducible an hour later."""
    ps = replay_data()
    path = Path(path) if path else SNAPSHOTS / ("replay-%s.json" % datetime.now().strftime("%Y%m%d-%H%M%S"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([list(p) for p in ps]), encoding="utf-8")
    return path


def evaluate(ps=None, window_h=3, burn=0.3, mlp_every=6, snapshot=None):
    """Rolling-origin ledger replay (no peeking): the last (1 - burn) of the history is cut into `window_h`-hour decision
    windows; before each window every model is fit only on pulls before it. Models: context-free hierarchical bandit,
    contextual hierarchical bandit (arm x context cells), 16-unit MLP on (arm, family, hour, context), random.
    Scores: MSE of predicted reward on every test pull, and replay regret = in each window where >= 2 arms produced
    results, (best observed mean reward) - (observed mean reward of the arm the model would have picked)."""
    write = ps is None and snapshot is None          # only the live hourly eval updates the production choice
    random.seed(0)                       # nothing below draws from `random`; MLPRegressor has random_state=0. Determinism
    if snapshot:                         # is asserted in selftest (two runs on one snapshot give identical output)
        ps = [tuple(p) for p in json.loads(Path(snapshot).read_text(encoding="utf-8"))]
    elif ps is None:
        snapshot = freeze()              # every hourly eval freezes its input, so its numbers can be re-run exactly
        ps = [tuple(p) for p in json.loads(Path(snapshot).read_text(encoding="utf-8"))]
    ps = sorted(ps, key=lambda p: p[2])
    if len(ps) < 30:
        return {"n": len(ps), "use_mlp": False, "use_ctx": False, "note": "too few pulls"}
    from sklearn.neural_network import MLPRegressor
    ctxs = [c for _, _, _, c in with_context(ps)]
    arms = sorted({a for a, _, _ in ps})
    fams = sorted({fam_of(a) for a in arms})
    t_cut = datetime.fromisoformat(ps[int(len(ps) * burn)][2])
    win = lambda t: int((datetime.fromisoformat(t) - t_cut).total_seconds() // (3600 * window_h))
    windows = defaultdict(list)
    for i, (a, r, t) in enumerate(ps):
        if datetime.fromisoformat(t) >= t_cut:
            windows[win(t)].append(i)
    mean = lambda p: p[0] / (p[0] + p[1])
    se, reg, n_dec, n_te, m = defaultdict(float), defaultdict(float), 0, 0, None
    for k, w in enumerate(sorted(windows)):
        idx = windows[w]
        tr = ps[:idx[0]]
        cf = posteriors(tr, arms={a: ARMS.get(a, (fam_of(a), "?")) for a in arms})
        ca, cb = defaultdict(float), defaultdict(float)
        for (a, r, _), c in zip(tr, ctxs[:idx[0]]):
            ca[(a, c)] += r
            cb[(a, c)] += 1 - r
        if m is None or k % mlp_every == 0:
            m = MLPRegressor(hidden_layer_sizes=(16,), max_iter=2000, random_state=0, alpha=1e-3)
            m.fit([feat(a, t, c, arms, fams) for (a, _, t), c in zip(tr, ctxs[:idx[0]])], [r for _, r, _ in tr])
        wstart = datetime.fromisoformat(ps[idx[0]][2])
        armsd = {a: ARMS.get(a, (fam_of(a), "?")) for a in arms}
        fg = {hl: posteriors(tr, arms=armsd, half_life_h=hl, ref=wstart) for hl in FORGET_HL}
        pred = {"context_free": lambda a, c, t: mean(cf[a]),
                **{"forget%d" % hl: (lambda a, c, t, hl=hl: mean(fg[hl][a])) for hl in FORGET_HL},
                "contextual": lambda a, c, t: (KAPPA_CTX * mean(cf[a]) + ca[(a, c)]) / (KAPPA_CTX + ca[(a, c)] + cb[(a, c)]),
                "mlp": lambda a, c, t: float(m.predict([feat(a, t, c, arms, fams)])[0])}
        by, first = defaultdict(list), {}
        for i in idx:
            a, r, t = ps[i]
            by[a].append(r)
            first.setdefault(a, (ctxs[i], t))
            n_te += 1
        for name, f in pred.items():     # MSE on one pull per arm per window (the decision point), keeps the MLP cheap
            se[name] += sum((f(a, *first[a]) - sum(v) / len(v)) ** 2 for a, v in by.items())
        se["n"] += len(by)
        if len(by) < 2:
            continue
        n_dec += 1
        obs = {a: sum(v) / len(v) for a, v in by.items()}
        best = max(obs.values())
        reg["random"] += best - sum(obs.values()) / len(obs)
        for name, f in pred.items():
            pick = max(obs, key=lambda a: f(a, *first[a]))
            reg[name] += best - obs[pick]
    out = {"ts": now(), "method": "rolling-origin replay, %d h windows, burn-in %d%%" % (window_h, burn * 100),
           "snapshot": str(snapshot) if snapshot else None,
           "rerun": "python3.12 tools/neuro_orch.py --eval --snapshot %s" % snapshot if snapshot else None,
           "n_pulls": len(ps), "n_test_pulls": n_te, "arms": arms, "fams": fams, "arms_in_train": arms,
           "replay_decisions": n_dec}
    names = ("context_free", "contextual", "mlp", *("forget%d" % hl for hl in FORGET_HL))
    for name in names:
        out["mse_" + name] = round(se[name] / max(1, se["n"]), 5)
    for name in ("random", *names):
        out["regret_" + name] = round(reg[name], 4)
        out["regret_per_decision_" + name] = round(reg[name] / n_dec, 4) if n_dec else None
    out["use_ctx"] = bool(n_dec and reg["contextual"] <= reg["context_free"])
    # production model among the hierarchical variants: lowest replay regret, MSE breaks ties; default context_free
    cand = ["context_free", "contextual", *("forget%d" % hl for hl in FORGET_HL)]
    out["model"] = min(cand, key=lambda n: (round(reg[n], 6), out["mse_" + n])) if n_dec else "context_free"
    out["explore"] = {"w%dh" % wh: explore_replay(ps, window_h=wh) for wh in (1, 3)}
    out["use_explore"] = all(e["voi_wins"] for e in out["explore"].values())     # must win at both window sizes
    out["use_mlp"] = bool(n_dec and reg["mlp"] < min(reg["contextual"], reg["context_free"]) and
                          out["mse_mlp"] <= 0.95 * min(out["mse_contextual"], out["mse_context_free"]))
    if write:
        import pickle
        EVAL.write_text(json.dumps({**out, "model_hex": pickle.dumps(m).hex()} if out["use_mlp"] else out, indent=1), encoding="utf-8")
        append(LOG, {"kind": "neural-eval", **{k: v for k, v in out.items() if k not in ("arms", "fams", "arms_in_train")}})
    return out


def use_ctx():
    return eval_model() == "contextual"


def eval_model():
    try:
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "context_free"
    return ev.get("model") or ("contextual" if ev.get("use_ctx") else "context_free")


# ---------------------------------------------------------------- tick
TICK_LOCK = STATE / "neuro_tick.lock"
# audit-repair 10-21: a heartbeat _tick ran >= 14 min (07:47 -> 08:01:06 row), the old 600 s ttl let event ticks take the
# lock from the LIVE tick, and its stale save_state() wiped their running/launches -> TD-1041-fix2 relaunched after it
# finished. A dead holder still frees at once (pid + create-time check); the ttl only bounds a hung live one = the
# Work-Orchestrator 30-min task limit.
TICK_TTL = 1800


def tick(dry=False, trigger=None, cpu_pct=None):
    """One scheduling decision. Two callers now: the Work-Orchestrator 5-min heartbeat and orch_events.py (event-driven,
    trigger = the events that fired it). One tick at a time (state file read-modify-write): a busy lock returns
    {"skipped": ...} and the caller retries or lets the other one decide."""
    import taskrun
    if dry:
        return _tick(dry, trigger, cpu_pct)
    if cpu_pct is None:     # the 30 s admission sample is taken outside the lock, so an event never waits behind it
        import psutil
        cpu_pct = psutil.cpu_percent(interval=ADMIT_WINDOW_S)
    if not taskrun.lock(TICK_LOCK, "neuro_orch", TICK_TTL, os.getpid()):
        return {"skipped": "tick lock busy", "holder": taskrun.holder(TICK_LOCK)}
    try:
        return _tick(dry, trigger, cpu_pct)
    finally:
        taskrun.unlock(TICK_LOCK, "neuro_orch")


def reintegration(consumer="neuro_orch"):
    """JIT reintegration (tools/reintegrate.py): findings in this consumer's scope not yet applied/rejected. Logged in
    the decision row; never raises (a broken registry must not stop the orchestrator)."""
    try:
        import reintegrate
        p = reintegrate.ask(consumer)
        return {"pending": len(p), "ids": [f["id"] for f in p][:20]}
    except Exception as e:
        return {"error": str(e)[:200]}


def _tick(dry=False, trigger=None, cpu_pct=None):
    reint = reintegration()
    t_now = datetime.now().astimezone()
    st = load_state()
    st.setdefault("started", now())
    st.setdefault("cpu_pool_started", now())
    st.setdefault("cpu_admission_started", now())
    s, q = sample(cpu_pct)
    s["portal_ms"] = portal_ms()
    slow = portal_slow(s["portal_ms"], [x.get("portal_ms") for x in read(SAMPLES)[-12:]])
    if not dry:
        with SAMPLES.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now(), **s}) + "\n")
    if not st.get("history_ts") or t_now - datetime.fromisoformat(st["history_ts"]) > timedelta(hours=6):
        seed_history(st)
    rewards = [] if dry else resolve(st, q)
    observed = [] if dry else observe_sync(st, {p["item"] for p in st.get("pending", []) if p.get("arm") == "observe"})
    if not dry:   # audit-repair 10-27: resolve()'s ledger rows are already written; persist the pending list now, so a
        save_state(st)   # later raise (append's git lock timed out 09:08-09:47) cannot make the next tick score them again
    users = user_items(t_now - timedelta(minutes=USER_HOLD_MIN))
    cmds = [] if dry else phone_commands(users)
    idle = idle_resources(s)
    paused = PAUSE.exists()
    pin = PIN.read_text(encoding="utf-8").strip() if PIN.exists() else None
    running = {a: r for a, r in st.get("running", {}).items() if alive(r["pid"])}    # each arm is its own lock
    st["running"] = running
    used = sum(r.get("slots", 1) for r in running.values())
    busy_arms = {p["arm"] for p in st.get("pending", [])} | set(running)
    dives_today = sum(1 for d in st.get("launches", []) if d[0] == "dive" and d[1][:10] == t_now.strftime("%Y-%m-%d"))
    last_dive = max((d[1] for d in st.get("launches", []) if d[0] == "dive"), default=None)
    ps = pulls()
    cur = {a: ctx_now(ps, a) for a in ARMS}
    prior = mlp_prior(st, cur)
    ctx_on = use_ctx()
    model = eval_model()
    hl = int(model[6:]) if model.startswith("forget") else None
    post = posteriors_ctx(ps, cur, prior_mean=prior) if ctx_on else posteriors(ps, prior_mean=prior, half_life_h=hl)
    sat = saturated_arms(ps)
    try:
        hd = json.loads(VALUE_JSON.read_text(encoding="utf-8"))["headline"]
    except (OSError, ValueError, KeyError):
        hd = {}
    queue = dive_queue()
    rec = {"kind": "decision", "reintegration": reint, "util": s, "idle": idle, "paused": paused, "pin": pin, "user_items": len(users),
           "user_priority": USER_PRIORITY if users else None, "phone_cmds": cmds, "neural": bool(prior), "contextual": ctx_on,
           "saturated": sat, "rho_24h": hd.get("rho_24h"), "launched": [],
           "rewards": len(rewards), "dry": dry}
    if trigger:
        rec["trigger"] = trigger
    if observed:
        rec["observer"] = observed                        # verdicts applied / observers launched this tick
    unavailable = {"tpu:coral": "coral lane owns the TPU (lane lock); no rig-side TPU job command registered"}
    unavailable["dive"] = "dives are launched by the TD-099 fill stage below, not one per Thompson pick"
    unavailable["cpu:beliefs-queue"] = "launched by the beliefs stage below, not one per Thompson pick"
    unavailable.update(PAUSED_ARMS)
    if idle["cpu"] and sh(["powershell", "-NoProfile", "-Command",
                           "(Get-ScheduledTask -TaskName 'Pluto-T237-OvernightEngine').State"]).stdout.strip() == "Running":
        unavailable["cpu:t237-engine"] = "already running"     # 23:33/23:43: picked, then skipped -> the CPU slot was wasted
    last = st.get("last_launch", {})
    for a, (_, r) in ARMS.items():   # a CPU arm reruns at most every CPU_GAP_MIN (a 5-min rerun only re-measures)
        if r == "cpu" and a != "dive" and a not in NO_GAP and last.get(a) and t_now - datetime.fromisoformat(last[a]) < timedelta(minutes=CPU_GAP_MIN):
            unavailable[a] = "ran %s" % last[a]
    added_pct = 0.0
    # beliefs stage: the adaptive queue's top runnable item takes a free CPU slot first, one check at a time
    bq, nxt = "cpu:beliefs-queue", beliefs_next()
    if nxt:
        why = ("paused" if paused else "user work pending" if users else "portal p95 rising" if slow else
               "CPU not idle" if not idle["cpu"] else "running" if bq in running else "no free CPU slot" if used >= K_CPU else None)
        rec["beliefs"] = {"item": nxt, "held": why} if why else {"item": nxt, **launch(bq, dry, st, queue)}
        if not why:
            running[bq] = {"pid": rec["beliefs"].get("pid", -1), "ts": now(), "slots": 1}
            used += 1
            added_pct += 100 / CORES
            if not dry:
                st.setdefault("launches", []).append([bq, now()])
                st["last_launch"] = {**st.get("last_launch", {}), bq: now()}
    for res in ("gpu", "cpu", "fpga"):
        if paused:
            rec["why"] = "ORCH_PAUSE present: kill switch"
            break
        if res == "cpu" and users and not dry:
            YIELD.write_text(now(), encoding="utf-8")    # user work preempts arms even when the CPU is busy (that is when it matters)
        if not idle[res]:
            continue
        quiet = QUIET.exists() and time.time() - QUIET.stat().st_mtime < 75 * 60
        if res == "cpu" and (users or slow or quiet):
            rec.setdefault("held", []).append("cpu/dive held: %s" % ("user work pending (priority %d)" % USER_PRIORITY if users else
                                                                      "portal p95 %s ms rising" % s["portal_ms"] if slow else
                                                                      "quiet window for a load-guarded timing check"))
            if not dry:
                YIELD.write_text(now(), encoding="utf-8")    # running background CPU jobs log what they have and exit
            continue
        if res == "cpu":
            YIELD.unlink(missing_ok=True)
        for _ in range(K_CPU if res == "cpu" else 1):     # CPU: fill free slots; GPU: one arm per tick (gpuq admits)
            if res == "cpu" and used >= K_CPU:
                break
            if res == "cpu":     # measure-based admission: the 30 s total-CPU sample plus what this tick already started
                projected = s["cpu_pct"] + added_pct
                st["_cpu_room_threads"] = int((ADMIT_PCT - projected) / 100 * CORES)
                if projected >= ADMIT_PCT:
                    rec["cpu_admission"] = "stop: total CPU %.0f%% + %.0f%% started this tick >= %d%%" % (s["cpu_pct"], added_pct, ADMIT_PCT)
                    break
            before_used = used
            if not pick_and_launch(res, rec, st, post, sat, pin, queue, unavailable, busy_arms, dives_today, last_dive,
                                   t_now, hd, dry, running):
                break
            used = sum(r.get("slots", 1) for r in running.values())
            added_pct += 100 * (used - before_used) / CORES
    st.pop("_cpu_room_threads", None)
    # TD-099 fill stage: concurrent dives + background arms up to the RAM-bound target
    try:
        import psutil
        free_gb = psutil.virtual_memory().available / 2 ** 30
    except Exception:
        free_gb = 0.0
    ev = claude_health(hours=1)
    cap, decision = ramp(st, ev, t_now)
    if decision and not dry:
        append(LOG, decision)
    target = min(dive_target(len(queue), free_gb), cap)
    rec["dive_cap"] = {"cap": cap, "ram_target": dive_target(len(queue), free_gb), "decision": decision and decision["why"]}
    fill = {"target": target, "free_gb": round(free_gb, 1), "launched": [], "lookup_skipped": []}
    # TD-1120: the dive fill stage must also yield to QUIET. It was the real stall cause — QUIET held the Thompson
    # CPU arms but NOT this stage, so new dive bursts kept launching during a guarded belief check's quiet window and
    # spiked CPU (A2b deferred "91% before start" even after its sustained-quiet gate passed). While a guarded check
    # holds QUIET, launch no new dives so the window actually stays quiet; running dives drain on their own.
    # audit-repair 10-21: yield only while the check RUNS ("run" tag, written once its gate passes), not during the
    # gate wait — a failed wait keeps QUIET and re-arms every ~30 min, so dives were held 18/25 ticks at 05h with
    # 5-6 eligible, 1 of 32 running, and A2b still deferred (CPU never fell < 35% even with dives held).
    quiet_fill = quiet_running()
    if not (paused or users or slow or quiet_fill):
        exclude = {a[5:] for a in running if a.startswith("dive:")}
        # lookup verdicts are cached across ticks (done 24 h, claimed 2 h) and the scan continues past a window of skips
        # (interrupt lane 10/15 17:04: 30 skips at the head stopped the fill for good at target 20-24 with ~220 queued)
        cache = {i: v for i, v in st.get("lookup_cache", {}).items()
                 if t_now - datetime.fromisoformat(v[1]) < timedelta(hours=24 if v[0] == "done" else 2)}
        budget = [LOOKUP_BUDGET]
        # audit-repair 10-24: count dives only. len(running) also counted the CPU/FPGA arms (cpu:t247-nks-cpu,
        # fpga:pluto-rx), so with a 2-item queue (target 2) and 2 arms running no dive launched for 70+ min.
        while n_dives(running) < target and len(fill["launched"]) < DIVE_BURST:
            item, sk = next_dive(queue, exclude, cache, budget)
            fill["lookup_skipped"] += sk
            if not item:
                break
            d = launch_dive(item, dry)
            fill["launched"].append(item["id"])
            if not dry:
                shadow_recommend(item["id"])           # TD-1121: recommender runs live on the real pick (shadow log)
            if d.get("pid") and not dry:
                running["dive:" + item["id"]] = {"pid": d["pid"], "ts": now(), "slots": 0}   # RAM-bound, not a CPU slot
                st.setdefault("pending", []).append({"arm": "dive", "ts": now(), "item": item["id"], **d})
                st.setdefault("launches", []).append(["dive", now()])
            elif dry:
                running["dive:" + item["id"]] = {"pid": -1, "ts": now(), "slots": 0}
        st["lookup_cache"] = cache
    else:
        fill["held"] = ("paused" if paused else "user work pending" if users else "portal p95 rising" if slow else
                        "quiet window (guarded belief check waiting for CPU to fall)")
    rec["concurrency"] = {**fill, "running": len(running), "dives": n_dives(running),
                          "pids": sorted(r["pid"] for r in running.values())}
    rec["cpu_slots"] = {"K": K_CPU, "cores": CORES, "reserved": RESERVED, "used": used, "running": sorted(running)}
    top = launchable(queue, st.get("lookup_cache", {}), running)
    if top:
        rec["dive_top"] = [(i["id"], i["score"]) for i in top[:3]]
    if not dry:
        st["launches"] = st.get("launches", [])[-500:]
        st["running"] = running
        save_state(st)
        try:    # the single continuous trajectory + copath harmonization (tools/trajectory.py); never stops a tick
            import trajectory
            rec["trajectory"] = trajectory.emit()
        except Exception as e:
            rec["trajectory"] = {"error": str(e)[:200]}
        try:    # the standard self-sensing upgrade/audit/review cycle (tools/review_cycle.py); never stops a tick
            import review_cycle
            rec["review"] = review_cycle.emit()
        except Exception as e:
            rec["review"] = {"error": str(e)[:200]}
        try:    # I19 (10-20): SCHEDULE.json went stale 3 d -> dive queue starved -> verified value collapsed to ~0.
                # Regen buildgraph every 2 h so completed dives unblock dependents; alarm when no dive work is runnable.
            last = st.get("dag_build_ts")
            if not last or t_now - datetime.fromisoformat(last) > timedelta(hours=2):
                sh([PY, str(WORK / "tools" / "build_dag.py")], timeout=240)
                st["dag_build_ts"] = now(); save_state(st)
                rec["dag_rebuild"] = True
            elig = sum(1 for i in (schedule_queue() or []) if i["id"] not in st.get("lookup_cache", {}))
            rec["dive_eligible"] = elig
            # escalate only on circuits' rule (0 on every tick > 1 h); a lone 0 tick refills in minutes (10-28: 3 false opens)
            import circuits
            if elig == 0 and circuits.starved_alarm() and (not st.get("starved_ts") or t_now - datetime.fromisoformat(st["starved_ts"]) > timedelta(hours=1)):
                append(LEDGERS / "escalations.jsonl", {"ts": now(), "topic": "dive-queue-starved", "state": "open",
                       "asks": 1, "note": "0 dive-eligible items: the value engine has no runnable dive work (add Claude/CPU/dep-free items)"})
                st["starved_ts"] = now(); save_state(st)
        except Exception as e:
            rec["dag_rebuild"] = {"error": str(e)[:200]}
        # TD-1120: a guarded belief check (A2b ~8 min) needs CPU < 50% in EVERY 5s window of its run; the Playwright
        # usertest spawns chromium and spikes CPU, and running it mid-window deferred A2b at 470s ("CPU reached 51%").
        # Hold the heavy maintenance (usertest + the chat-probe monitor) while a guarded check holds QUIET; it fires
        # as soon as the window clears (throttle ts not advanced). The light recommender reconcile (file I/O) still runs.
        _quiet_maint = QUIET.exists() and time.time() - QUIET.stat().st_mtime < 75 * 60
        try:    # always-on uptime + productivity-pause monitor (Aidan 2026-10-20); throttled ~10 min, 20s chat probe
            if not _quiet_maint and (not st.get("monitor_ts") or t_now - datetime.fromisoformat(st["monitor_ts"]) > timedelta(minutes=10)):
                import monitor_uptime
                rec["monitor"] = monitor_uptime.run()
                st["monitor_ts"] = now(); save_state(st)
            if not _quiet_maint and (not st.get("usertest_ts") or t_now - datetime.fromisoformat(st["usertest_ts"]) > timedelta(minutes=30)):
                sh([PY, str(WORK / "tools" / "portal_usertest.py")], timeout=140)   # Playwright "test like Aidan" watchdog
                st["usertest_ts"] = now(); save_state(st)
            if not st.get("recshadow_ts") or t_now - datetime.fromisoformat(st["recshadow_ts"]) > timedelta(minutes=30):
                rec["recommender"] = recommender_reconcile()    # TD-1121: join shadow-pick rewards from observer verdicts
                st["recshadow_ts"] = now(); save_state(st)
            if not _quiet_maint and (not st.get("simwrite_ts") or t_now - datetime.fromisoformat(st["simwrite_ts"]) > timedelta(minutes=10)):
                sh([PY, str(Path("C:/src/supersystem-sim/debug_protocol.py")), "--write"], timeout=90)  # full-lane honest health -> /live banner
                st["simwrite_ts"] = now(); save_state(st)
            if not _quiet_maint and (not st.get("streamwrite_ts") or t_now - datetime.fromisoformat(st["streamwrite_ts"]) > timedelta(minutes=30)):
                sh([PY, str(WORK / "tools" / "results_stream.py")], timeout=120)  # keep the 'new verified results' stream fresh (TK-results-stream; enforced by debug_protocol)
                sh([PY, str(WORK / "tools" / "audit_bot.py")], timeout=120)       # accountant: verify closed-ticket evidence still exists (TK-audit-bot)
                sh([PY, str(WORK / "tools" / "top5_prompts.py")], timeout=120)    # refresh the top-5 ranked /decide prompts (TK-top5-prompts)
                sh([PY, str(WORK / "tools" / "pulse.py")], timeout=120)           # M1 PULSE dead-man's-switch on value streams + persistence invariants (TK-web-monitors)
                sh([PY, str(WORK / "tools" / "flatline.py")], timeout=120)
                sh([PY, str(WORK / "tools" / "agi_health.py")], timeout=120)
                sh([PY, str(WORK / "tools" / "claim_check.py")], timeout=120)       # M4 CLAIM-CHECK: re-measure quoted numbers (TK-bug-catcher)        # verify AGI method + models + providers (TK-verify-agi)        # M2 FLATLINE: catch dead self-improving loops (TK-viz-crash)
                sh([PY, str(WORK / "tools" / "ledger_invariants.py")], timeout=120)  # M3 LEDGER-INVARIANTS: surface broken hash-chains as RED (TK-bug-catcher)
                sh([PY, str(WORK / "tools" / "monitor_chaos.py")], timeout=120)      # M7 MONITOR-CHAOS: watch the watchers (freshness + chaos probe) (TK-bug-catcher)
                sh([PY, str(WORK / "tools" / "portal_commonsense.py")], timeout=90)  # live commonsense bot-team: cheap data-contract probes (TK-live-bot-team)
                st["streamwrite_ts"] = now(); save_state(st)
            if not _quiet_maint and (not st.get("regwrite_ts") or t_now - datetime.fromisoformat(st["regwrite_ts"]) > timedelta(hours=3)):
                # DQ-regwire: continuous green/red guard across the new repos (fast selftests) -> state/regression-last.json
                # Detached: inline it held the 5-min tick up to 400 s, so orchestrator.jsonl aged past alive's 600 s (11-01 08:18)
                subprocess.Popen([PY, "-c", REGRESSION_BG, str(Path("C:/src/supersystem-sim/regression_all.py")),
                                  str(WORK / "state" / "regression-last.json")], creationflags=NOWIN | BELOW,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                st["regwrite_ts"] = now(); save_state(st)
        except Exception as e:
            rec["monitor"] = {"error": str(e)[:200]}
        rec = append(LOG, rec)
        if not trigger and (not st.get("eval_ts") or t_now - datetime.fromisoformat(st["eval_ts"]) > timedelta(hours=1)):   # hourly sklearn refit: heartbeat only, never on the event path
            try:
                evaluate()
            except Exception as e:
                append(LOG, {"kind": "neural-eval", "error": str(e)[:300]})
            st = load_state()
            st["eval_ts"] = now()
            save_state(st)
    return rec


def eta_prior(arm):
    """[p50_s, p90_s] of this arm's run duration from the ETA lane's hourly refit (tools/eta/eta.py -> state/eta.json:
    gbm + split-conformal P90), None when absent."""
    try:
        e = json.loads((STATE / "eta.json").read_text(encoding="utf-8"))["table"]
        return e.get("kind", {}).get("arm:" + arm) and [round(math.exp(x), 1) for x in e["kind"]["arm:" + arm]]
    except (OSError, ValueError, KeyError):
        return None


def rate_shadow(draws):
    """Shadow pick, logged and NOT actuated (Article 8.6): the arm maximizing sampled reward per expected second, the
    reward-rate index that Gittins / Whittle allocation reduces to for one-shot jobs (projects/eta/PRINCIPLES.md)."""
    rate = {a: d / max(1.0, (eta_prior(a) or [60.0])[0]) for a, d in draws.items() if isinstance(d, (int, float))}
    return max(rate, key=rate.get) if rate else None


def pick_and_launch(res, rec, st, post, sat, pin, queue, unavailable, busy_arms, dives_today, last_dive, t_now, hd, dry, running):
    """One Thompson pick on resource `res` among free arms, then launch it. False when nothing is left to launch."""
    cands = [a for a, (_, r) in ARMS.items() if r == res and a not in busy_arms and a not in unavailable]
    if res == "cpu" and "dive" in cands and (dives_today >= DIVES_PER_DAY or "dive" in busy_arms or
                                             (last_dive and t_now - datetime.fromisoformat(last_dive) < timedelta(minutes=DIVE_GAP_MIN))):
        cands.remove("dive")
    cpu24 = [a for a, t in st.get("launches", []) if ARMS.get(a, ("", "cpu"))[1] == "cpu" and a != "dive"
             and t_now - datetime.fromisoformat(t) < timedelta(hours=24)]
    share = sum(arm_type(a) == "C" for a in cpu24) / len(cpu24) if cpu24 else 0.0
    if res == "cpu" and share < RHO_SLOTS:          # ROI rule 2: >= rho_min of CPU slots go to capability arms
        cc = [a for a in cands if arm_type(a) == "C"]
        if cc:
            cands = cc
            rec["rho_floor"] = "capability share of CPU slots %.2f (%d launches/24 h) < %.2f: slot restricted to C arms; value rho_24h %s" % (
                share, len(cpu24), RHO_SLOTS, hd.get("rho_24h"))
    if pin in cands:
        arm, draws = pin, {pin: "pinned"}
    elif explore_on() and len(cands) > 1:
        arm, draws = voi_pick(post, cands)
        rec.setdefault("explore", []).append({"resource": res, "arm": arm, "kg": draws})
    else:
        arm, draws = thompson(post, cands)
        if arm and sat:                                 # ROI rule 1: damp saturated arms, shift share to the rest
            raw = arm
            draws = {a: d * (SAT_DAMP if a in sat else 1.0) for a, d in draws.items()}
            arm = max(draws, key=draws.get)
            if arm != raw:
                rec.setdefault("switches", []).append({"from": raw, "to": arm, "why": sat[raw]})
    if not arm:
        return False
    p = launch(arm, dry, st, queue)
    entry = {"arm": arm, "resource": res, "priority": BACKGROUND_PRIORITY, "draws": {k: round(v, 3) if isinstance(v, float) else v
                                                                                   for k, v in draws.items()},
             "posterior_mean": {a: round(post[a][0] / (post[a][0] + post[a][1]), 3) for a in cands},
             # Beta(a,b) per candidate: lets off-policy replay (TD-916) recover the Thompson propensity P(arm chosen).
             "beta": {a: [round(post[a][0], 2), round(post[a][1], 2)] for a in cands},
             "eta": eta_prior(arm), "rate_shadow": rate_shadow(draws), **p}
    rec["launched"].append(entry)
    busy_arms.add(arm)                               # never the same arm twice in one tick
    if "skip" not in p and not dry:
        st.setdefault("pending", []).append({"arm": arm, "ts": now(), **p})
        st.setdefault("launches", []).append([arm, now()])
        st["last_launch"] = {**st.get("last_launch", {}), arm: now()}
        if p.get("pid"):
            running[arm] = {"pid": p["pid"], "ts": now(), "slots": p.get("slots", SLOTS.get(arm, 1))}
    elif dry and res == "cpu":
        running[arm] = {"pid": -1, "ts": now(), "slots": SLOTS.get(arm, 1)}
    return True


def selftest():
    import tempfile
    rng = random.Random(0)
    # 000) dive_top (opportunity.py's "queue has work") lists only launchable items
    qq = [{"id": "TD-1", "score": .7}, {"id": "TD-2", "score": .6}, {"id": "TD-3", "score": .5}]
    assert launchable(qq, {"TD-1": ["done", "x"], "TD-2": ["claimed", "x"]}, {}) == qq[2:]
    assert launchable(qq, {"TD-1": ["done", "x"]}, {"dive:TD-3": {}}) == [qq[1]] and not launchable(qq[:1], {"TD-1": 0}, {})
    # 000a) the dive fill target counts dives, not CPU/FPGA arms (audit-repair 10-24)
    assert n_dives({"cpu:t247-nks-cpu": {}, "fpga:pluto-rx": {}}) == 0 and n_dives({"dive:TD-1": {}, "cpu:x": {}}) == 1
    # 000c) register dives are artifact-based (TK-tool-accel 10-24): open research/agi-llm rows are eligible until
    #       projects/dives/RQ-<id>.json exists; a fresh .log = in flight; a commit naming the id changes nothing
    global DIVES
    real_dives, DIVES = DIVES, Path(tempfile.mkdtemp())
    rp = DIVES / "reg.jsonl"
    rp.write_text("".join(json.dumps(r) + "\n" for r in (
        {"id": "A", "theme": "research", "status": "partial", "text": "x"}, {"id": "B", "theme": "agi-llm", "status": "missing", "text": "y"},
        {"id": "C", "theme": "portal", "status": "missing", "text": "z"}, {"id": "D", "theme": "research", "status": "done", "text": "w"},
        {"id": "E", "theme": "research", "status": "missing", "text": "timemachines"},
        {"id": "B", "kind": "update", "status": "missing", "theme": None})), encoding="utf-8")
    assert [r["id"] for r in register_items(rp)] == ["RQ-A", "RQ-B"]
    (DIVES / "RQ-B.log").write_text("running")
    assert [r["id"] for r in register_items(rp)] == ["RQ-A"]
    (DIVES / "RQ-A.json").write_text(json.dumps({"finding": "f", "proposal": "p"}))   # done, observer pending -> no row
    assert register_items(rp) == []
    (DIVES / "RQ-A.observer.json").write_text(json.dumps({"wrong": ["c1"]}))           # refuted -> fix dive
    assert [r["id"] for r in register_items(rp)] == ["RQ-A-fix"]
    (DIVES / "RQ-A-fix.log").write_text("You've hit your weekly limit")                # died with no .json -> not relaunched
    assert register_items(rp) == []                                                  # (audit-repair 10-27: was every tick)
    (DIVES / "RQ-Y.json").write_bytes(b'{"finding": "+0.06\xb10.03"}')                  # cp1252 '±' (audit-repair 11-01)
    (DIVES / "RQ-Y.observer.json").write_bytes(b'{"verdict": "ok \xb1"}')
    assert dive_history("RQ-Y")["RQ-Y"][1] == {"verdict": "ok ±"}                   # was None = 'observer pending' forever
    # 000d) a finished dive with no dive: row still gets its observer (TD-1188: 5 RQ bases parked unobserved since 10-27)
    global RESULTS, launch_observer
    real_res, real_lo, RESULTS = RESULTS, launch_observer, DIVES / "results.jsonl"
    launch_observer = lambda iid: {"pid": -1}
    try:
        (DIVES / "RQ-Z.json").write_text("{}")
        got = observe_sync({}, set())                     # RQ-A has an observer.json (r0 None -> no value row), RQ-Z has none
        assert got == [{"item": "RQ-Z", "observer": "launched"}], got
    finally:
        RESULTS, launch_observer = real_res, real_lo
    DIVES = real_dives
    # 000b) dive fill yields only while a guarded check RUNS, not during its gate wait (audit-repair 10-21)
    global QUIET
    real_quiet, QUIET = QUIET, Path(tempfile.mkdtemp()) / "ORCH_QUIET"
    try:
        assert not quiet_running()
        QUIET.write_text(now(), encoding="utf-8")
        assert not quiet_running()
        QUIET.write_text("run " + now(), encoding="utf-8")
        assert quiet_running()
    finally:
        QUIET = real_quiet
    # 000c) a live tick 14 min in keeps the tick lock (600 s ttl let a second tick in; audit-repair 10-21)
    import taskrun
    lk = Path(tempfile.mkdtemp()) / "neuro_tick.lock"
    assert taskrun.lock(lk, "neuro_orch", TICK_TTL, os.getpid())
    r = json.loads(lk.read_text(encoding="utf-8")); r["t"] -= 14 * 60; lk.write_text(json.dumps(r), encoding="utf-8")
    assert not taskrun.lock(lk, "neuro_orch", TICK_TTL, os.getpid())
    # 00) JIT reintegration: a dict either way, never an exception into the tick
    r = reintegration()
    assert isinstance(r, dict) and ("pending" in r or "error" in r), r
    # 00a) recommender shadow (TD-1121): lane derivation + reconcile returns a dict and never raises into the tick
    assert _dive_lane("V-FOO") == "verdict" and _dive_lane("TD-9-fix2") == "fix" and _dive_lane("TD-9-s3") == "stage" and _dive_lane("TD-9") == "base"
    assert isinstance(recommender_reconcile(), dict)
    import verify
    assert verify.verify_chain(SHADOW, ())[0], "reconcile must append shadow-reward rows, never rewrite hashed ones"
    import reintegrate
    _ask, reintegrate.ask = reintegrate.ask, lambda c: 1 / 0
    try:
        assert "error" in reintegration()
    finally:
        reintegrate.ask = _ask
    # 00b) beliefs executor: top-ranked not-yet-run item with a check script; combined runs expand; nothing -> None
    top = [{"id": "M9", "answers": ["ZZ", "A1"]}, {"id": "A2", "answers": ["A2"]}]
    assert beliefs_next(top, set()) == "A1" and beliefs_next(top, {"A1"}) == "A2" and beliefs_next(top, {"A1", "A2"}) is None
    assert "cpu:beliefs-queue" in ARMS and ARMS["cpu:beliefs-queue"][1] == "cpu"
    m3 = [{"id": "M3", "answers": ["E4", "R0c", "N6", "A4"]}]           # M3 expands past script-less members to N6, A4
    assert beliefs_next(m3, set()) == "N6" and beliefs_next(m3, {"N6"}) == "A4" and beliefs_next(m3, {"N6", "A4"}) is None
    # 0) ETA shadow pick: reward per expected second; non-numeric draws (pinned) are ignored, unknown arms default to 60 s
    assert rate_shadow({"no-such-arm-a": 0.5, "no-such-arm-b": 0.2, "p": "pinned"}) == "no-such-arm-a" and rate_shadow({}) is None
    # 1) a never-pulled arm starts from its family's posterior (pooled), not from Beta(1,1)
    ps = [("gpu:t247-nks", 0.9, "t")] * 10
    post = posteriors(ps)
    m = lambda a: post[a][0] / (post[a][0] + post[a][1])
    assert m("gpu:movies-bench") > m("cpu:metalearn") > 0.5 > 0.3, (m("gpu:movies-bench"), m("cpu:metalearn"))
    assert post["gpu:movies-bench"][2] == 0 and abs(sum(post["gpu:movies-bench"][:2]) - KAPPA) < 1e-9
    # 2) few-shot: after 3 bad pulls Thompson mostly avoids the arm
    ps = [("cpu:metalearn", 0.0, "t")] * 3 + [("cpu:t275-refresh", 0.6, "t")] * 3
    post = posteriors(ps)
    picks = [thompson(post, ["cpu:metalearn", "cpu:t275-refresh"], rng)[0] for _ in range(500)]
    assert picks.count("cpu:t275-refresh") > 400, picks.count("cpu:t275-refresh")
    # 3) MLP prior overrides the family mean only where given
    post = posteriors([], prior_mean={"dive": 0.9})
    assert post["dive"][0] / KAPPA > 0.89 and abs(post["cpu:metalearn"][0] / KAPPA - 0.5) < 1e-9
    # 4) idle detection
    s = {"gpu_util": 3, "gpuq_running": 1, "gpuq_queued": 0, "cpu_pct": 20}
    assert idle_resources(s) == {"gpu": True, "cpu": True, "tpu": False, "fpga": False}
    assert idle_resources({**s, "pluto_up": True})["fpga"] and ARMS["fpga:pluto-rx"][1] == "fpga"
    assert not idle_resources({**s, "gpuq_queued": 1})["gpu"] and not idle_resources({**s, "gpu_util": 90})["gpu"]
    assert not idle_resources({**s, "cpu_pct": 90})["cpu"]
    # 5) phone control + user priority (test rows ignored)
    global PAUSE, PIN, STATE
    d = Path(tempfile.mkdtemp())
    PAUSE, PIN = d / "P", d / "PIN"
    phone_commands([{"src": "phone", "text": "orch pause", "ts": "x"}])
    assert PAUSE.exists()
    phone_commands([{"src": "phone", "text": "orch resume", "ts": "x"}, {"src": "phone", "text": "orch pin cpu:metalearn", "ts": "x"},
                    {"src": "portal", "text": "orch pause", "ts": "x"}])
    assert not PAUSE.exists() and PIN.read_text() == "cpu:metalearn"
    phone_commands([{"src": "phone", "text": "orch pin rm-rf", "ts": "x"}])
    assert PIN.read_text() == "cpu:metalearn"                              # unknown arm never pinned
    old = STATE
    STATE = d
    (d / "phone-inbox.jsonl").write_text(json.dumps({"ts": now(), "text": "hi", "test": True}) + "\n" +
                                         json.dumps({"ts": now(), "text": "real"}) + "\n", encoding="utf-8")
    got = [u for u in user_items(datetime.now().astimezone() - timedelta(minutes=5)) if u["src"] == "phone"]
    STATE = old
    assert [u["text"] for u in got] == ["real"], got
    # 6) dive queue: ranked, never timemachines/questions or Aidan-owned
    assert all(NEVER.search(s) for s in ("questions-eos patch", "Desktop\\questions", "QEOS Q2", "timemachines lane"))
    assert not NEVER.search("resume belief-verification: the top unrun belief questions")
    q = dive_queue()
    # an empty queue is a live state (the lane drained it), not a defect
    assert all(not NEVER.search(i["item"] + i["owner"]) and "aidan" not in i["owner"].lower() for i in q)
    sq = schedule_queue()
    if sq is not None:                       # buildgraph SCHEDULE.json: deps closed, wave/priority order, no in-flight N-*
        closed = set(json.loads(DAG.read_text(encoding="utf-8")).get("closed", {}))
        assert q == sq and q == sorted(q, key=lambda i: (i["stage"], i["wave"], i["priority"])) and not any(i["id"].startswith("N-") for i in q)
        dep = {i["id"]: i["deps"] for w in json.loads(SCHEDULE.read_text(encoding="utf-8"))["waves"] for i in w["items"]}
        assert all(d in closed for i in q if i["stage"] < 4 and i["base"] in dep for d in dep[i["base"]])
        assert all(i["base"].startswith("RQ-") for i in q if i["base"] not in dep and i["stage"] < 4)   # register rows
        assert all(i["id"].startswith("V-") for i in q if i["stage"] == 4) and len({i["id"] for i in q}) == len(q)
        # a dived V- item comes back only as its next stage (fix/s<k>) with that stage's context, never as a re-dive
        assert all(v["id"] != v["base"] or not dive_history(v["base"]) for v in verdict_items())
        assert all(v["context"] for v in verdict_items() if v["id"] != v["base"])
    # 6b) CPU pool: reserved cores, portal latency hold
    assert K_CPU == max(1, CORES - RESERVED) and SLOTS["cpu:t247-nks-cpu"] <= K_CPU
    assert not portal_slow(50, [40, 45, 50]) and portal_slow(900, [40, 45, 50, 42]) and not portal_slow(900, [40])
    assert not portal_slow(None, [40, 45, 50]) and not alive(-1)
    assert idle_resources({"gpu_util": 90, "gpuq_running": 1, "gpuq_queued": 0, "cpu_pct": ADMIT_PCT - 1})["cpu"]
    assert not idle_resources({"gpu_util": 90, "gpuq_running": 1, "gpuq_queued": 0, "cpu_pct": ADMIT_PCT})["cpu"]
    # 6c) lookup gate: a dive never starts on an item lookup.py rates done/claimed
    it, sk = vetted(q)
    import lookup
    assert it is None or lookup.lookup(it["id"])["prior"] not in ("done", "claimed")
    assert all(pr in ("done", "claimed") for _, pr in sk)
    # 6e) evaluate is deterministic on a frozen snapshot
    lev = WORK / "projects" / "leverage" / "replay-2026-10-15.json"
    if lev.exists():
        e1, e2 = evaluate(snapshot=lev), evaluate(snapshot=lev)
        drop = lambda e: {k: v for k, v in e.items() if k != "ts"}
        assert drop(e1) == drop(e2), "evaluate not deterministic on a frozen snapshot"
    # 6g) adaptive dive cap
    clean = {"rate_limit_any": False, "master_degraded": False, "portal_degraded": False, "index_lock_logs": [], "dive_v_median": 0.5}
    t0 = datetime.fromisoformat("2026-10-15T10:00:00-04:00")
    st0 = {}
    c, d = ramp(st0, clean, t0)
    assert c == 8 and "first hour" in d["why"]
    assert ramp(st0, clean, t0 + timedelta(minutes=30)) == (8, None)                       # within the hour: no change
    assert ramp(st0, clean, t0 + timedelta(hours=1))[0] == 12                              # clean hour: +4
    assert ramp(st0, {**clean, "dive_v_median": 0.2}, t0 + timedelta(hours=2))[0] == 12   # low value: hold
    assert ramp(st0, {**clean, "rate_limit_any": True}, t0 + timedelta(hours=2, minutes=5))[0] == 6   # halve at once
    assert ramp(st0, {**clean, "master_degraded": True}, t0 + timedelta(hours=2, minutes=10))[0] == 4
    st1 = {"dive_cap": 32, "dive_cap_ts": t0.isoformat()}
    assert ramp(st1, clean, t0 + timedelta(hours=1))[0] == 32                              # ceiling
    assert not RATE_LIMIT.search("grow by 4 an hour only while: no rate-limit errors") and RATE_LIMIT.search(
        'API Error: 429 {"type":"error","error":{"type":"rate_limit_error"}}') and RATE_LIMIT.search("Claude AI usage limit reached")
    assert RATE_LIMIT.search("You've hit your session limit · resets 2pm") and RATE_LIMIT.search(
        '{"content":[{"type":"text","text":"You\'ve hit your weekly limit · resets 9am"}]}') and not RATE_LIMIT.search(
        'Their text ("You\'ve hit your weekly limit…") does not match')
    # 6h) observed value: any refuted claim -> 0, nothing checked -> 0, all confirmed -> 1
    assert observed_factor({"checked": 20, "wrong": [{}]}) == 0 and observed_factor({"checked": 0, "wrong": []}) == 0
    assert observed_factor({"checked": 16, "wrong": []}) == 1
    # 6i) dive fill does not starve behind a head of done/claimed items (interrupt lane sim, 10/15 17:04)
    import lookup
    orig = lookup.lookup
    try:
        lookup.lookup = lambda i: {"prior": "done" if int(i[2:]) < 45 else "none"}
        qq = [{"id": "Q-%d" % k} for k in range(60)]
        ex, ca, bu = set(), {}, [120]
        it, sk = next_dive(qq, ex, ca, bu)
        assert it["id"] == "Q-45" and len(sk) == 45 and bu[0] == 120 - 46, (it, len(sk), bu)
        it2, sk2 = next_dive(qq, ex, ca, bu)                  # cached skips are not looked up again
        assert it2["id"] == "Q-46" and sk2 == [] and bu[0] == 120 - 47
        it3, _ = next_dive(qq, set(), {}, [10])               # budget bounds the scan
        assert it3 is None
    finally:
        lookup.lookup = orig
    # 6i2) in flight = log without json (per dive id); an observed dive no longer blocks its own -fix (audit-repair 10-30)
    _D = DIVES
    import tempfile as _tf, time as _t0
    try:
        with _tf.TemporaryDirectory() as td:
            globals()["DIVES"] = Path(td)
            for nm in ("TD-1.log", "TD-1.json", "TD-1.observer.json", "TD-1-fix.log"):
                (Path(td) / nm).write_text("{}", encoding="utf-8")
            assert not in_flight("TD-1", _t0.time()) and in_flight("TD-1-fix", _t0.time())
    finally:
        globals()["DIVES"] = _D
    # 6j) stacked frontier: a refuted dive gets a correction, a confirmed old one its next stage, a pending one nothing
    import time as _t
    old = _t.time() - 7 * 3600
    h_wrong = {"X-1": ({"proposal": "p"}, {"verdict": "partly-wrong", "wrong": [{"claim": "c"}]}, old)}
    assert next_stage("X-1", h_wrong, _t.time())["id"] == "X-1-fix"
    h_fixed = {**h_wrong, "X-1-fix": ({"proposal": "p2"}, {"verdict": "partly-wrong", "wrong": [{"claim": "d"}]}, old + 10)}
    assert next_stage("X-1", h_fixed, _t.time())["id"] == "X-1-fix2"
    h_ok = {"X-1": ({"proposal": "p", "finding": "f"}, {"verdict": "confirmed", "wrong": []}, old)}
    assert next_stage("X-1", h_ok, _t.time())["id"] == "X-1-s2" and next_stage("X-1", h_ok, old + 60) is None   # 6 h wait
    h_s3 = {**h_ok, "X-1-s3": ({"proposal": "p"}, {"verdict": "confirmed", "wrong": []}, old + 5)}
    assert next_stage("X-1", h_s3, _t.time()) is None                                    # STAGE_MAX
    assert next_stage("X-1", {"X-1": ({}, None, old)}, _t.time()) is None                 # waiting for the observer
    # 6e2) TD-1137 fix-depth cap: after FIX_MAX fixes, a still-partly-wrong item is PARKED (no more -fix dives)
    h_capped = {"X-1": ({"proposal": "p"}, {"verdict": "partly-wrong", "wrong": [{"claim": "c"}]}, old)}
    for i in range(1, FIX_MAX + 1):
        h_capped["X-1-fix%s" % (i if i > 1 else "")] = ({"proposal": "p"}, {"verdict": "partly-wrong", "wrong": [{"claim": "c"}]}, old + i)
    assert next_stage("X-1", h_capped, _t.time()) is None                                 # FIX_MAX reached -> parked
    # 6f) TD-099 dive target: RAM-bound, capped by the queue and DIVE_MAX
    assert dive_target(400, 43.7) == 64 and dive_target(400, 20) == 24 and dive_target(5, 43.7) == 5 and dive_target(400, 7) == 0
    # 6d) forgetting: a 24 h-old pull weighs half; without a half-life nothing changes
    t0 = "2026-10-14T12:00:00-04:00"
    ref = datetime.fromisoformat("2026-10-15T12:00:00-04:00")
    pf = posteriors([("cpu:metalearn", 1.0, t0)], half_life_h=24, ref=ref)["cpu:metalearn"]
    p0 = posteriors([("cpu:metalearn", 1.0, t0)], ref=ref)["cpu:metalearn"]
    big = posteriors([("cpu:metalearn", 1.0, t0)], half_life_h=1e9, ref=ref)["cpu:metalearn"]
    assert pf[0] < p0[0] and p0[2] == pf[2] == 1 and abs(big[0] - p0[0]) < 1e-6, (p0, pf, big)
    # 7) contextual cells start at the arm mean; saturation flags a falling arm
    ps = [("cpu:metalearn", 0.9, "2026-10-14T01:00:00-04:00"), ("cpu:metalearn", 0.1, "2026-10-14T13:00:00-04:00")] * 4
    base = posteriors(ps)
    pc = posteriors_ctx(ps, (3, "none"))                                        # unseen context
    assert abs(pc["cpu:metalearn"][0] / KAPPA_CTX - base["cpu:metalearn"][0] / sum(base["cpu:metalearn"][:2])) < 1e-9
    fall = [("gpu:t247-nks", v, "2026-10-14T%02d:00:00-04:00" % i) for i, v in enumerate([.6, .5, .5, .4, .3, .2, .1, .1])]
    assert "gpu:t247-nks" in saturated_arms(fall) and "cpu:metalearn" not in saturated_arms(fall)
    # 8) replay eval runs on a synthetic history where context matters (arm a pays at night, b by day)
    syn = []
    for d in range(10):
        for h in (2, 14):
            syn += [("x:a", 0.9 if h == 2 else 0.1, "2026-10-%02dT%02d:00:00-04:00" % (8 + d, h)),
                    ("x:b", 0.1 if h == 2 else 0.9, "2026-10-%02dT%02d:10:00-04:00" % (8 + d, h))]
    ev = evaluate(syn, window_h=1)
    assert ev["replay_decisions"] > 0 and ev["regret_contextual"] <= ev["regret_context_free"], ev
    # 9) idle -> explore: a confident leader is exploited; otherwise KG prefers the uncertain arm that could overtake
    post = {"a": (12.0, 8.0, 16), "b": (1.5, 1.5, 0), "c": (2.0, 98.0, 96)}
    kg = knowledge_gradient(post, ["a", "b", "c"])
    assert kg["b"] > max(kg["a"], kg["c"]) + 1e-3 and voi_pick(post, ["a", "b", "c"])[0] == "b", kg
    assert voi_pick({"a": (90.0, 10.0, 96), "c": (2.0, 98.0, 96)}, ["a", "c"]) == ("a", {"a": "exploit"})
    # replay where info pays: arm y looks bad in the burn-in but is best afterwards; voi re-tests it, greedy never does
    syn = [("x", 0.5, "2026-10-01T%02d:00:00-04:00" % h) for h in range(10)] + [("y", 0.2, "2026-10-01T%02d:30:00-04:00" % h) for h in range(2)]
    syn += [(a, r, "2026-10-%02dT%02d:%02d:00-04:00" % (2 + d, h, m)) for d in range(3) for h in range(24)
            for a, r, m in (("x", 0.5, 0), ("y", 0.9, 30))]
    ex = explore_replay(syn, burn=0.077, seeds=3, arms={"x": ("f", "cpu"), "y": ("f", "cpu")})
    assert ex["policies"]["voi"]["regret"] < ex["policies"]["greedy"]["regret"], ex
    print("selftest ok; dive queue", len(q), "items; top", (q[0]["id"], q[0]["score"]) if q else None)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--eval" in a:
        snap = a[a.index("--snapshot") + 1] if "--snapshot" in a else None
        ev = evaluate(snapshot=snap) if snap else evaluate()
        print(json.dumps({k: v for k, v in ev.items() if k not in ("arms", "fams", "arms_in_train")}, indent=1))
    elif "--freeze" in a:
        print(freeze(a[a.index("--freeze") + 1] if len(a) > a.index("--freeze") + 1 else None))
    elif "--queue" in a:
        for i in dive_queue()[:25]:
            print(i["score"], i["id"], i["status"], "|", i["item"][:110])
    elif "--run-arm" in a:
        print(record_cpu_arm(a[a.index("--run-arm") + 1]))
    elif "--recommender" in a:
        print(json.dumps(recommender_reconcile(), indent=1))
    else:
        print(json.dumps(tick("--dry-run" in a), indent=1, default=str))
