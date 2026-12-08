"""2-tag rewrite systems over {0,1}: read first symbol a, delete first 2 symbols, append production P[a].
Enumerated family: all productions of length 1..3 (14 words each -> 196 systems). Behaviour classes (by analogy to
Wolfram classes, NOT textbook labels): halt (word shorter than 2) ~1, cycle ~2, unbounded growth, or still open
within budget; open/grow runs are scored by lzma size of the length-increment trace relative to a shuffled copy
(>= 0.9 = irregular / no exploitable structure)."""
import itertools
import lzma
import numpy as np

WORDS = [''.join(w) for L in (1, 2, 3) for w in itertools.product('01', repeat=L)]


def run_tag(p0, p1, init, max_steps=3000, max_len=600):
    w = init
    seen = {}
    lens = []
    for t in range(max_steps):
        if len(w) < 2:
            return 'halt', t, lens
        if w in seen:
            return 'cycle', t - seen[w], lens
        seen[w] = t
        w = w[2:] + (p0 if w[0] == '0' else p1)
        lens.append(len(w))
        if len(w) > max_len:
            return 'grow', t, lens
    return 'open', max_steps, lens


def explore(init='1011010011', max_steps=3000):
    rows = []
    for p0, p1 in itertools.product(WORDS, WORDS):
        kind, n, lens = run_tag(p0, p1, init, max_steps)
        d = np.diff(np.array(lens, dtype=np.int64)) if len(lens) > 2 else np.zeros(1, dtype=np.int64)
        raw = (d - d.min()).astype(np.uint8)
        # irregularity = lzma size of the length-increment trace relative to a shuffled copy (1 ~ no structure)
        sh = np.random.default_rng(0).permutation(raw)
        lz = len(lzma.compress(raw.tobytes())) / max(1, len(lzma.compress(sh.tobytes()))) if raw.size > 64 else 0.0
        rows.append(dict(p0=p0, p1=p1, kind=kind, n=int(n), final_len=int(lens[-1]) if lens else len(init), lz=lz))
    return rows
