# NKS Sweep Results (backup)

Backup of a two-month computer experiment.
Public copy. Nothing here was changed or deduplicated.

## What is this?
A test of whether **simple one-line "cellular automaton" rules** can be **recovered from noisy data**.
These are the rules Stephen Wolfram studied in *A New Kind of Science* ("NKS").

Think of a row of black/white cells that updates by a tiny rule.
Now smudge what you see. Can you still work out the rule?

## What did it compute?
For each **rule**, **row width** (up to 2048 cells) and **noise level** (up to 50%):
did the original rule get identified from the corrupted observations?
Each result row = one setting, with a success rate.

## Why did it run so long?
It had **no end condition**.
It kept re-running settings it had already measured.

## Key facts (counted at snapshot, Dec 8 2026)
| | |
|---|---|
| Jobs completed | **13,574** at inspection (13,575 at snapshot) |
| Old GPU-memory failures | **4,540**, none since Dec 7 about 3:40 AM ET |
| Result rows | 470,205 (Oct 11 to Dec 8 2026) |
| Repeats | **31%** of real runs re-measured a setting already seen |
| Do repeats agree? | Yes, to about **1e-4**, so they add little |
| Duplicated lines | **127,347 rows (27%)** are the same line written twice by the results mirror. This is a logging glitch, not extra computing. |

Duplicates were **kept on purpose**: this is a byte-for-byte backup.

## Where things are
```
data/work-ledgers/   result rows (4 files, 365 MB)
data/t247-branch/    code + results from the t247-nks branch
logs/                job submissions + orchestrator log
state/               job counts + queue at snapshot
code/work-tools/     the feeder + orchestrator scripts
docs/work-repo/      plans, notes, one paper
MANIFEST.tsv         every file: source, commit, size, sha256
EXCLUDED.md          one file left out, and why
STATUS.md            is the sweep running or paused?
```

## Sources (exact commits)
- `arccoxx/work` @ `1146386cfa846ff89c87d9e2e7d7da90ec7e1f4e` (branch `main`)
- `arccoxx/awesome-pluto-plus-sdr` @ `fe929297be1adb223bc48cfd361756e8ff87a23b` (branch `t247-nks`, folder `t247/`)
- Inspection that produced the numbers above: `arccoxx/work` `ledgers/t545u-nks-sweep-inspection.jsonl` @ `cbc505de9507fb145dbd9af991cbdffed3a218a8`

Both source repos are private. The originals were not touched.

## Reading the data
Files are `.jsonl`: one JSON record per line.
Key fields: `exp_id` (setting), `metric` (rule-recovery accuracy), `baseline_metric` (chance level), `extra.gpuq_job` (which job produced it).

## Check it yourself
`sha256sum` any file and compare with `MANIFEST.tsv`.
No file is split; the biggest is 89.9 MB.

## Snapshot caveat
The sweep may still have been writing when this was taken. Later rows exist only in the source repos.
