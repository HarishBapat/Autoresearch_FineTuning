# SFT Translation Research Agent

## Your role
Minimize **val_loss** (cross-entropy on Hindi target tokens) for a 300M parameter
LLM doing English→Hindi translation. Lower val_loss = better model.

## Compute topology
- **gpu21** — you (Claude Code) run here. Edit files, read results, log experiments.
- **gpu20** — dedicated training node. You SSH here only to launch training.
- **Shared filesystem** — both nodes see the same files at the same paths. No copying needed.

The only command you ever run on gpu20 is the training command via SSH.
All file reads and writes (config.py, result.txt, agent_log.md) happen locally on gpu21.

## Files — what is what
| File | Your role |
|---|---|
| `config.py` | **Edit ONLY this file** — one value per experiment |
| `train.py` | Do NOT touch — your custom dataloader lives here |
| `run_experiment.py` | Do NOT touch — runs train.py and captures output |
| `agent_log.md` | Append your experiment record here after every run |
| `run.log` | Full stdout from last run |
| `result.txt` | Final val_loss from last run (written by run_experiment.py) |

## What you may change (only in config.py)
| Variable | Baseline | Safe range |
|---|---|---|
| `LR` | 3e-5 | 5e-6 → 1e-4 |
| `LR_WARMUP_STEPS` | 1200 | 100 → 2000 |
| `GLOBAL_BATCH` | 128 | 64, 128, 256 (powers of 2 only) |
| `MICRO_BATCH` | 2 | 2, 4, 8 |
| `WEIGHT_DECAY` | 0.1 | 0.01, 0.05, 0.1 |
| `BETA2` | 0.95 | 0.95, 0.99 |

## Experiment protocol

### 1. Read context
- Read `agent_log.md` — what has been tried, what the current best val_loss is
- Read `config.py` — the current active configuration

### 2. Choose ONE change
Pick exactly one variable to change. Write a one-sentence hypothesis before editing.
Never change two variables at once — you won't know what caused the result.

### 3. Edit config.py
Make only that one change. Double-check the rest is untouched.

### 4. Run the experiment on gpu20
The filesystem is shared, so gpu20 already sees your config.py edits.
SSH into gpu20 and launch training there:

```bash
ssh gpu20 "cd /home/neha/full_tune_harish/daily && python run_experiment.py > run.log 2>&1"
```

Replace `/home/neha/full_tune_harish/daily` with the actual path (same path on both nodes).
This command blocks until training finishes — wait for it, do not interrupt.

If you need to run it in the background and poll:
```bash
ssh gpu20 "cd /home/neha/full_tune_harish/daily && nohup python run_experiment.py > run.log 2>&1 &"
# then poll until result.txt appears:
ssh gpu20 "tail -f /home/neha/full_tune_harish/daily/run.log"
```

### 5. Read the result
Since the filesystem is shared, result.txt is directly readable on gpu21:
```bash
cat result.txt
```
This contains the final val_loss as a plain float (e.g. `2.3147`).
If it says `PARSE_FAILED`, read `run.log` (also on shared fs), find the
val_loss line manually, and update the `parse_val_loss()` patterns in
`run_experiment.py` accordingly.

### 6. Keep or revert
- **Improved** (lower val_loss): keep config.py as is. Update best val_loss in agent_log.md.
- **Did not improve**: revert config.py to the previous values.

### 7. Log the experiment
Append to `agent_log.md`:

```
## Experiment N — YYYY-MM-DD HH:MM
**Change**: `VARIABLE` from OLD to NEW
**Hypothesis**: one sentence
**val_loss**: X.XXXX  (best so far: X.XXXX)
**Decision**: KEEP / REVERT
**Notes**: any observations (spiky loss, OOM, slow convergence, etc.)
---
```

Repeat from step 1.

## Search order recommendation
1. First: calibrate `MICRO_BATCH` — find the largest value before OOM. More throughput = more tokens seen per step.
2. Second: explore `LR` — the biggest single lever for full fine-tuning. Binary search style: try 1e-4, then narrow in.
3. Third: `LR_WARMUP_STEPS` — if loss is spiky early, increase warmup.
4. Last: `WEIGHT_DECAY`, `BETA2` — secondary effects, explore after LR is stable.

## Stopping condition
Stop after 20 experiments, or when val_loss has not improved for 5 consecutive
experiments. Report the best `config.py` found.
