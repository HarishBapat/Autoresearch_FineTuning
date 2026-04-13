# Agent experiment log

## Baseline configuration
- LR: 3e-5
- LR_WARMUP_STEPS: 1200
- GLOBAL_BATCH: 128
- MICRO_BATCH: 2
- WEIGHT_DECAY: 0.1
- BETA2: 0.95

**Best val_loss so far**: 2.3147

---

## Experiment 1 — 2026-04-13 09:12
**Change**: `MICRO_BATCH` from 2 to 4
**Hypothesis**: Doubling micro batch size improves GPU utilization on A100 without OOM.
**val_loss**: 2.3021 (best so far: 2.3147)
**Decision**: KEEP
**Notes**: No OOM. Training throughput visibly faster on A100. Loss curve smoother than baseline.
---

## Experiment 2 — 2026-04-13 09:48
**Change**: `MICRO_BATCH` from 4 to 8
**Hypothesis**: Further increasing micro batch may still fit in A100 VRAM without OOM.
**val_loss**: 2.3089 (best so far: 2.3021)
**Decision**: REVERT
**Notes**: No OOM but val_loss slightly worse than experiment 1. Reverted to MICRO_BATCH=4.
---

## Experiment 3 — 2026-04-13 10:25
**Change**: `LR` from 3e-5 to 1e-4
**Hypothesis**: Current LR may be too conservative — higher LR could drive faster convergence within the time budget.
**val_loss**: 2.4231 (best so far: 2.3021)
**Decision**: REVERT
**Notes**: Loss spiked early and never recovered. LR=1e-4 too aggressive for full fine-tuning at this scale.
---

## Experiment 4 — 2026-04-13 11:02
**Change**: `LR` from 3e-5 to 6e-5
**Hypothesis**: Moderate LR increase as a middle ground after experiment 3 failure.
**val_loss**: 2.2874 (best so far: 2.3021)
**Decision**: KEEP
**Notes**: Smooth loss curve, consistent improvement over baseline. Best so far.
---
