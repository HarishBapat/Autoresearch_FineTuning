# config.py — AGENT-EDITABLE FILE
# This is the ONLY file the agent modifies.
# train.py imports these values. Do not rename any variable.

LR              = 3e-5    # peak learning rate. safe range: 5e-6 to 1e-4
LR_WARMUP_STEPS = 1200    # linear warmup steps. safe range: 100 to 2000
GLOBAL_BATCH    = 128     # effective batch size. must be power of 2: 64, 128, 256
MICRO_BATCH     = 2       # per-device batch. try 2, 4, 8 (H100 can handle 8 for 300M)
WEIGHT_DECAY    = 0.1     # AdamW weight decay. try 0.01, 0.05, 0.1
BETA2           = 0.95    # AdamW beta2. try 0.95 or 0.99
