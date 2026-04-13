from pathlib import Path
import json
import sys
from torch.utils.data import DataLoader

from litgpt.data.base import DataModule, SFTDataset, get_sft_collate_fn
from litgpt.prompts import PromptStyle
from litgpt.args import TrainArgs, EvalArgs
from litgpt.finetune.full import setup


# -----------------------------
# Custom Local SFT DataModule
# -----------------------------
class LocalSFT(DataModule):
    def __init__(self, train_file, val_file, prompt_style="alpaca", mask_prompt=True):
        super().__init__()
        self.train_file = Path(train_file)
        self.val_file = Path(val_file)
        self.prompt_style = PromptStyle.from_name(prompt_style)
        self.mask_prompt = mask_prompt

    def connect(self, tokenizer, batch_size, max_seq_length):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length

    def setup(self, stage=None):
        with open(self.train_file) as f:
            train_data = json.load(f)
        with open(self.val_file) as f:
            val_data = json.load(f)

        self.train_dataset = SFTDataset(
            train_data,
            tokenizer=self.tokenizer,
            prompt_style=self.prompt_style,
            max_seq_length=self.max_seq_length,
            mask_prompt=self.mask_prompt,
        )

        self.val_dataset = SFTDataset(
            val_data,
            tokenizer=self.tokenizer,
            prompt_style=self.prompt_style,
            max_seq_length=self.max_seq_length,
            mask_prompt=self.mask_prompt,
        )

        # 🔑 REQUIRED BY LITGPT (even if redundant)
        self.test_dataset = self.val_dataset


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=get_sft_collate_fn(
                max_seq_length=self.max_seq_length,
                ignore_index=-100,
            ),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=get_sft_collate_fn(
                max_seq_length=self.max_seq_length,
                ignore_index=-100,
            ),
        )

from config import LR, LR_WARMUP_STEPS, GLOBAL_BATCH, MICRO_BATCH, WEIGHT_DECAY, BETA2
def main():
    # -----------------------------
    # Paths
    # -----------------------------
    CHECKPOINT_DIR = Path("/home/neha/llm_pipeline/out/pretrain/LLM3lang_42/final")
    OUT_DIR = Path("out/en_hi_full")
    sys.argv = [sys.argv[0], str(CHECKPOINT_DIR)]

    # -----------------------------
    # Data
    # -----------------------------
    data = LocalSFT(
        train_file="/home/neha/full_tune_harish/cleaned_data_train.json",
        val_file="/home/neha/full_tune_harish/cleaned_data_val.json",
        prompt_style="alpaca",
        mask_prompt=True,
    )

    # -----------------------------
    # Training
    # -----------------------------
 

    # -----------------------------
    # Eval
    # -----------------------------
    eval = EvalArgs(
        interval=100,
        max_new_tokens=512,
        max_iters=100,
        initial_validation=True,
        final_validation=True,
    )

    # -----------------------------
    # Optimizer
    # -----------------------------
    train = TrainArgs(
        epochs=1,
        global_batch_size=GLOBAL_BATCH,      # was: 128
        micro_batch_size=MICRO_BATCH,         # was: 2
        max_seq_length=1024,
        lr_warmup_steps=LR_WARMUP_STEPS,      # was: 1200
        log_interval=25,
        save_interval=1000,
    )

    optimizer = {
        "class_path": "torch.optim.AdamW",
        "init_args": {
            "lr":           LR,               # was: 3e-5
            "betas":        (0.9, BETA2),      # was: (0.9, 0.95)
            "weight_decay": WEIGHT_DECAY,      # was: 0.1
        },
    }

    # -----------------------------
    # Launch
    # -----------------------------
    setup(
        checkpoint_dir=CHECKPOINT_DIR,
        out_dir=OUT_DIR,
        data=data,
        train=train,
        eval=eval,
        optimizer=optimizer,
        precision="bf16-mixed",
        devices=2,
        num_nodes=1,
        logger_name="wandb",
        seed=1337,
        resume=False,   # IMPORTANT for clean SFT
    )


if __name__ == "__main__":
    main()
