import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from litgpt.data import DataModule


class ShardedNpyDataset(Dataset):
    """
    Production-safe sharded .npy dataset.

    - Does NOT keep shards open
    - Opens exactly one shard per __getitem__
    - Works with thousands of shards + DDP
    """

    def __init__(self, shard_paths, seq_len, seed=42):
        self.seq_len = seq_len
        self.shard_paths = list(shard_paths)
        self.rng = np.random.default_rng(seed)

        # Read shard sizes WITHOUT keeping them open
        self.shard_sizes = []
        for p in self.shard_paths:
            arr = np.load(p, mmap_mode="r")
            self.shard_sizes.append(len(arr))
            del arr

        self.total_tokens = sum(self.shard_sizes)
        self.num_samples = self.total_tokens // self.seq_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # pick a random shard
        shard_id = self.rng.integers(len(self.shard_paths))
        shard_path = self.shard_paths[shard_id]

        # open ONLY this shard
        shard = np.load(shard_path, mmap_mode="r")

        max_start = len(shard) - self.seq_len - 1
        if max_start <= 0:
            raise RuntimeError(
                f"Shard {shard_path} is too small for seq_len={self.seq_len}"
            )

        start = self.rng.integers(0, max_start)
        seq = shard[start : start + self.seq_len + 1]

        return torch.from_numpy(seq).long()


class NpyDataModule(DataModule):
    """
    LitGPT-compatible DataModule for sharded .npy token datasets.
    """

    def __init__(
        self,
        data_dir: Path,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.num_workers = num_workers
        self.seed = seed

        # set in connect()
        self.batch_size = None
        self.max_seq_length = None

    # 🔑 REQUIRED BY LITGPT
    def connect(self, tokenizer=None, batch_size: int = 1, max_seq_length: int = -1):
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length

    def setup(self, stage=None):
        train_dir = self.data_dir / "train"
        val_dir = self.data_dir / "val"

        train_shards = sorted(train_dir.glob("*.npy"))
        val_shards = sorted(val_dir.glob("*.npy"))

        if not train_shards:
            raise RuntimeError(f"No train shards found in {train_dir}")
        if not val_shards:
            raise RuntimeError(f"No val shards found in {val_dir}")

        self.train_dataset = ShardedNpyDataset(
            shard_paths=train_shards,
            seq_len=self.max_seq_length,
            seed=self.seed,
        )

        self.val_dataset = ShardedNpyDataset(
            shard_paths=val_shards,
            seq_len=self.max_seq_length,
            seed=self.seed + 1,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,          # randomness handled in dataset
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )
