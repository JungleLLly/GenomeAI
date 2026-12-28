from __future__ import annotations
import torch
from torch.utils.data import Dataset


class TokenBlockDataset(Dataset):
    """Create fixed-length input/target blocks from a token stream.

    Each sample returns x=tokens[t:t+T] and y=tokens[t+1:t+T+1].
    """
    def __init__(self, token_ids, block_size: int):
        if isinstance(token_ids, torch.Tensor):
            if token_ids.dtype != torch.long or token_ids.ndim != 1:
                raise ValueError("token_ids tensor must be one-dimensional with dtype torch.long")
            self.tokens = token_ids.contiguous()
        else:
            self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx):
        x = self.tokens[idx:idx + self.block_size]
        y = self.tokens[idx + 1:idx + self.block_size + 1]
        if len(x) != self.block_size or len(y) != self.block_size:
            raise IndexError(idx)
        return x, y
